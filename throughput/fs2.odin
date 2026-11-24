package throughput

import gpu "../wotan/wotan/gpu"
import l "../wotan/wotan/linalg"
import nn "../wotan/wotan/nn"
import t "../wotan/wotan/tensor"
import data "../skald/data"
import text "../skald/text"
import "core:math"
import "core:math/rand"

// FastSpeech 2 (ming024/FastSpeech2 layout, 100 mel bins): phoneme embedding
// + positions, encoder and decoder of FFT blocks (self-attention with a
// padding mask, conv1d feed-forward with kernels 9 and 1, post-LayerNorm),
// duration, pitch and energy predictors (2 conv1d of kernel 3 with LayerNorm,
// then a linear), phoneme-level pitch and energy embeddings (256 bins), the
// length regulator, a mel projection and a 5-layer conv1d postnet. Losses:
// masked L1 on the mel before and after the postnet, masked MSE on log
// durations, pitch and energy.
//
// The batches are real: length-bucketed LJSpeech batches of `batch`
// utterances from the S4 feature store, with their symbols, mel, F0 and
// energy. Durations are not known before the aligner of S6, so each symbol
// gets an equal share of the frames; per-symbol pitch and energy are the
// means over those frames (normalised with the dataset statistics).
Fs2_Size :: struct {
	d, heads, ff, enc, dec, postnet: int,
}

fs2_size :: proc(name: string) -> (s: Fs2_Size, ok: bool) {
	switch name {
	case "small":
		return {d = 192, heads = 2, ff = 768, enc = 4, dec = 4, postnet = 256}, true
	case "base":
		// ming024/FastSpeech2 LJSpeech (and AdaSpeech's backbone)
		return {d = 256, heads = 2, ff = 1024, enc = 4, dec = 6, postnet = 512}, true
	case "large":
		return {d = 384, heads = 4, ff = 1536, enc = 6, dec = 6, postnet = 512}, true
	}
	return {}, false
}

FS2_MELS :: 100
FS2_BINS :: 256
FS2_MAX_FRAMES :: 1024

FFT_Block :: struct {
	mha:          nn.MultiHeadAttentionLayer,
	ln1, ln2:     nn.LayerNormLayer,
	conv1, conv2: nn.Conv1dLayer,
}

Variance_Predictor :: struct {
	conv1, conv2: nn.Conv1dLayer,
	ln1, ln2:     nn.LayerNormLayer,
	out:          nn.LinearLayer,
}

FS2 :: struct {
	size:                      Fs2_Size,
	embed:                     nn.EmbeddingLayer,
	pos:                       nn.PositionalEncoding,
	encoder, decoder:          [dynamic]FFT_Block,
	duration, pitch, energy:   Variance_Predictor,
	pitch_embed, energy_embed: nn.EmbeddingLayer,
	mel_out:                   nn.LinearLayer,
	postnet:                   [5]nn.Conv1dLayer,
	opt:                       nn.Adam,
	ds:                        data.Dataset,
	plan:                      data.Batch_Plan,
	next:                      int,
	stats:                     data.Feature_Stats,
}

fft_block_new :: proc(s: Fs2_Size) -> FFT_Block {
	return {
		mha = nn.multi_head_attention_layer_new(s.d, s.heads),
		ln1 = nn.layer_norm_layer_new(s.d),
		ln2 = nn.layer_norm_layer_new(s.d),
		conv1 = nn.conv1d_layer_new(s.d, s.ff, 9, padding = 4),
		conv2 = nn.conv1d_layer_new(s.ff, s.d, 1),
	}
}

fft_block_forward :: proc(b: ^FFT_Block, x, key_mask: ^t.Tensor) -> ^t.Tensor {
	a := t.tensor_dropout(nn.multi_head_attention_layer_forward(&b.mha, x, key_mask), 0.2, true)
	h := nn.layer_norm_layer_forward(&b.ln1, t.tensor_add(x, a))
	f := nn.conv1d_layer_forward(&b.conv2, t.tensor_relu(nn.conv1d_layer_forward(&b.conv1, h)))
	f = t.tensor_dropout(f, 0.2, true)
	return nn.layer_norm_layer_forward(&b.ln2, t.tensor_add(h, f))
}

variance_predictor_new :: proc(d: int) -> Variance_Predictor {
	return {
		conv1 = nn.conv1d_layer_new(d, d, 3, padding = 1),
		conv2 = nn.conv1d_layer_new(d, d, 3, padding = 1),
		ln1 = nn.layer_norm_layer_new(d),
		ln2 = nn.layer_norm_layer_new(d),
		out = nn.linear_layer_new(d, 1),
	}
}

variance_predictor_forward :: proc(v: ^Variance_Predictor, x: ^t.Tensor) -> ^t.Tensor {
	h := t.tensor_relu(nn.conv1d_layer_forward(&v.conv1, x))
	h = t.tensor_dropout(nn.layer_norm_layer_forward(&v.ln1, h), 0.5, true)
	h = t.tensor_relu(nn.conv1d_layer_forward(&v.conv2, h))
	h = t.tensor_dropout(nn.layer_norm_layer_forward(&v.ln2, h), 0.5, true)
	return nn.linear_forward(&v.out, h)
}

fs2_model :: proc(size_name: string, steps: int) -> (m: Model, ok: bool) {
	s := fs2_size(size_name) or_return
	dir, found := data.prepared_dir("ljspeech", context.temp_allocator)
	if !found {
		return {}, false
	}
	rand.reset(7)
	f := new(FS2)
	f.size = s
	f.ds = data.dataset_open(dir) or_return
	all := make([]int, len(f.ds.utterances))
	for &v, i in all {v = i}
	f.stats = data.dataset_stats(&f.ds, all)
	cfg := data.BATCH_DEFAULT
	cfg.max_size = batch
	cfg.max_frames = batch * FS2_MAX_FRAMES // batches of exactly `batch` utterances
	f.plan = data.epoch_batches(&f.ds, all, cfg, 0)

	f.embed = nn.embedding_layer_new(text.SYMBOL_COUNT, s.d)
	f.pos = nn.positional_encoding_new(FS2_MAX_FRAMES, s.d)
	for _ in 0 ..< s.enc {append(&f.encoder, fft_block_new(s))}
	for _ in 0 ..< s.dec {append(&f.decoder, fft_block_new(s))}
	f.duration, f.pitch, f.energy = variance_predictor_new(s.d), variance_predictor_new(s.d), variance_predictor_new(s.d)
	f.pitch_embed = nn.embedding_layer_new(FS2_BINS, s.d)
	f.energy_embed = nn.embedding_layer_new(FS2_BINS, s.d)
	f.mel_out = nn.linear_layer_new(s.d, FS2_MELS)
	widths := [6]int{FS2_MELS, s.postnet, s.postnet, s.postnet, s.postnet, FS2_MELS}
	for &c, i in f.postnet {c = nn.conv1d_layer_new(widths[i], widths[i + 1], 5, padding = 2)}

	m = Model {
		name = "FastSpeech 2 on LJSpeech batches",
		step = fs2_step,
		data = f,
	}
	ps := &m.params
	append(ps, f.embed.weight, f.pitch_embed.weight, f.energy_embed.weight)
	for &b in f.encoder {_fft_params(ps, &b)}
	for &b in f.decoder {_fft_params(ps, &b)}
	for v in ([]^Variance_Predictor{&f.duration, &f.pitch, &f.energy}) {
		_conv_params(ps, &v.conv1)
		_conv_params(ps, &v.conv2)
		_ln_params(ps, &v.ln1)
		_ln_params(ps, &v.ln2)
		_linear_params(ps, &v.out)
	}
	_linear_params(ps, &f.mel_out)
	for &c in f.postnet {_conv_params(ps, &c)}
	f.opt = nn.adam_new(1e-4)
	for p in m.params {nn.adam_add_param(&f.opt, p)}
	append(&m.opts, &f.opt)
	return m, true
}

// the inputs and targets of one batch, as tensors (moved to the device)
Fs2_Batch :: struct {
	ids, pitch_ids, energy_ids:  ^t.Tensor,
	src_key_mask, mel_key_mask:  ^t.Tensor,
	log_dur, pitch_t, energy_t:  ^t.Tensor,
	mel_t:                       ^t.Tensor,
	durations:                   []int,
	src_mask, mel_mask:          []f64,
	B, S, T:                     int,
}

fs2_batch :: proc(f: ^FS2, m: ^Model) -> (fb: Fs2_Batch) {
	n := data.batch_count(f.plan)
	idx := data.batch_indices(f.plan, f.next % n)
	f.next += 1
	b, ok := data.batch_load(&f.ds, idx, context.temp_allocator)
	assert(ok)
	B, S, T := b.size, b.n_symbols, b.frames
	fb.B, fb.S, fb.T = B, S, T
	ids := make([]f64, B * S, context.temp_allocator)
	pids := make([]f64, B * S, context.temp_allocator)
	eids := make([]f64, B * S, context.temp_allocator)
	log_dur := make([]f64, B * S, context.temp_allocator)
	pitch_t := make([]f64, B * S, context.temp_allocator)
	energy_t := make([]f64, B * S, context.temp_allocator)
	fb.durations = make([]int, B * S, context.temp_allocator)
	fb.src_mask = make([]f64, B * S, context.temp_allocator)
	fb.mel_mask = make([]f64, B * T, context.temp_allocator)
	bin :: proc(z: f64) -> f64 {return f64(clamp(int((z + 4) / 8 * FS2_BINS), 0, FS2_BINS - 1))}
	real_frames := 0
	for r in 0 ..< B {
		n_sym, n_fr := b.symbol_lengths[r], b.frame_lengths[r]
		real_frames += n_fr
		at := 0
		for s in 0 ..< n_sym {
			i := r * S + s
			d := n_fr / n_sym + (s < n_fr % n_sym ? 1 : 0)
			fb.durations[i] = d
			p_sum, p_n, e_sum := 0.0, 0, 0.0
			for k in at ..< at + d {
				if v := b.f0[r * T + k]; v > 0 {p_sum += f64(v); p_n += 1}
				e_sum += f64(b.energy[r * T + k])
			}
			at += d
			pz := p_n > 0 ? (p_sum / f64(p_n) - f.stats.f0_mean) / f.stats.f0_std : 0
			ez := d > 0 ? (e_sum / f64(d) - f.stats.energy_mean) / f.stats.energy_std : 0
			ids[i] = f64(b.symbols[i])
			pids[i], eids[i] = bin(pz), bin(ez)
			pitch_t[i], energy_t[i] = pz, ez
			log_dur[i] = math.ln(f64(d) + 1)
			fb.src_mask[i] = 1
		}
		for k in 0 ..< n_fr {fb.mel_mask[r * T + k] = 1}
	}
	mel := make([]f64, B * T * FS2_MELS, context.temp_allocator)
	for v, i in b.mel {mel[i] = f64(v)}
	fb.ids = _const(ids, {B, S, 1, 1}, B, S)
	fb.pitch_ids = _const(pids, {B, S, 1, 1}, B, S)
	fb.energy_ids = _const(eids, {B, S, 1, 1}, B, S)
	fb.src_key_mask = _const(fb.src_mask, {B, S, 1, 1}, B, S)
	fb.mel_key_mask = _const(fb.mel_mask, {B, T, 1, 1}, B, T)
	fb.log_dur = _const(log_dur, {B, S, 1, 1})
	fb.pitch_t = _const(pitch_t, {B, S, 1, 1})
	fb.energy_t = _const(energy_t, {B, S, 1, 1})
	fb.mel_t = _const(mel, {B, T, FS2_MELS, 1})
	if on_gpu {
		gpu.to_device([]^t.Tensor{fb.ids, fb.pitch_ids, fb.energy_ids, fb.src_key_mask, fb.mel_key_mask, fb.log_dur, fb.pitch_t, fb.energy_t, fb.mel_t})
	}
	m.units = f64(B)
	m.frames = f64(real_frames)
	return fb
}

fs2_batch_free :: proc(fb: ^Fs2_Batch) {
	for x in ([]^t.Tensor{fb.ids, fb.pitch_ids, fb.energy_ids, fb.src_key_mask, fb.mel_key_mask, fb.log_dur, fb.pitch_t, fb.energy_t, fb.mel_t}) {
		t.tensor_free(x)
	}
}

fs2_step :: proc(m: ^Model, scope: ^t.Graph_Scope) -> f64 {
	f := (^FS2)(m.data)
	fb := fs2_batch(f, m)
	defer fs2_batch_free(&fb)
	t.graph_begin(scope)
	x := nn.positional_encoding_forward(&f.pos, nn.embedding_layer_forward(&f.embed, fb.ids))
	for &b in f.encoder {x = fft_block_forward(&b, x, fb.src_key_mask)}

	// variance adaptor (teacher forcing: the target durations, pitch and energy)
	dur := variance_predictor_forward(&f.duration, x)
	pitch := variance_predictor_forward(&f.pitch, x)
	energy := variance_predictor_forward(&f.energy, x)
	x = t.tensor_add(x, nn.embedding_layer_forward(&f.pitch_embed, fb.pitch_ids))
	x = t.tensor_add(x, nn.embedding_layer_forward(&f.energy_embed, fb.energy_ids))
	y, _ := t.tensor_length_regulate(x, fb.durations, fb.T, allocator = t.graph_allocator(scope))

	y = nn.positional_encoding_forward(&f.pos, y)
	for &b in f.decoder {y = fft_block_forward(&b, y, fb.mel_key_mask)}
	mel := nn.linear_forward(&f.mel_out, y)
	mel = t.tensor_reshape(mel, fb.mel_t.shape)
	h := mel
	for &c, i in f.postnet {
		h = nn.conv1d_layer_forward(&c, h)
		if i < 4 {h = t.tensor_dropout(t.tensor_tanh(h), 0.5, true)}
	}
	post := t.tensor_add(mel, h)

	sq :: proc(a, b: ^t.Tensor) -> ^t.Tensor {d := t.tensor_sub(a, b); return t.tensor_mul(d, d)}
	l1 :: proc(a, b: ^t.Tensor) -> ^t.Tensor {return t.tensor_abs(t.tensor_sub(a, b))}
	loss := t.tensor_masked_mean(l1(mel, fb.mel_t), fb.mel_mask)
	loss = t.tensor_add(loss, t.tensor_masked_mean(l1(post, fb.mel_t), fb.mel_mask))
	loss = t.tensor_add(loss, t.tensor_masked_mean(sq(t.tensor_reshape(dur, fb.log_dur.shape), fb.log_dur), fb.src_mask))
	loss = t.tensor_add(loss, t.tensor_masked_mean(sq(t.tensor_reshape(pitch, fb.pitch_t.shape), fb.pitch_t), fb.src_mask))
	loss = t.tensor_add(loss, t.tensor_masked_mean(sq(t.tensor_reshape(energy, fb.energy_t.shape), fb.energy_t), fb.src_mask))
	t.tensor_backward(loss)
	value := t.tensor_item(loss)
	t.graph_end(scope)
	nn.adam_step(&f.opt)
	nn.adam_zero_grad(&f.opt)
	return value
}

// ---- shared helpers ----

// a tensor without gradient holding a copy of `values`, with `shape` (stored
// as a [rows, cols] matrix when given, else flat)
_const :: proc(values: []f64, shape: [4]int, rows := 0, cols := 0) -> ^t.Tensor {
	r, c := 1, len(values)
	if rows > 0 {r, c = rows, cols}
	mm := l.matrix_new(f64, r, c)
	copy(mm.data, values)
	x := t.tensor_new(mm, false)
	x.shape = shape
	return x
}

_linear_params :: proc(ps: ^[dynamic]^t.Tensor, x: ^nn.LinearLayer) {
	append(ps, x.weights)
	if x.bias != nil {append(ps, x.bias)}
}

_conv_params :: proc(ps: ^[dynamic]^t.Tensor, x: ^nn.Conv1dLayer) {
	append(ps, x.weight)
	if x.bias != nil {append(ps, x.bias)}
}

_conv2d_params :: proc(ps: ^[dynamic]^t.Tensor, x: ^nn.Conv2dLayer) {
	append(ps, x.weight)
	if x.bias != nil {append(ps, x.bias)}
}

_ln_params :: proc(ps: ^[dynamic]^t.Tensor, x: ^nn.LayerNormLayer) {
	append(ps, x.gamma)
	if x.beta != nil {append(ps, x.beta)}
}

_fft_params :: proc(ps: ^[dynamic]^t.Tensor, b: ^FFT_Block) {
	for lin in ([]^nn.LinearLayer{&b.mha.q_proj, &b.mha.k_proj, &b.mha.v_proj, &b.mha.out_proj}) {
		_linear_params(ps, lin)
	}
	_ln_params(ps, &b.ln1)
	_ln_params(ps, &b.ln2)
	_conv_params(ps, &b.conv1)
	_conv_params(ps, &b.conv2)
}

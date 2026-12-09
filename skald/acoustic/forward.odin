package acoustic

import gpu "../../wotan/wotan/gpu"
import l "../../wotan/wotan/linalg"
import nn "../../wotan/wotan/nn"
import t "../../wotan/wotan/tensor"
import data "../data"
import "core:math"

// One training batch as tensors, built from a padded data.Batch. The
// alignment prior and the gather indices are per utterance.
Acoustic_Batch :: struct {
	B, S, T:        int,
	ids:            ^t.Tensor, // [B, S] symbol ids
	src_key_mask:   ^t.Tensor, // [B, S] 1 real / 0 padding (attention)
	mel_key_mask:   ^t.Tensor, // [B, T]
	mel:            ^t.Tensor, // [B, T, n_mels] target log-mel (and aligner query)
	src_mask:       []f64, // loss masks
	mel_mask:       []f64,
	src_len:        []int,
	mel_len:        []int,
	f0, energy:     []f32, // [B, T] frame values (host), for the per-symbol targets
	log_prior:      []^t.Tensor, // per utterance [T_b, S_b]
	blank:          []^t.Tensor, // per utterance [T_b, 1] of -1 (forward-sum blank)
	ones_t:         []^t.Tensor, // per utterance [T_b, 1] of 1
	src_rows:       [][]int, // per utterance: b·S + s for s < S_b
	mel_rows:       [][]int, // per utterance: b·T + t for t < T_b
	ctc_targets:    [][]int, // per utterance 1 ..= S_b
	speaker:        ^t.Tensor, // [B, speaker_dim] speaker embeddings (multi-speaker models)
	consts:         [dynamic]^t.Tensor, // every tensor above, for freeing
}

// Builds the tensors of a batch (moved to the device when `on_device`). A
// multi-speaker model (cfg.speaker_dim > 0) needs `speakers`, the speaker
// embedding of each utterance one after the other [B · speaker_dim], unless
// it is an adapted model (m.voice), which brings its own.
acoustic_batch_make :: proc(b: ^data.Batch, cfg: Acoustic_Config, on_device: bool, speakers: []f64 = nil) -> Acoustic_Batch {
	B, S, T, M := b.size, b.n_symbols, b.frames, b.n_mels
	ab := Acoustic_Batch {
		B = B,
		S = S,
		T = T,
	}
	ab.consts = make([dynamic]^t.Tensor)
	ids := make([]f64, B * S, context.temp_allocator)
	for v, i in b.symbols {ids[i] = f64(v)}
	ab.src_mask = make([]f64, B * S)
	ab.mel_mask = make([]f64, B * T)
	for v, i in b.symbol_mask {ab.src_mask[i] = f64(v)}
	for v, i in b.frame_mask {ab.mel_mask[i] = f64(v)}
	mel := make([]f64, B * T * M, context.temp_allocator)
	for v, i in b.mel {mel[i] = f64(v)}
	ab.ids = konst(&ab, ids, {B, S, 1, 1}, B, S)
	ab.src_key_mask = konst(&ab, ab.src_mask, {B, S, 1, 1}, B, S)
	ab.mel_key_mask = konst(&ab, ab.mel_mask, {B, T, 1, 1}, B, T)
	ab.mel = konst(&ab, mel, {B, T, M, 1})
	ab.src_len = make([]int, B)
	ab.mel_len = make([]int, B)
	copy(ab.src_len, b.symbol_lengths)
	copy(ab.mel_len, b.frame_lengths)
	ab.f0 = make([]f32, B * T)
	ab.energy = make([]f32, B * T)
	copy(ab.f0, b.f0)
	copy(ab.energy, b.energy)
	ab.log_prior = make([]^t.Tensor, B)
	ab.blank = make([]^t.Tensor, B)
	ab.ones_t = make([]^t.Tensor, B)
	ab.src_rows = make([][]int, B)
	ab.mel_rows = make([][]int, B)
	ab.ctc_targets = make([][]int, B)
	for k in 0 ..< B {
		sk, tk := ab.src_len[k], ab.mel_len[k]
		prior := alignment_log_prior(tk, sk, allocator = context.temp_allocator)
		ab.log_prior[k] = konst(&ab, prior, {tk, sk, 1, 1}, tk, sk)
		minus := make([]f64, tk, context.temp_allocator)
		ones := make([]f64, tk, context.temp_allocator)
		for i in 0 ..< tk {minus[i], ones[i] = -1, 1}
		ab.blank[k] = konst(&ab, minus, {tk, 1, 1, 1}, tk, 1)
		ab.ones_t[k] = konst(&ab, ones, {tk, 1, 1, 1}, tk, 1)
		ab.src_rows[k] = make([]int, sk)
		ab.ctc_targets[k] = make([]int, sk)
		for s in 0 ..< sk {
			ab.src_rows[k][s] = k * S + s
			ab.ctc_targets[k][s] = s + 1
		}
		ab.mel_rows[k] = make([]int, tk)
		for i in 0 ..< tk {ab.mel_rows[k][i] = k * T + i}
	}
	if cfg.speaker_dim > 0 && speakers != nil {
		assert(len(speakers) == B * cfg.speaker_dim, "acoustic_batch_make: a multi-speaker model needs a speaker embedding per utterance")
		ab.speaker = konst(&ab, speakers, {B, cfg.speaker_dim, 1, 1}, B, cfg.speaker_dim)
	}
	if on_device {
		gpu.to_device(ab.consts[:])
	}
	return ab
}

acoustic_batch_free :: proc(ab: ^Acoustic_Batch) {
	for x in ab.consts {t.tensor_free(x)}
	delete(ab.consts)
	delete(ab.src_mask)
	delete(ab.mel_mask)
	delete(ab.src_len)
	delete(ab.mel_len)
	delete(ab.f0)
	delete(ab.energy)
	delete(ab.log_prior)
	delete(ab.blank)
	delete(ab.ones_t)
	for r in ab.src_rows {delete(r)}
	for r in ab.mel_rows {delete(r)}
	for r in ab.ctc_targets {delete(r)}
	delete(ab.src_rows)
	delete(ab.mel_rows)
	delete(ab.ctc_targets)
	ab^ = {}
}

// A constant (no gradient) holding a copy of `values`; stored as a
// [rows, cols] matrix when given, else flat.
konst_new :: proc(values: []f64, shape: [4]int, rows := 0, cols := 0) -> ^t.Tensor {
	r, c := 1, len(values)
	if rows > 0 {r, c = rows, cols}
	m := l.matrix_new(f64, r, c)
	copy(m.data, values)
	x := t.tensor_new(m, false)
	x.shape = shape
	return x
}

@(private)
// Voiced frames more than PITCH_OUTLIER_STD standard deviations above the
// mean F0 are left out of the per-symbol pitch targets. pYIN occasionally
// marks a few frames of a consonant as voiced at 600-800 Hz; on LJSpeech
// those give 0.1 % of the symbols targets of 4-10 standard deviations, which
// can make the pitch predictor collapse to a constant early in training.
PITCH_OUTLIER_STD :: 4.0

pitch_outlier_limit :: proc(m: ^Acoustic_Model) -> f64 {
	return m.f0_mean + PITCH_OUTLIER_STD * m.f0_std
}

konst :: proc(ab: ^Acoustic_Batch, values: []f64, shape: [4]int, rows := 0, cols := 0) -> ^t.Tensor {
	x := konst_new(values, shape, rows, cols)
	append(&ab.consts, x)
	return x
}

// The loss terms of a training step (each a scalar tensor) and the
// durations the aligner chose.
Acoustic_Losses :: struct {
	total:                     ^t.Tensor,
	mel, postnet:              ^t.Tensor, // masked L1 on the log-mel before and after the postnet
	duration, pitch, energy:   ^t.Tensor, // masked MSE (log(1 + frames), normalised pitch / energy)
	forward_sum:               ^t.Tensor, // CTC over the aligner's attention
	bin:                       ^t.Tensor, // binarisation: -log soft attention on the hard path
	durations:                 []int, // [B·S] frames per symbol (MAS)
	log_attn:                  [][]f64, // per utterance [T_b, S_b] soft attention (log), host copies
}

// Loss weights; `bin` ramps up from 0 during training (see Train_Config).
Loss_Weights :: struct {
	mel, postnet, duration, pitch, energy, forward_sum, bin: f64,
}

LOSS_WEIGHTS_DEFAULT :: Loss_Weights {
	mel         = 1,
	postnet     = 1,
	duration    = 1,
	pitch       = 1,
	energy      = 1,
	forward_sum = 1,
	bin         = 0,
}

// The training forward pass: aligner (soft attention, forward-sum loss, MAS
// durations, binarisation loss), encoder, variance predictors with the
// targets of the MAS durations (teacher forcing), length regulator, decoder,
// postnet, and the weighted sum of the losses. Call inside a graph scope;
// the host slices of the result are allocated with `allocator`.
acoustic_forward :: proc(m: ^Acoustic_Model, ab: ^Acoustic_Batch, w: Loss_Weights, training: bool, scope: ^t.Graph_Scope, allocator := context.allocator) -> (out: Acoustic_Losses) {
	cfg := m.cfg
	emb := nn.embedding_layer_forward(&m.embed, ab.ids) // [B, S, d]
	dur_target, pitch_target, energy_target := align_and_targets(m, ab, emb, true, w.bin > 0, &out, allocator)
	spk := batch_speaker(m, ab)

	// encoder and variance adaptor
	x := nn.positional_encoding_forward(&m.pos, emb)
	for &b in m.encoder {x = fft_block_forward(&b, x, ab.src_key_mask, cfg.dropout, training)}
	x = add_speaker(m, x, spk, ab.B, ab.S)
	dur_pred := predictor_forward(&m.duration, x, cfg.pred_dropout, training)
	pitch_pred := predictor_forward(&m.pitch, x, cfg.pred_dropout, training)
	x = t.tensor_add(x, nn.conv1d_layer_forward(&m.pitch_embed, pitch_target))
	energy_pred := predictor_forward(&m.energy, x, cfg.pred_dropout, training)
	x = t.tensor_add(x, nn.conv1d_layer_forward(&m.energy_embed, energy_target))

	// length regulator, decoder, postnet
	y, _ := t.tensor_length_regulate(x, out.durations, ab.T, allocator = t.graph_allocator(scope))
	y = nn.positional_encoding_forward(&m.pos, y)
	y = decoder_forward(m, y, ab.mel_key_mask, spk, ab.B, ab.T, training)
	mel := t.tensor_reshape(nn.linear_forward(&m.mel_out, y), ab.mel.shape)
	post := postnet_forward(m, mel, training)

	sq :: proc(a, b: ^t.Tensor) -> ^t.Tensor {d := t.tensor_sub(a, b); return t.tensor_mul(d, d)}
	l1 :: proc(a, b: ^t.Tensor) -> ^t.Tensor {return t.tensor_abs(t.tensor_sub(a, b))}
	out.mel = t.tensor_masked_mean(l1(mel, ab.mel), ab.mel_mask)
	out.postnet = t.tensor_masked_mean(l1(post, ab.mel), ab.mel_mask)
	out.duration = t.tensor_masked_mean(sq(t.tensor_reshape(dur_pred, dur_target.shape), dur_target), ab.src_mask)
	out.pitch = t.tensor_masked_mean(sq(t.tensor_reshape(pitch_pred, pitch_target.shape), pitch_target), ab.src_mask)
	out.energy = t.tensor_masked_mean(sq(t.tensor_reshape(energy_pred, energy_target.shape), energy_target), ab.src_mask)
	total := t.tensor_scale(out.mel, w.mel)
	total = t.tensor_add(total, t.tensor_scale(out.postnet, w.postnet))
	total = t.tensor_add(total, t.tensor_scale(out.duration, w.duration))
	total = t.tensor_add(total, t.tensor_scale(out.pitch, w.pitch))
	total = t.tensor_add(total, t.tensor_scale(out.energy, w.energy))
	total = t.tensor_add(total, t.tensor_scale(out.forward_sum, w.forward_sum))
	if out.bin != nil {
		total = t.tensor_add(total, t.tensor_scale(out.bin, w.bin))
	}
	out.total = total
	return out
}

// The pitch predictor's loss alone, for fitting a new pitch predictor to a
// trained model (acoustic_fit_pitch): the targets as in acoustic_forward, the
// encoder without dropout, and its output detached, so only the pitch
// predictor gets gradients. Without `training` (no dropout) the result equals
// acoustic_forward's pitch term with training off. Call inside a graph scope.
pitch_fit_forward :: proc(m: ^Acoustic_Model, ab: ^Acoustic_Batch, training: bool, allocator := context.allocator) -> ^t.Tensor {
	cfg := m.cfg
	emb := nn.embedding_layer_forward(&m.embed, ab.ids)
	out: Acoustic_Losses
	_, pitch_target, _ := align_and_targets(m, ab, emb, false, false, &out, allocator)
	x := nn.positional_encoding_forward(&m.pos, emb)
	for &b in m.encoder {x = fft_block_forward(&b, x, ab.src_key_mask, cfg.dropout, false)}
	x = t.tensor_detach(add_speaker(m, x, batch_speaker(m, ab), ab.B, ab.S))
	pred := predictor_forward(&m.pitch, x, cfg.pred_dropout, training)
	d := t.tensor_sub(t.tensor_reshape(pred, pitch_target.shape), pitch_target)
	return t.tensor_masked_mean(t.tensor_mul(d, d), ab.src_mask)
}

// The aligner part of the forward pass and the per-symbol targets: soft
// attention, MAS durations (into out.durations and out.log_attn) and, with
// `losses`, the forward-sum loss and with `bin` also the binarisation loss
// (out.forward_sum, out.bin); returned are the duration, pitch and energy
// targets of the durations.
@(private)
align_and_targets :: proc(m: ^Acoustic_Model, ab: ^Acoustic_Batch, emb: ^t.Tensor, losses, bin: bool, out: ^Acoustic_Losses, allocator := context.allocator) -> (dur_target, pitch_target, energy_target: ^t.Tensor) {
	cfg := m.cfg
	B, S, T := ab.B, ab.S, ab.T
	on_device := t.tensor_is_on_device(m.embed.weight)
	// aligner
	a := &m.aligner
	keys := nn.conv1d_layer_forward(&a.key2, t.tensor_relu(nn.conv1d_layer_forward(&a.key1, emb)))
	q := t.tensor_relu(nn.conv1d_layer_forward(&a.query1, ab.mel))
	q = t.tensor_relu(nn.conv1d_layer_forward(&a.query2, q))
	queries := nn.conv1d_layer_forward(&a.query3, q)
	A := cfg.align_channels
	keys_flat := t.tensor_reshape(keys, {1, B * S, A, 1})
	queries_flat := t.tensor_reshape(queries, {1, B * T, A, 1})
	out.durations = make([]int, B * S, allocator)
	out.log_attn = make([][]f64, B, allocator)
	fs_sum, bin_sum: ^t.Tensor
	hard_total := 0
	for k in 0 ..< B {
		sk, tk := ab.src_len[k], ab.mel_len[k]
		kb := t.tensor_as_matrix(t.tensor_index_select_time(keys_flat, ab.src_rows[k]), sk, A) // [S_b, A]
		qb := t.tensor_as_matrix(t.tensor_index_select_time(queries_flat, ab.mel_rows[k]), tk, A) // [T_b, A]
		kb.shape = {sk, A, 1, 1}
		qb.shape = {tk, A, 1, 1}
		// logits = -temperature · |q - k|²; the |q|² term is the same for every
		// symbol of a frame, so it drops out of the softmax over symbols
		k2 := t.tensor_transpose(t.tensor_sum_dim1(t.tensor_mul(kb, kb))) // [1, S_b]
		qk := t.tensor_matmul(qb, t.tensor_transpose(kb)) // [T_b, S_b]
		dist := t.tensor_sub(t.tensor_matmul(ab.ones_t[k], k2), t.tensor_scale(qk, 2))
		logits := t.tensor_scale(dist, -cfg.align_temperature)
		logits.shape = {tk, sk, 1, 1}
		attn := t.tensor_add(t.tensor_log_softmax(logits), ab.log_prior[k]) // log attention with prior
		attn.shape = {tk, sk, 1, 1}

		// forward-sum: CTC with a blank of log-probability -1 before the symbols
		if losses {
			padded := t.tensor_concat({ab.blank[k], attn}, 1) // [T_b, S_b + 1]
			lp := t.tensor_log_softmax(padded)
			lp = t.tensor_reshape(lp, {1, tk, sk + 1, 1})
			fs := t.tensor_ctc_loss(lp, ab.ctc_targets[k], {tk}, {sk}, blank = 0)
			fs_sum = fs if fs_sum == nil else t.tensor_add(fs_sum, fs)
		}

		// soft attention (log) and the hard alignment through it
		soft := t.tensor_log_softmax(attn)
		soft.shape = {tk, sk, 1, 1}
		vals := t.tensor_values(soft)
		out.log_attn[k] = make([]f64, tk * sk, allocator)
		copy(out.log_attn[k], vals[:tk * sk])
		dur := monotonic_alignment(out.log_attn[k], tk, sk, context.temp_allocator)
		copy(out.durations[k * S:], dur)
		if losses && bin {
			hard := make([]f64, tk * sk, context.temp_allocator)
			at := 0
			for s in 0 ..< sk {
				for _ in 0 ..< dur[s] {
					hard[at * sk + s] = 1
					at += 1
				}
			}
			h := konst_new(hard, {tk, sk, 1, 1}, tk, sk)
			if on_device {gpu.to_device(h)}
			append(&ab.consts, h)
			bs := t.tensor_sum(t.tensor_mul(soft, h))
			bin_sum = bs if bin_sum == nil else t.tensor_add(bin_sum, bs)
			hard_total += tk
		}
	}
	if losses {
		out.forward_sum = t.tensor_scale(fs_sum, 1 / f64(B))
	}
	if bin_sum != nil {
		out.bin = t.tensor_scale(bin_sum, -1 / f64(hard_total))
	}

	// targets per symbol from the durations: log(1 + frames), and the mean
	// pitch (voiced frames) and energy over each symbol's frames, normalised
	log_dur := make([]f64, B * S, context.temp_allocator)
	pitch_t := make([]f64, B * S, context.temp_allocator)
	energy_t := make([]f64, B * S, context.temp_allocator)
	f0_max := pitch_outlier_limit(m)
	for k in 0 ..< B {
		at := 0
		for s in 0 ..< ab.src_len[k] {
			dd := out.durations[k * S + s]
			p_sum, p_n, e_sum := 0.0, 0, 0.0
			for i in at ..< at + dd {
				if v := f64(ab.f0[k * T + i]); v > 0 && v <= f0_max {
					p_sum += f64(v)
					p_n += 1
				}
				e_sum += f64(ab.energy[k * T + i])
			}
			at += dd
			log_dur[k * S + s] = math.ln(1 + f64(dd))
			pitch_t[k * S + s] = p_n > 0 ? (p_sum / f64(p_n) - m.f0_mean) / m.f0_std : 0
			energy_t[k * S + s] = dd > 0 ? (e_sum / f64(dd) - m.energy_mean) / m.energy_std : 0
		}
	}
	dur_target = konst(ab, log_dur, {B, S, 1, 1})
	pitch_target = konst(ab, pitch_t, {B, S, 1, 1})
	energy_target = konst(ab, energy_t, {B, S, 1, 1})
	if on_device {gpu.to_device([]^t.Tensor{dur_target, pitch_target, energy_target})}

	return
}

// An FFT block. With `cond` (scale and shift of ln1, then of ln2, each
// [B, T, d]) the output of each layer norm is multiplied by its scale and the
// shift is added: the conditional layer norm.
fft_block_forward :: proc(b: ^FFT_Block, x, key_mask: ^t.Tensor, p: f64, training: bool, cond: []^t.Tensor = nil) -> ^t.Tensor {
	a := t.tensor_dropout(nn.multi_head_attention_layer_forward(&b.attn, x, key_mask), p, training)
	h := nn.layer_norm_layer_forward(&b.ln1, t.tensor_add(x, a))
	if cond != nil {h = t.tensor_add(t.tensor_mul(h, cond[0]), cond[1])}
	f := nn.conv1d_layer_forward(&b.conv2, t.tensor_relu(nn.conv1d_layer_forward(&b.conv1, h)))
	f = t.tensor_dropout(f, p, training)
	out := nn.layer_norm_layer_forward(&b.ln2, t.tensor_add(h, f))
	if cond != nil {out = t.tensor_add(t.tensor_mul(out, cond[2]), cond[3])}
	return out
}

// `v` [B, d] (rows) as [B, T, d]: every time step a copy of its row.
@(private)
spread_time :: proc(v: ^t.Tensor, B, T, d: int) -> ^t.Tensor {
	zeros := make([]int, T, context.temp_allocator)
	return t.tensor_index_select_time(t.tensor_reshape(v, {B, 1, d, 1}), zeros)
}

// The speaker embeddings of a batch's utterances [B, speaker_dim]: for an
// adapted model its voice in every row (ones [B, 1] times the voice, so the
// voice gets the gradient of all rows), else the batch's embeddings; nil for
// a single-speaker model. Call inside a graph scope.
batch_speaker :: proc(m: ^Acoustic_Model, ab: ^Acoustic_Batch) -> ^t.Tensor {
	if m.cfg.speaker_dim <= 0 {return nil}
	if m.voice == nil {
		assert(ab.speaker != nil, "acoustic: a multi-speaker model needs the speaker embeddings of the batch")
		return ab.speaker
	}
	ones := make([]f64, ab.B, context.temp_allocator)
	for &v in ones {v = 1}
	o := konst(ab, ones, {ab.B, 1, 1, 1}, ab.B, 1)
	if t.tensor_is_on_device(m.voice) {gpu.to_device(o)}
	return t.tensor_matmul(o, m.voice)
}

// x [B, S, d] plus the projected speaker embedding at every symbol; x
// itself for a single-speaker model.
add_speaker :: proc(m: ^Acoustic_Model, x, speaker: ^t.Tensor, B, S: int) -> ^t.Tensor {
	if m.cfg.speaker_dim <= 0 {return x}
	return t.tensor_add(x, spread_time(nn.linear_forward(&m.speaker_proj, speaker), B, S, m.cfg.d_model))
}

// The decoder blocks over y [B, T, d], with the conditional layer norms of a
// multi-speaker model.
decoder_forward :: proc(m: ^Acoustic_Model, y, key_mask, speaker: ^t.Tensor, B, T: int, training: bool) -> ^t.Tensor {
	y := y
	d := m.cfg.d_model
	for &b, i in m.decoder {
		if m.cfg.speaker_dim <= 0 {
			y = fft_block_forward(&b, y, key_mask, m.cfg.dropout, training)
			continue
		}
		c := &m.cond[i]
		cond := [4]^t.Tensor {
			spread_time(nn.linear_forward(&c.scale1, speaker), B, T, d),
			spread_time(nn.linear_forward(&c.shift1, speaker), B, T, d),
			spread_time(nn.linear_forward(&c.scale2, speaker), B, T, d),
			spread_time(nn.linear_forward(&c.shift2, speaker), B, T, d),
		}
		y = fft_block_forward(&b, y, key_mask, m.cfg.dropout, training, cond[:])
	}
	return y
}

predictor_forward :: proc(v: ^Variance_Predictor, x: ^t.Tensor, p: f64, training: bool) -> ^t.Tensor {
	h := t.tensor_relu(nn.conv1d_layer_forward(&v.conv1, x))
	h = t.tensor_dropout(nn.layer_norm_layer_forward(&v.ln1, h), p, training)
	h = t.tensor_relu(nn.conv1d_layer_forward(&v.conv2, h))
	h = t.tensor_dropout(nn.layer_norm_layer_forward(&v.ln2, h), p, training)
	return nn.linear_forward(&v.out, h) // [B, S, 1]
}

// mel + postnet(mel): conv1d layers with tanh and dropout between them (no
// batch norm), the last one linear.
postnet_forward :: proc(m: ^Acoustic_Model, mel: ^t.Tensor, training: bool) -> ^t.Tensor {
	if len(m.postnet) == 0 {
		return mel
	}
	h := mel
	for &c, i in m.postnet {
		h = nn.conv1d_layer_forward(&c, h)
		if i < len(m.postnet) - 1 {
			h = t.tensor_tanh(h)
		}
		h = t.tensor_dropout(h, m.cfg.postnet_dropout, training)
	}
	return t.tensor_add(mel, h)
}

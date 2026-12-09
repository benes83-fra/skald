/*
The acoustic model: phoneme symbols to log-mel frames (FastSpeech 2, Ren et
al. 2021, with the alignment learning of Badlani et al. 2022 as in FastPitch
and RAD-TTS), trained with wotan. Guide: docs/acoustic_guide.md.

    symbols ─► embedding ─► encoder ─(+)─► duration, pitch, energy ─► length regulator ─► decoder ─► mel ─► postnet
                    │                 │                                                    │
                    │      speaker embedding ─► linear            speaker embedding ─► conditional layer norm
                    └─► aligner (with the target mel) ─► durations for training

A multi-speaker model (speaker_dim > 0) takes a speaker embedding (the S8
encoder's d-vector) per utterance: a linear projection of it is added to the
encoder output, and every layer norm of the decoder is followed by a scale
and shift computed from it by two linear layers (the conditional layer norm
of AdaSpeech, Chen et al. 2021). The projection and the shift layers start
at 0 and the scale layers at weights 0 and bias 1, so a new multi-speaker
model computes exactly what the same model without speakers computes (and a
model started from a trained single-speaker model, acoustic_init_from,
starts as that model). They still learn: their weight gradients are the
speaker embedding times the gradient of their output.

An adapted model (acoustic_set_voice, adapt.odin) is a multi-speaker model
fine-tuned on one target speaker: it holds that speaker's embedding as a
trainable parameter, m.voice, and uses it for every utterance.
*/
package acoustic

import l "../../wotan/wotan/linalg"
import nn "../../wotan/wotan/nn"
import t "../../wotan/wotan/tensor"
import text "../text"
import "core:math/rand"

Acoustic_Config :: struct {
	d_model:          int,
	heads:            int,
	d_ff:             int, // feed-forward width of the FFT blocks
	ff_kernel:        int, // first feed-forward convolution (the second has kernel 1)
	enc_layers:       int,
	dec_layers:       int,
	pred_filter:      int, // duration, pitch and energy predictors
	pred_kernel:      int,
	postnet_layers:   int, // 0: no postnet
	postnet_channels: int,
	postnet_kernel:   int,
	n_mels:           int,
	align_channels:   int, // width of the aligner's keys and queries
	dropout:          f64, // FFT blocks
	pred_dropout:     f64,
	postnet_dropout:  f64,
	align_temperature: f64,
	speaker_dim:      int, // length of the speaker embedding; 0: single speaker
}

// The base size fixed in S5 (docs/decisions/s5_throughput.md): the layout of
// ming024/FastSpeech2 with FastPitch's pitch and energy embeddings and the
// RAD-TTS aligner.
ACOUSTIC_BASE :: Acoustic_Config {
	d_model           = 256,
	heads             = 2,
	d_ff              = 1024,
	ff_kernel         = 9,
	enc_layers        = 4,
	dec_layers        = 6,
	pred_filter       = 256,
	pred_kernel       = 3,
	postnet_layers    = 5,
	postnet_channels  = 512,
	postnet_kernel    = 5,
	n_mels            = 100,
	align_channels    = 80,
	dropout           = 0.2,
	pred_dropout      = 0.5,
	postnet_dropout   = 0.5,
	align_temperature = 0.0005,
}

// Longest mel sequence the positional encoding covers (LJSpeech's longest
// utterance has 945 frames, about 10 s).
MAX_FRAMES :: 2048

// Feed-forward transformer block (post-LayerNorm): self-attention with a
// key-padding mask, then conv1d(d -> d_ff, ff_kernel), ReLU, conv1d(d_ff -> d, 1).
FFT_Block :: struct {
	attn:         nn.MultiHeadAttentionLayer,
	ln1, ln2:     nn.LayerNormLayer,
	conv1, conv2: nn.Conv1dLayer,
}

// conv1d, ReLU, LayerNorm, dropout, twice, then a linear layer to one value
// per symbol.
Variance_Predictor :: struct {
	conv1, conv2: nn.Conv1dLayer,
	ln1, ln2:     nn.LayerNormLayer,
	out:          nn.LinearLayer,
}

// The aligner (Badlani et al. 2022): keys from the symbol embeddings, queries
// from the target mel, attention logits -temperature * squared distance.
Aligner :: struct {
	key1, key2:           nn.Conv1dLayer, // d -> 2d (kernel 3), ReLU, 2d -> A (kernel 1)
	query1, query2, query3: nn.Conv1dLayer, // M -> 2M (3), ReLU, 2M -> M (1), ReLU, M -> A (1)
}

// The conditional layer norms of a decoder block: scale and shift of the
// output of ln1 and of ln2, each a linear layer from the speaker embedding.
Cond_Norm :: struct {
	scale1, shift1, scale2, shift2: nn.LinearLayer,
}

Acoustic_Model :: struct {
	cfg:          Acoustic_Config,
	embed:        nn.EmbeddingLayer,
	pos:          nn.PositionalEncoding,
	encoder:      []FFT_Block,
	decoder:      []FFT_Block,
	duration:     Variance_Predictor,
	pitch:        Variance_Predictor,
	energy:       Variance_Predictor,
	pitch_embed:  nn.Conv1dLayer, // 1 -> d, kernel 3: the pitch value of each symbol
	energy_embed: nn.Conv1dLayer,
	mel_out:      nn.LinearLayer,
	postnet:      []nn.Conv1dLayer,
	aligner:      Aligner,
	speaker_proj: nn.LinearLayer, // speaker_dim -> d (multi-speaker only)
	cond:         []Cond_Norm, // one per decoder block (multi-speaker only)
	// The voice of an adapted model (acoustic_set_voice), [1, speaker_dim]: a
	// trainable speaker embedding used for every utterance in place of the
	// embedding a batch or synthesize brings; nil for a base model.
	voice:        ^t.Tensor,
	// normalisation of the pitch and energy targets (training set statistics)
	f0_mean, f0_std:         f64,
	energy_mean, energy_std: f64,
}

// A new model with random weights from core:math/rand (seed it with rand.reset).
acoustic_model_new :: proc(cfg := ACOUSTIC_BASE) -> Acoustic_Model {
	d := cfg.d_model
	m := Acoustic_Model {
		cfg         = cfg,
		embed       = nn.embedding_layer_new(text.SYMBOL_COUNT, d),
		pos         = nn.positional_encoding_new(MAX_FRAMES, d),
		encoder     = make([]FFT_Block, cfg.enc_layers),
		decoder     = make([]FFT_Block, cfg.dec_layers),
		duration    = predictor_new(cfg),
		pitch       = predictor_new(cfg),
		energy      = predictor_new(cfg),
		pitch_embed = nn.conv1d_layer_new(1, d, 3, padding = 1),
		energy_embed = nn.conv1d_layer_new(1, d, 3, padding = 1),
		mel_out     = nn.linear_layer_new(d, cfg.n_mels),
		postnet     = make([]nn.Conv1dLayer, cfg.postnet_layers),
		f0_std      = 1,
		energy_std  = 1,
	}
	for &b in m.encoder {b = fft_block_new(cfg)}
	for &b in m.decoder {b = fft_block_new(cfg)}
	for &c, i in m.postnet {
		c_in := i == 0 ? cfg.n_mels : cfg.postnet_channels
		c_out := i == cfg.postnet_layers - 1 ? cfg.n_mels : cfg.postnet_channels
		c = nn.conv1d_layer_new(c_in, c_out, cfg.postnet_kernel, padding = cfg.postnet_kernel / 2)
	}
	A, M := cfg.align_channels, cfg.n_mels
	m.aligner = Aligner {
		key1   = nn.conv1d_layer_new(d, 2 * d, 3, padding = 1),
		key2   = nn.conv1d_layer_new(2 * d, A, 1),
		query1 = nn.conv1d_layer_new(M, 2 * M, 3, padding = 1),
		query2 = nn.conv1d_layer_new(2 * M, M, 1),
		query3 = nn.conv1d_layer_new(M, A, 1),
	}
	// Symbol embeddings ~ N(0, 1), as torch.nn.Embedding in FastSpeech 2.
	// wotan's default, Uniform(+-1/sqrt(d)), makes them 20 times weaker than
	// the positional encoding (rms 0.71); the encoder then learns from the
	// positions alone and its output stops depending on the symbols.
	for &v in m.embed.weight.data.data {v = rand.norm_float64()}
	if cfg.speaker_dim > 0 {
		m.speaker_proj = cond_linear_new(cfg.speaker_dim, d, 0)
		m.cond = make([]Cond_Norm, cfg.dec_layers)
		for &c in m.cond {
			c = {
				scale1 = cond_linear_new(cfg.speaker_dim, d, 1),
				shift1 = cond_linear_new(cfg.speaker_dim, d, 0),
				scale2 = cond_linear_new(cfg.speaker_dim, d, 1),
				shift2 = cond_linear_new(cfg.speaker_dim, d, 0),
			}
		}
	}
	return m
}

// A linear layer with weights 0 and every bias `bias`.
@(private)
cond_linear_new :: proc(n_in, n_out: int, bias: f64) -> nn.LinearLayer {
	x := nn.linear_layer_new(n_in, n_out)
	for &v in x.weights.data.data {v = 0}
	for &v in x.bias.data.data {v = bias}
	return x
}

@(private)
fft_block_new :: proc(cfg: Acoustic_Config) -> FFT_Block {
	d := cfg.d_model
	return {
		attn = nn.multi_head_attention_layer_new(d, cfg.heads),
		ln1 = nn.layer_norm_layer_new(d),
		ln2 = nn.layer_norm_layer_new(d),
		conv1 = nn.conv1d_layer_new(d, cfg.d_ff, cfg.ff_kernel, padding = cfg.ff_kernel / 2),
		conv2 = nn.conv1d_layer_new(cfg.d_ff, d, 1),
	}
}

@(private)
predictor_new :: proc(cfg: Acoustic_Config) -> Variance_Predictor {
	f, k := cfg.pred_filter, cfg.pred_kernel
	return {
		conv1 = nn.conv1d_layer_new(cfg.d_model, f, k, padding = k / 2),
		conv2 = nn.conv1d_layer_new(f, f, k, padding = k / 2),
		ln1 = nn.layer_norm_layer_new(f),
		ln2 = nn.layer_norm_layer_new(f),
		out = nn.linear_layer_new(f, 1),
	}
}

acoustic_model_free :: proc(m: ^Acoustic_Model) {
	ps := acoustic_parameters(m, context.temp_allocator)
	defer delete(ps)
	for p in ps {t.tensor_free(p)}
	nn.positional_encoding_free(&m.pos)
	delete(m.encoder)
	delete(m.decoder)
	delete(m.postnet)
	delete(m.cond)
	m^ = {}
}

// A variance predictor's parameters in acoustic_parameters order.
predictor_parameters :: proc(ps: ^[dynamic]^t.Tensor, v: ^Variance_Predictor) {
	append(ps, v.conv1.weight, v.conv1.bias, v.ln1.gamma, v.ln1.beta, v.conv2.weight, v.conv2.bias, v.ln2.gamma, v.ln2.beta, v.out.weights, v.out.bias)
}

// Gives the pitch predictor new random weights (from core:math/rand; seed it
// with rand.reset) and, with `opt`, clears their Adam moments and step counts,
// so it trains again from the start while the rest of the model and its
// optimizer state stay as they are. The rest of the model never sees the
// predicted pitch during training (the pitch embedding gets the target), so
// it is unaffected. The parameters and moments must be on the host: call it
// after acoustic_load and before moving the model to the device.
acoustic_reset_pitch_predictor :: proc(m: ^Acoustic_Model, opt: ^nn.Adam = nil) -> bool {
	fresh := predictor_new(m.cfg)
	old_ps := make([dynamic]^t.Tensor, context.temp_allocator)
	new_ps := make([dynamic]^t.Tensor, context.temp_allocator)
	predictor_parameters(&old_ps, &m.pitch)
	predictor_parameters(&new_ps, &fresh)
	defer for p in new_ps {t.tensor_free(p)}
	idx := make([]int, len(old_ps), context.temp_allocator)
	for p, k in old_ps {
		if t.tensor_is_on_device(p) || len(p.data.data) != len(new_ps[k].data.data) {
			return false
		}
		idx[k] = -1
		if opt != nil {
			for q, i in opt.parameters {
				if q == p {idx[k] = i}
			}
			if idx[k] < 0 || opt.moment_1[idx[k]] == nil || opt.moment_2[idx[k]] == nil {
				return false
			}
		}
	}
	for p, k in old_ps {
		copy(p.data.data, new_ps[k].data.data)
		if i := idx[k]; i >= 0 {
			for &v in opt.moment_1[i] {v = 0}
			for &v in opt.moment_2[i] {v = 0}
			opt.steps[i] = 0
		}
	}
	return true
}

// Every parameter tensor in a fixed order (optimizer, device, checkpoints,
// and the PyTorch reference tools/ref/acoustic_ref.py). The speaker layers of
// a multi-speaker model come last, so its first parameters are those of the
// same model without speakers.
acoustic_parameters :: proc(m: ^Acoustic_Model, allocator := context.allocator) -> [dynamic]^t.Tensor {
	ps := make([dynamic]^t.Tensor, allocator)
	lin :: proc(ps: ^[dynamic]^t.Tensor, x: ^nn.LinearLayer) {append(ps, x.weights, x.bias)}
	norm :: proc(ps: ^[dynamic]^t.Tensor, x: ^nn.LayerNormLayer) {append(ps, x.gamma, x.beta)}
	conv :: proc(ps: ^[dynamic]^t.Tensor, x: ^nn.Conv1dLayer) {append(ps, x.weight, x.bias)}
	block :: proc(ps: ^[dynamic]^t.Tensor, b: ^FFT_Block) {
		lin(ps, &b.attn.q_proj)
		lin(ps, &b.attn.k_proj)
		lin(ps, &b.attn.v_proj)
		lin(ps, &b.attn.out_proj)
		norm(ps, &b.ln1)
		conv(ps, &b.conv1)
		conv(ps, &b.conv2)
		norm(ps, &b.ln2)
	}
	append(&ps, m.embed.weight)
	for &b in m.encoder {block(&ps, &b)}
	predictor_parameters(&ps, &m.duration)
	predictor_parameters(&ps, &m.pitch)
	conv(&ps, &m.pitch_embed)
	predictor_parameters(&ps, &m.energy)
	conv(&ps, &m.energy_embed)
	for &b in m.decoder {block(&ps, &b)}
	lin(&ps, &m.mel_out)
	for &c in m.postnet {conv(&ps, &c)}
	a := &m.aligner
	conv(&ps, &a.key1)
	conv(&ps, &a.key2)
	conv(&ps, &a.query1)
	conv(&ps, &a.query2)
	conv(&ps, &a.query3)
	if m.cfg.speaker_dim > 0 {
		lin(&ps, &m.speaker_proj)
		for &c in m.cond {
			lin(&ps, &c.scale1)
			lin(&ps, &c.shift1)
			lin(&ps, &c.scale2)
			lin(&ps, &c.shift2)
		}
	}
	if m.voice != nil {
		append(&ps, m.voice)
	}
	return ps
}

// The parameters a multi-speaker model adds (the tail of acoustic_parameters,
// without the voice of an adapted model).
speaker_parameter_count :: proc(m: ^Acoustic_Model) -> int {
	if m.cfg.speaker_dim <= 0 {return 0}
	return 2 + 8 * len(m.cond)
}

// Makes `m` an adapted model speaking in the voice `v` (a speaker embedding of
// length cfg.speaker_dim, for example the mean embedding of the target
// speaker's recordings): m.voice is created, or overwritten, as a trainable
// parameter holding `v`. The model must be multi-speaker and on the host.
acoustic_set_voice :: proc(m: ^Acoustic_Model, v: []f64) -> bool {
	D := m.cfg.speaker_dim
	if D <= 0 || len(v) != D {
		return false
	}
	if m.voice == nil {
		m.voice = t.tensor_new(l.matrix_new(f64, 1, D), true)
		m.voice.shape = {1, D, 1, 1}
	} else if t.tensor_is_on_device(m.voice) {
		return false
	}
	copy(m.voice.data.data, v)
	return true
}

acoustic_parameter_count :: proc(m: ^Acoustic_Model) -> int {
	ps := acoustic_parameters(m, context.temp_allocator)
	defer delete(ps)
	n := 0
	for p in ps {n += t.tensor_numel(p)}
	return n
}

/*
The speaker encoder: a d-vector model (GE2E, Wan et al. 2018) in the layout
of the Real-Time-Voice-Cloning encoder (Jemine 2019), trained with wotan.
Guide: docs/speaker_guide.md.

    40-band log-mel ─► 3 LSTM layers ─► last hidden state ─► linear ─► ReLU ─► L2 normalisation ─► embedding

An utterance's embedding is the normalised mean of the embeddings of
1.6-second windows over it (see embed_utterance).
*/
package speaker

import gpu "../../wotan/wotan/gpu"
import l "../../wotan/wotan/linalg"
import nn "../../wotan/wotan/nn"
import t "../../wotan/wotan/tensor"
import "core:math"
import "core:math/rand"

Encoder_Config :: struct {
	sample_rate: int, // audio is resampled to this rate
	n_fft:       int,
	win_length:  int, // the Hann window, centred in n_fft
	hop:         int,
	n_mels:      int,
	mel_floor:   f64, // log(max(mel, mel_floor))
	level_db:    f64, // every utterance is scaled to this RMS level (dBFS)
	hidden:      int, // LSTM width
	layers:      int, // LSTM layers
	embed:       int, // embedding size
	frames:      int, // frames per window (training and inference)
}

// Real-Time-Voice-Cloning's encoder (3 LSTM layers of 256, a 256-dimensional
// embedding, 160-frame windows) on GE2E's features: 40-band log-mel of 16 kHz
// audio, 25 ms windows every 10 ms.
ENCODER_BASE :: Encoder_Config {
	sample_rate = 16000,
	n_fft       = 512,
	win_length  = 400,
	hop         = 160,
	n_mels      = 40,
	mel_floor   = 1e-5,
	level_db    = -30,
	hidden      = 256,
	layers      = 3,
	embed       = 256,
	frames      = 160,
}

Encoder :: struct {
	cfg:   Encoder_Config,
	lstm:  []nn.LSTMLayer,
	proj:  nn.LinearLayer, // hidden -> embed
	sim_w: ^t.Tensor, // [1, 1]: the GE2E loss's similarity scale (starts at 10)
	sim_b: ^t.Tensor, // [1, 1]: and offset (starts at -5)
}

// A new encoder with random weights from core:math/rand (seed it with
// rand.reset), initialised as PyTorch initialises nn.LSTM and nn.Linear:
// every LSTM weight U(±1/√hidden), the single bias the sum of two such draws
// (wotan's LSTM has one bias where PyTorch has b_ih and b_hh), the linear
// layer U(±1/√hidden).
encoder_new :: proc(cfg := ENCODER_BASE) -> Encoder {
	e := Encoder {
		cfg  = cfg,
		lstm = make([]nn.LSTMLayer, cfg.layers),
	}
	k := 1 / math.sqrt(f64(cfg.hidden))
	for &layer, i in e.lstm {
		layer = nn.lstm_layer_new(cfg.n_mels if i == 0 else cfg.hidden, cfg.hidden)
		for &x in layer.w_ih.data.data {x = rand.float64_range(-k, k)}
		for &x in layer.w_hh.data.data {x = rand.float64_range(-k, k)}
		for &x in layer.bias.data.data {x = rand.float64_range(-k, k) + rand.float64_range(-k, k)}
	}
	e.proj = nn.linear_layer_new(cfg.hidden, cfg.embed)
	for &x in e.proj.weights.data.data {x = rand.float64_range(-k, k)}
	for &x in e.proj.bias.data.data {x = rand.float64_range(-k, k)}
	e.sim_w = scalar_param(10)
	e.sim_b = scalar_param(-5)
	return e
}

@(private)
scalar_param :: proc(v: f64) -> ^t.Tensor {
	m := l.matrix_new(f64, 1, 1)
	m.data[0] = v
	x := t.tensor_new(m, true)
	x.shape = {1, 1, 1, 1}
	return x
}

encoder_free :: proc(e: ^Encoder) {
	for &layer in e.lstm {nn.lstm_layer_free(&layer)}
	delete(e.lstm)
	nn.linear_layer_free(&e.proj)
	t.tensor_free(e.sim_w)
	t.tensor_free(e.sim_b)
	e^ = {}
}

// The parameters in a fixed order (files and optimizer state follow it): per
// LSTM layer w_ih, w_hh, bias; the linear weight and bias; the similarity
// scale and offset.
encoder_parameters :: proc(e: ^Encoder, allocator := context.allocator) -> [dynamic]^t.Tensor {
	ps := make([dynamic]^t.Tensor, allocator)
	for layer in e.lstm {append(&ps, layer.w_ih, layer.w_hh, layer.bias)}
	append(&ps, e.proj.weights, e.proj.bias, e.sim_w, e.sim_b)
	return ps
}

encoder_to_device :: proc(e: ^Encoder) {
	ps := encoder_parameters(e, context.temp_allocator)
	gpu.to_device(ps[:])
}

encoder_on_device :: proc(e: ^Encoder) -> bool {
	return t.tensor_is_on_device(e.sim_w)
}

// Constant tensors made while building a graph, moved to the device with the
// model and freed together after the graph ends.
Consts :: struct {
	list:      [dynamic]^t.Tensor,
	on_device: bool,
}

consts_free :: proc(c: ^Consts) {
	for x in c.list {t.tensor_free(x)}
	delete(c.list)
	c.list = nil
}

konst :: proc(c: ^Consts, values: []f64, shape: [4]int, rows, cols: int) -> ^t.Tensor {
	m := l.matrix_new(f64, rows, cols)
	copy(m.data, values)
	x := t.tensor_new(m, false)
	x.shape = shape
	if c.on_device {gpu.to_device(x)}
	append(&c.list, x)
	return x
}

@(private)
filled :: proc(c: ^Consts, rows, cols: int, value: f64) -> ^t.Tensor {
	v := make([]f64, rows * cols, context.temp_allocator)
	for &x in v {x = value}
	return konst(c, v, {rows, cols, 1, 1}, rows, cols)
}

// Rows of x [n, d] divided by their length + eps (as Real-Time-Voice-Cloning).
@(private)
normalize_rows :: proc(c: ^Consts, x: ^t.Tensor, n, d: int, eps := 1e-5) -> ^t.Tensor {
	norm := t.tensor_add(t.tensor_sqrt(t.tensor_sum_dim1(t.tensor_mul(x, x))), filled(c, n, 1, eps)) // [n, 1]
	return t.tensor_div(x, t.tensor_matmul(norm, filled(c, 1, d, 1)))
}

// Embeddings [B, embed] (rows of unit length) of B windows of log-mel
// x [B, frames, n_mels]: the last hidden state of the LSTM stack through
// the linear layer, ReLU and L2 normalisation.
encoder_forward :: proc(e: ^Encoder, x: ^t.Tensor, c: ^Consts) -> ^t.Tensor {
	B, T, H := x.shape[0], x.shape[1], e.cfg.hidden
	zeros := make([]f64, B * H, context.temp_allocator)
	h := x
	for &layer in e.lstm {
		h0 := konst(c, zeros, {B, H, 1, 1}, B, H)
		c0 := konst(c, zeros, {B, H, 1, 1}, B, H)
		h = nn.lstm_layer_forward(&layer, h, h0, c0)
	}
	last := t.tensor_as_matrix(t.tensor_slice_time(h, T - 1, 1), B, H)
	raw := t.tensor_relu(nn.linear_forward(&e.proj, last)) // [B, embed]
	return normalize_rows(c, raw, B, e.cfg.embed)
}

// The GE2E softmax loss (Wan et al. 2018, eq. 6 with the exclusive centroids
// of eq. 8) of embeddings emb [N·M, embed], speaker-major (rows i·M ..
// i·M + M - 1 are speaker i), exactly as Real-Time-Voice-Cloning computes it:
// centroids are means of the speaker's embeddings divided by their length +
// 1e-5; an utterance is compared with its own speaker's centroid without
// itself and with every other speaker's full centroid; the similarities are
// scaled by sim_w, offset by sim_b, and the loss is the mean softmax
// cross-entropy against the own speaker.
ge2e_loss :: proc(e: ^Encoder, emb: ^t.Tensor, N, M: int, c: ^Consts) -> ^t.Tensor {
	B, E := N * M, e.cfg.embed
	onehot := make([]f64, B * N, context.temp_allocator) // [B, N]: 1 at the own speaker
	member := make([]f64, N * B, context.temp_allocator) // [N, B]: its transpose
	targets := make([]int, B, context.temp_allocator)
	for i in 0 ..< B {
		onehot[i * N + i / M] = 1
		member[(i / M) * B + i] = 1
		targets[i] = i / M
	}
	own_mask := konst(c, onehot, {B, N, 1, 1}, B, N)
	other := make([]f64, B * N, context.temp_allocator)
	for &x, i in other {x = 1 - onehot[i]}
	other_mask := konst(c, other, {B, N, 1, 1}, B, N)
	sums := t.tensor_matmul(konst(c, member, {N, B, 1, 1}, N, B), emb) // [N, E]
	incl := normalize_rows(c, t.tensor_scale(sums, 1 / f64(M)), N, E)
	excl := t.tensor_scale(t.tensor_sub(t.tensor_matmul(own_mask, sums), emb), 1 / f64(M - 1)) // [B, E]
	excl = normalize_rows(c, excl, B, E)
	own := t.tensor_sum_dim1(t.tensor_mul(emb, excl)) // [B, 1]
	sim := t.tensor_mul(t.tensor_matmul(emb, t.tensor_transpose(incl)), other_mask)
	sim = t.tensor_add(sim, t.tensor_mul(t.tensor_matmul(own, filled(c, 1, N, 1)), own_mask))
	w := t.tensor_matmul(t.tensor_matmul(filled(c, B, 1, 1), e.sim_w), filled(c, 1, N, 1))
	b := t.tensor_matmul(t.tensor_matmul(filled(c, B, 1, 1), e.sim_b), filled(c, 1, N, 1))
	logits := t.tensor_add(t.tensor_mul(sim, w), b)
	return t.tensor_cross_entropy_loss(logits, targets)
}

Step_Result :: struct {
	loss:      f64,
	grad_norm: f64, // global gradient norm before clipping (after the 0.01 scaling)
}

// Real-Time-Voice-Cloning's training settings: Adam 1e-4; the similarity
// scale and offset get 0.01 of their gradient; the global gradient norm is
// clipped to 3.
LEARNING_RATE :: 1e-4
SIM_GRAD_SCALE :: 0.01
CLIP_NORM :: 3.0

encoder_optimizer :: proc(e: ^Encoder, lr := LEARNING_RATE) -> nn.Adam {
	opt := nn.adam_new(lr)
	ps := encoder_parameters(e, context.temp_allocator)
	for p in ps {nn.adam_add_param(&opt, p)}
	return opt
}

// One training step on log-mel windows x [N·M, frames, n_mels] (speaker-
// major): the GE2E loss, its gradients, the 0.01 scaling of the similarity
// parameters' gradients, clipping, an Adam update. With `grads`, the sum and
// sum of squares of every parameter's gradient after the scaling and before
// clipping are appended (for the reference tests).
encoder_step :: proc(e: ^Encoder, opt: ^nn.Adam, x: ^t.Tensor, N, M: int, scope: ^t.Graph_Scope, grads: ^[dynamic]f64 = nil) -> (r: Step_Result) {
	c := Consts {
		on_device = encoder_on_device(e),
	}
	t.graph_begin(scope)
	nn.adam_zero_grad(opt)
	emb := encoder_forward(e, x, &c)
	loss := ge2e_loss(e, emb, N, M, &c)
	t.tensor_backward(loss)
	r.loss = t.tensor_item(loss)
	t.graph_end(scope)
	consts_free(&c)
	for p in ([]^t.Tensor{e.sim_w, e.sim_b}) {
		g := t.tensor_grad_values(p)
		for &v in g {v *= SIM_GRAD_SCALE}
		t.tensor_mark_grad_host_dirty(p)
	}
	if grads != nil {
		for p in opt.parameters {
			s, s2 := 0.0, 0.0
			for g in t.tensor_grad_values(p) {
				s += g
				s2 += g * g
			}
			append(grads, s, s2)
		}
	}
	r.grad_norm = nn.clip_grad_norm(opt, CLIP_NORM)
	nn.adam_step(opt)
	return
}

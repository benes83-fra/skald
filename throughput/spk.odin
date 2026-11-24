package throughput

import nn "../wotan/wotan/nn"
import t "../wotan/wotan/tensor"
import "core:math/rand"

// Speaker encoder (GE2E, Wan et al. 2018; layout of CorentinJ's
// Real-Time-Voice-Cloning encoder): 3 LSTM layers over 160 frames (1.6 s) of
// 40-band log-mel, the last hidden state through a linear layer to a
// 256-dimensional embedding, ReLU, L2 normalisation. Loss: cosine similarity
// of every embedding to every speaker centroid, scaled, softmax cross-entropy
// against its own speaker. A batch is `batch` speakers x 10 utterances.
// (The exact GE2E loss leaves an utterance out of its own centroid; the cost
// is the same.) GE2E's large model also projects each LSTM layer to 256; the
// sketch omits that projection. Inputs are fixed random log-mels: the cost
// does not depend on their values.
Spk_Size :: struct {
	hidden: int,
}

spk_size :: proc(name: string) -> (s: Spk_Size, ok: bool) {
	switch name {
	case "small":
		return {hidden = 256}, true // Real-Time-Voice-Cloning
	case "base":
		return {hidden = 512}, true
	case "large":
		return {hidden = 768}, true // GE2E text-independent model
	}
	return {}, false
}

SPK_LAYERS :: 3
SPK_FRAMES :: 160
SPK_MELS :: 40
SPK_EMBED :: 256
SPK_UTTS :: 10

Spk :: struct {
	size:      Spk_Size,
	lstm:      [SPK_LAYERS]nn.LSTMLayer,
	proj:      nn.LinearLayer,
	opt:       nn.Adam,
	x:         ^t.Tensor, // [B, 160, 40]
	h0:        [SPK_LAYERS]^t.Tensor,
	c0:        [SPK_LAYERS]^t.Tensor,
	ones:      ^t.Tensor, // [1, 256]
	average:   ^t.Tensor, // [speakers, B]: centroid weights
	targets:   []int,
	B, N:      int,
}

spk_model :: proc(size_name: string) -> (m: Model, ok: bool) {
	sz := spk_size(size_name) or_return
	rand.reset(13)
	k := new(Spk)
	k.size = sz
	N := batch
	B := N * SPK_UTTS
	k.B, k.N = B, N
	H := sz.hidden
	for i in 0 ..< SPK_LAYERS {
		k.lstm[i] = nn.lstm_layer_new(SPK_MELS if i == 0 else H, H)
		zeros := make([]f64, B * H, context.temp_allocator)
		k.h0[i] = _const(zeros, {B, H, 1, 1}, B, H)
		k.c0[i] = _const(zeros, {B, H, 1, 1}, B, H)
	}
	k.proj = nn.linear_layer_new(H, SPK_EMBED)
	x := make([]f64, B * SPK_FRAMES * SPK_MELS, context.temp_allocator)
	for &v in x {v = rand.norm_float64() - 4}
	k.x = _const(x, {B, SPK_FRAMES, SPK_MELS, 1})
	ones := make([]f64, SPK_EMBED, context.temp_allocator)
	for &v in ones {v = 1}
	k.ones = _const(ones, {1, SPK_EMBED, 1, 1}, 1, SPK_EMBED)
	avg := make([]f64, N * B, context.temp_allocator)
	k.targets = make([]int, B)
	for i in 0 ..< B {
		avg[(i / SPK_UTTS) * B + i] = 1.0 / SPK_UTTS
		k.targets[i] = i / SPK_UTTS
	}
	k.average = _const(avg, {N, B, 1, 1}, N, B)

	m = Model {
		name = "speaker encoder (3-layer LSTM, GE2E-style loss)",
		step = spk_step,
		data = k,
		units = f64(B),
		frames = f64(B * SPK_FRAMES),
	}
	for &layer in k.lstm {append(&m.params, layer.w_ih, layer.w_hh, layer.bias)}
	_linear_params(&m.params, &k.proj)
	k.opt = nn.adam_new(1e-4)
	for p in m.params {nn.adam_add_param(&k.opt, p)}
	append(&m.opts, &k.opt)
	append(&m.inputs, k.x, k.ones, k.average)
	for i in 0 ..< SPK_LAYERS {append(&m.inputs, k.h0[i], k.c0[i])}
	return m, true
}

// rows of e [n, 256] scaled to unit length
_l2_rows :: proc(k: ^Spk, e: ^t.Tensor) -> ^t.Tensor {
	norm := t.tensor_sqrt(t.tensor_sum_dim1(t.tensor_mul(e, e))) // [n, 1]
	return t.tensor_div(e, t.tensor_matmul(norm, k.ones))
}

spk_step :: proc(m: ^Model, scope: ^t.Graph_Scope) -> f64 {
	k := (^Spk)(m.data)
	t.graph_begin(scope)
	h := k.x
	for i in 0 ..< SPK_LAYERS {h = nn.lstm_layer_forward(&k.lstm[i], h, k.h0[i], k.c0[i])}
	last := t.tensor_slice_time(h, SPK_FRAMES - 1, 1) // [B, 1, H]
	e := t.tensor_relu(nn.linear_forward(&k.proj, last))
	e = t.tensor_as_matrix(e, k.B, SPK_EMBED)
	e.shape = {k.B, SPK_EMBED, 1, 1}
	e = _l2_rows(k, e)
	c := t.tensor_matmul(k.average, e) // [N, 256] centroids
	c.shape = {k.N, SPK_EMBED, 1, 1}
	c = _l2_rows(k, c)
	sim := t.tensor_scale(t.tensor_matmul(e, t.tensor_transpose(c)), 10) // [B, N]
	loss := t.tensor_cross_entropy_loss(sim, k.targets)
	t.tensor_backward(loss)
	value := t.tensor_item(loss)
	t.graph_end(scope)
	nn.adam_step(&k.opt)
	nn.adam_zero_grad(&k.opt)
	return value
}

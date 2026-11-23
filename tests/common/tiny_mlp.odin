// Shared by the CPU tests (tests/) and the GPU tests (gpu_tests/).
package common

import l "../../wotan/wotan/linalg"
import nn "../../wotan/wotan/nn"
import t "../../wotan/wotan/tensor"
import "core:math"

// A 3 -> 4 -> 2 MLP with tanh, trained three steps with MSE loss and Adam
// (lr 0.05) on 5 samples. Weights, biases, inputs and targets are closed-form,
// as in tools/ref/mlp_step.py, which computes the reference values with torch.
TINY_MLP_STEPS :: 3

// torch 2.1.0, float64 (python tools/ref/mlp_step.py)
REF_LOSSES := [?]f64{0.1591040882933526, 0.13292388853057815, 0.12674238566897478}
REF_W1 := [?]f64 {
	0.136308247718429,
	-0.08710534971672326,
	-0.43070317519909196,
	0.3086898943071539,
	0.4036486256875426,
	-0.106995669452747,
	-0.07572024382658568,
	0.1694673382620264,
	0.16999154756585097,
	-0.16452641917404823,
	0.3072702380619601,
	-0.0002571643597379207,
}
REF_B1 := [?]f64{-0.1290155581609699, 0.02927232483544831, 0.11002471125334938, 0.27269010205089966}
REF_W2 := [?]f64 {
	0.5394063680690745,
	0.32687961136316224,
	0.0882099395099225,
	0.27574884472207556,
	-0.03360107124675938,
	0.3323441910483043,
	-0.2533922090517736,
	-0.09334693713725649,
}
REF_B2 := [?]f64{0.0061884065702146355, -0.10332056626366456}

Tiny_Mlp_Result :: struct {
	losses: [TINY_MLP_STEPS]f64,
	params: [4][]f64, // W1 [3, 4], b1, W2 [4, 2], b2; allocated with the context allocator
}

// train_tiny_mlp runs the three steps. `to_device`, when given, moves the
// parameters and the data before training (the GPU tests pass gpu.to_device);
// results are read back through the sync accessors either way.
train_tiny_mlp :: proc(to_device: proc(xs: []^t.Tensor) = nil) -> (r: Tiny_Mlp_Result) {
	IN, HID, OUT, N :: 3, 4, 2, 5
	model := nn.sequential_new()
	defer nn.sequential_free(model)
	nn.sequential_add(model, nn.linear_layer_new(IN, HID), nn.Activation.Tanh, nn.linear_layer_new(HID, OUT))
	params := nn.sequential_parameters(model, context.temp_allocator)
	assert(len(params) == 4, "tiny MLP: expected W1, b1, W2, b2")
	for &v, k in params[0].data.data {i, j := k / HID, k % HID; v = 0.3 * math.sin(f64(1 + i + 2 * j))}
	for &v, j in params[1].data.data {v = 0.05 * f64(j)}
	for &v, k in params[2].data.data {i, j := k / OUT, k % OUT; v = 0.4 * math.cos(f64(i - j))}
	params[3].data.data[0], params[3].data.data[1] = 0.1, -0.1

	xm, ym := l.matrix_new(f64, N, IN), l.matrix_new(f64, N, OUT)
	for &v, k in xm.data {n, c := k / IN, k % IN; v = 0.8 * math.sin(f64(3 * n + c))}
	for &v, k in ym.data {n, m := k / OUT, k % OUT; v = 0.5 * math.cos(f64(n + 2 * m))}
	x, y := t.tensor_new(xm), t.tensor_new(ym)
	defer {t.tensor_free(x); t.tensor_free(y)}

	opt := nn.adam_new(0.05)
	defer nn.adam_free(&opt)
	for p in params {nn.adam_add_param(&opt, p)}
	if to_device != nil {
		to_device(params[:])
		to_device({x, y})
	}

	scope: t.Graph_Scope
	defer t.graph_scope_destroy(&scope)
	for step in 0 ..< TINY_MLP_STEPS {
		t.graph_begin(&scope)
		loss := t.tensor_mse_loss(nn.sequential_forward(model, x), y)
		t.tensor_backward(loss)
		r.losses[step] = t.tensor_item(loss)
		t.graph_end(&scope)
		nn.adam_step(&opt)
		nn.adam_zero_grad(&opt)
	}
	for p, i in params {r.params[i] = clone(t.tensor_values(p))}
	return
}

tiny_mlp_result_free :: proc(r: ^Tiny_Mlp_Result) {
	for p in r.params {delete(p)}
}

// max_rel_diff: max |a - b| / (1 + |b|) over two slices (+Inf if lengths differ)
max_rel_diff :: proc(a, b: []f64) -> f64 {
	if len(a) != len(b) {return math.INF_F64}
	worst := 0.0
	for v, i in a {
		d := abs(v - b[i]) / (1 + abs(b[i]))
		if math.is_nan(d) {return math.INF_F64}
		worst = max(worst, d)
	}
	return worst
}

// tiny_mlp_worst_diff: the largest difference of a run from the torch reference
tiny_mlp_worst_diff :: proc(r: Tiny_Mlp_Result) -> (losses, params: f64) {
	refs := [4][]f64{REF_W1[:], REF_B1[:], REF_W2[:], REF_B2[:]}
	l := r.losses
	losses = max_rel_diff(l[:], REF_LOSSES[:])
	for p, i in r.params {params = max(params, max_rel_diff(p, refs[i]))}
	return
}

@(private)
clone :: proc(v: []f64) -> []f64 {
	out := make([]f64, len(v))
	copy(out, v)
	return out
}

// throughput: the S5 gate. Times training steps of the planned models at
// three sizes on this machine's CPU (f64) or GPU (f32) and reports step time
// and memory, so model sizes and dataset subsets can be fixed before the long
// training runs (SPEC S5, decision record in docs/decisions/s5_throughput.md).
//
//     odin run throughput -o:speed -- <model> <size> <cpu|gpu> [steps] [batch]
//
// Models (sketches with the planned layer shapes, built from wotan layers; the
// trainable models come with S6-S9):
//     fs2    FastSpeech 2 acoustic model (S6; S9 adds speaker conditioning),
//            trained on real length-bucketed LJSpeech batches from the S4
//            feature store (<root>/prepared/ljspeech), default batch 16
//     vocos  Vocos GAN step (S7): discriminator then generator update with
//            multi-period and multi-resolution discriminators, 16384-sample
//            segments, default batch 16
//     spk    speaker encoder (S8): 3-layer LSTM over 160 frames of 40-band
//            log-mel, GE2E-style softmax loss, default 64 speakers x 10
//            utterances (batch = speakers)
// Sizes: small, base, large (see each model's file).
//
// The model sketches for fs2 and vocos follow wotan's examples/audio_profile
// (W7) with the sizes made configurable.
package throughput

import gpu "../wotan/wotan/gpu"
import nn "../wotan/wotan/nn"
import t "../wotan/wotan/tensor"
import "core:fmt"
import "core:os"
import "core:slice"
import "core:strconv"
import "core:time"

Model :: struct {
	name:    string,
	params:  [dynamic]^t.Tensor,
	opts:    [dynamic]^nn.Adam,
	inputs:  [dynamic]^t.Tensor, // constants moved to the device once
	step:    proc(m: ^Model, scope: ^t.Graph_Scope) -> f64,
	data:    rawptr,
	units:   f64, // work per step in the model's unit (utterances, segments, ...)
	frames:  f64, // mel frames per step (fs2: real frames of the batch)
}

batch := 0
on_gpu := false

main :: proc() {
	args := os.args
	if len(args) < 4 {
		fmt.eprintln("usage: throughput <fs2|vocos|spk> <small|base|large> <cpu|gpu> [steps] [batch]")
		os.exit(2)
	}
	model, size, device := args[1], args[2], args[3]
	steps := 8
	if len(args) > 4 {
		if n, ok := strconv.parse_int(args[4]); ok {steps = max(n, 3)}
	}
	if len(args) > 5 {
		if n, ok := strconv.parse_int(args[5]); ok {batch = max(n, 1)}
	}
	on_gpu = device == "gpu"
	if on_gpu && !gpu.init() {
		fmt.eprintln("no usable GPU:", gpu.init_error())
		os.exit(1)
	}

	m: Model
	ok := false
	switch model {
	case "fs2":
		if batch == 0 {batch = 16}
		m, ok = fs2_model(size, steps)
	case "vocos":
		if batch == 0 {batch = 16}
		m, ok = vocos_model(size)
	case "spk":
		if batch == 0 {batch = 64}
		m, ok = spk_model(size)
	case:
		fmt.eprintln("unknown model", model)
		os.exit(2)
	}
	if !ok {
		fmt.eprintfln("cannot build %s %s (unknown size, or the prepared LJSpeech is missing)", model, size)
		os.exit(1)
	}
	n_params := 0
	for p in m.params {n_params += t.tensor_numel(p)}
	if on_gpu {
		gpu.to_device(m.params[:])
		gpu.to_device(m.inputs[:])
	}
	fmt.printfln("%s, size %s, batch %d, %s: %.2f M parameters", m.name, size, batch, device, f64(n_params) / 1e6)

	scope: t.Graph_Scope
	ms := make([]f64, steps)
	units, frames := 0.0, 0.0
	fallbacks := 0
	for s in 0 ..< steps {
		if on_gpu {gpu.reset_stats()}
		start := time.tick_now()
		loss := m.step(&m, &scope)
		if on_gpu {gpu.synchronize()}
		free_all(context.temp_allocator)
		ms[s] = time.duration_milliseconds(time.tick_since(start))
		if s > 0 {
			units += m.units
			frames += m.frames
		}
		if on_gpu {
			gs := gpu.stats()
			for op in t.Op {fallbacks += gs.forward_fallbacks[op] + gs.backward_fallbacks[op]}
		}
		fmt.printfln("  step %d: %8.1f ms  loss %.4f", s + 1, ms[s], loss)
	}
	rest := ms[1:]
	mean := 0.0
	for v in rest {mean += v}
	mean /= f64(len(rest))
	pool, peak := 0.0, 0.0
	if on_gpu {
		gs := gpu.stats()
		pool, peak = f64(gs.pool_bytes) / 1e9, f64(gs.peak_live_bytes) / 1e9
	}
	fmt.printfln(
		"RESULT %s %s %s batch %d params %.2fM step_ms %.1f max_ms %.1f units_per_step %.1f frames_per_step %.0f peak_ws_gb %.2f pool_gb %.2f peak_live_gb %.2f fallbacks %d",
		model,
		size,
		device,
		batch,
		f64(n_params) / 1e6,
		mean,
		slice.max(rest),
		units / f64(len(rest)),
		frames / f64(len(rest)),
		f64(_peak_working_set()) / 1e9,
		pool,
		peak,
		fallbacks,
	)
	t.graph_scope_destroy(&scope)
	if on_gpu {gpu.shutdown()}
}

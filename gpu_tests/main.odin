// GPU test suite (a separate entry point: only programs that import wotan's
// gpu package need the wgpu-native library).
//
//     odin run gpu_tests -debug
//
// Without a usable GPU adapter it prints SKIP and exits with code 0, so CI
// machines without a GPU still build and run it. Exit code 1 if any check failed.
package main

import gpu "../wotan/wotan/gpu"
import t "../wotan/wotan/tensor"
import acoustic "../skald/acoustic"
import common "../tests/common"
import text "../skald/text"
import "core:fmt"
import "core:math"
import "core:mem"
import "core:os"

failures: int

check :: proc(ok: bool, format: string, args: ..any) {
	if !ok {
		failures += 1
		fmt.printf("    FAIL ")
		fmt.printfln(format, ..args)
	}
}

main :: proc() {
	exit_code := 0
	defer os.exit(exit_code)
	when ODIN_DEBUG {
		tracking: mem.Tracking_Allocator
		mem.tracking_allocator_init(&tracking, context.allocator)
		context.allocator = mem.tracking_allocator(&tracking)
		defer {
			for _, entry in tracking.allocation_map {
				fmt.eprintf("%v leaked %v bytes\n", entry.location, entry.size)
				exit_code = 1
			}
			for entry in tracking.bad_free_array {
				fmt.eprintf("%v bad free\n", entry.location)
				exit_code = 1
			}
			mem.tracking_allocator_destroy(&tracking)
		}
	}
	defer free_all(context.temp_allocator)

	if !gpu.init() {
		fmt.println("SKIP gpu_tests: no usable GPU adapter:", gpu.init_error())
		return
	}
	defer gpu.shutdown()
	info := gpu.device_info()
	fmt.printfln("GPU: %s (%v, %s)", info.name, info.backend, info.adapter_type)

	gpu_mlp_training_test()
	free_all(context.temp_allocator)
	gpu_g2p_parity_test()
	free_all(context.temp_allocator)
	gpu_acoustic_parity_test()
	free_all(context.temp_allocator)
	gpu_determinism_test()
	free_all(context.temp_allocator)

	if failures > 0 {
		fmt.printfln("\n%d GPU check(s) FAILED", failures)
		exit_code = 1
	} else {
		fmt.println("\nAll GPU checks passed")
	}
}

// The same three Adam steps as tests/training_test.odin with the model and
// the data on the GPU, which computes in f32: losses and parameters agree with
// torch's float64 values to 1e-5.
gpu_mlp_training_test :: proc() {
	fmt.println("gpu_mlp_training_test: three Adam steps of a 3-4-2 tanh MLP on the GPU against torch")
	gpu.reset_stats()
	r := common.train_tiny_mlp(proc(xs: []^t.Tensor) {gpu.to_device(xs)})
	defer common.tiny_mlp_result_free(&r)
	st := gpu.stats()
	fallbacks := 0
	for op in t.Op {fallbacks += st.forward_fallbacks[op] + st.backward_fallbacks[op]}
	dl, dp := common.tiny_mlp_worst_diff(r)
	check(dl <= 1e-5, "losses differ from torch by %.2e", dl)
	check(dp <= 1e-5, "parameters differ from torch by %.2e", dp)
	check(fallbacks == 0, "%d ops ran on the CPU fallback", fallbacks)
	fmt.printfln("    losses %.6f -> %.6f; max diff to torch: losses %.1e, parameters %.1e; %d launches", r.losses[0], r.losses[2], dl, dp, st.dispatches)
}

// The G2P transformer's parity run (tests/g2p_test.odin) with the model on
// the GPU, which computes in f32: the loss, every gradient and the first 30
// training losses agree with torch's float64 values to f32 precision, with
// no CPU fallback.
gpu_g2p_parity_test :: proc() {
	fmt.println("gpu_g2p_parity_test: G2P transformer on the GPU against PyTorch")
	gpu.reset_stats()
	m := common.g2p_parity_model()
	defer text.g2p_model_free(&m)
	r := common.g2p_parity_run(&m, proc(ps: []^t.Tensor) {gpu.to_device(ps)})
	defer delete(r.grads)
	st := gpu.stats()
	fallbacks := 0
	for op in t.Op {fallbacks += st.forward_fallbacks[op] + st.backward_fallbacks[op]}
	dl := abs(r.loss - common.REF_G2P_LOSS) / common.REF_G2P_LOSS
	dg := 0.0
	for k := 0; k < len(r.grads); k += 2 {
		ref := common.REF_G2P_GRADS[k + 1]
		if ref > 1e-12 {
			dg = max(dg, abs(math.sqrt(r.grads[k + 1]) - math.sqrt(ref)) / math.sqrt(ref))
		}
	}
	dt := 0.0
	for v, i in r.losses[:30] {
		dt = max(dt, abs(v - common.REF_G2P_TRAIN_LOSSES[i]) / common.REF_G2P_TRAIN_LOSSES[i])
	}
	check(dl <= 1e-5, "loss differs from torch by %.2e (relative)", dl)
	check(dg <= 1e-3, "gradient norms differ from torch by %.2e (relative)", dg)
	check(dt <= 1e-4, "first 30 training losses differ from torch by %.2e (relative)", dt)
	check(fallbacks == 0, "%d ops ran on the CPU fallback", fallbacks)
	fmt.printfln("    loss %.1e, gradient norms %.1e, first 30 training losses %.1e (relative to torch); %d launches, %d fallbacks", dl, dg, dt, st.dispatches, fallbacks)
}

// The acoustic model's parity run (tests/acoustic_test.odin) on the GPU: the
// same durations, the losses and gradient norms to f32 precision, the first
// 20 training losses, and no op on the CPU fallback.
gpu_acoustic_parity_test :: proc() {
	fmt.println("gpu_acoustic_parity_test: acoustic model on the GPU against PyTorch")
	gpu.reset_stats()
	m := common.acoustic_parity_model()
	defer acoustic.acoustic_model_free(&m)
	r := common.acoustic_parity_run(&m, true, proc(ps: []^t.Tensor) {gpu.to_device(ps)})
	defer delete(r.durations)
	defer delete(r.grads)
	st := gpu.stats()
	fallbacks := 0
	for op in t.Op {fallbacks += st.forward_fallbacks[op] + st.backward_fallbacks[op]}
	same_dur := len(r.durations) == len(common.REF_ACOUSTIC_DURATIONS)
	for d, i in r.durations {same_dur &&= d == common.REF_ACOUSTIC_DURATIONS[i]}
	dl := 0.0
	for v, i in r.losses {dl = max(dl, abs(v - common.REF_ACOUSTIC_LOSSES[i]) / abs(common.REF_ACOUSTIC_LOSSES[i]))}
	dg := 0.0
	for k := 0; k < len(r.grads); k += 2 {
		ref := common.REF_ACOUSTIC_GRADS[k + 1]
		if ref > 1e-12 {
			dg = max(dg, abs(math.sqrt(r.grads[k + 1]) - math.sqrt(ref)) / math.sqrt(ref))
		}
	}
	dt := 0.0
	for v, i in r.train[:20] {
		dt = max(dt, abs(v - common.REF_ACOUSTIC_TRAIN[i]) / common.REF_ACOUSTIC_TRAIN[i])
	}
	check(same_dur, "durations %v, torch %v", r.durations, common.REF_ACOUSTIC_DURATIONS)
	check(dl <= 1e-5, "losses differ from torch by %.2e (relative)", dl)
	check(dg <= 1e-3, "gradient norms differ from torch by %.2e (relative)", dg)
	check(dt <= 1e-4, "first 20 training losses differ from torch by %.2e (relative)", dt)
	check(fallbacks == 0, "%d ops ran on the CPU fallback", fallbacks)
	fmt.printfln("    durations equal; losses %.1e, gradient norms %.1e, first 20 training losses %.1e (relative to torch); %d launches, %d fallbacks", dl, dg, dt, st.dispatches, fallbacks)
}

// The GPU gives the same numbers on every run: the acoustic and the G2P parity
// runs (each a forward and backward pass, then Adam steps, with embeddings
// whose ids recur with different gradients) twice from the same start, with
// every loss and gradient sum compared bitwise. This is what lets a training
// run resumed from a checkpoint repeat the uninterrupted one on the GPU.
gpu_determinism_test :: proc() {
	fmt.println("gpu_determinism_test: two identical GPU training runs give identical numbers")
	to_gpu :: proc(ps: []^t.Tensor) {gpu.to_device(ps)}
	count :: proc(a, b: []f64) -> int {
		if len(a) != len(b) {return -1}
		n := 0
		for v, i in a {n += v != b[i] ? 1 : 0}
		return n
	}
	ac: [2]common.Acoustic_Parity_Result
	for &r in ac {
		m := common.acoustic_parity_model()
		r = common.acoustic_parity_run(&m, true, to_gpu)
		acoustic.acoustic_model_free(&m)
	}
	defer for &r in ac {
		delete(r.durations)
		delete(r.grads)
	}
	da := count(ac[0].losses[:], ac[1].losses[:]) + count(ac[0].grads[:], ac[1].grads[:]) + count(ac[0].train[:], ac[1].train[:])
	na := len(ac[0].losses) + len(ac[0].grads) + len(ac[0].train)
	g2: [2]common.G2P_Parity_Result
	for &r in g2 {
		m := common.g2p_parity_model()
		r = common.g2p_parity_run(&m, to_gpu)
		text.g2p_model_free(&m)
	}
	defer for &r in g2 {delete(r.grads)}
	dg := (g2[0].loss != g2[1].loss ? 1 : 0) + count(g2[0].grads[:], g2[1].grads[:]) + count(g2[0].losses[:], g2[1].losses[:])
	ng := 1 + len(g2[0].grads) + len(g2[0].losses)
	check(da == 0, "acoustic: %d of %d values differ between two identical runs", da, na)
	check(dg == 0, "G2P: %d of %d values differ between two identical runs", dg, ng)
	fmt.printfln("    acoustic: %d of %d values differ; G2P: %d of %d values differ", da, na, dg, ng)
}

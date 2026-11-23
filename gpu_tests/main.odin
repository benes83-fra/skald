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
import common "../tests/common"
import "core:fmt"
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

package main

import "common"
import "core:fmt"

// A wotan training step works on this platform: three Adam steps of a small
// tanh MLP on the CPU give torch's losses and parameters (float64, 1e-12).
mlp_training_test :: proc() {
	fmt.println("mlp_training_test: three Adam steps of a 3-4-2 tanh MLP on the CPU against torch")
	r := common.train_tiny_mlp()
	defer common.tiny_mlp_result_free(&r)
	dl, dp := common.tiny_mlp_worst_diff(r)
	check(dl <= 1e-12, "losses differ from torch by %.2e", dl)
	check(dp <= 1e-12, "parameters differ from torch by %.2e", dp)
	fmt.printfln("    losses %.6f -> %.6f; max diff to torch: losses %.1e, parameters %.1e", r.losses[0], r.losses[2], dl, dp)
}

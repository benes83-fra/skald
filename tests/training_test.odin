package main

import train "../skald/train"
import "common"
import "core:fmt"
import "core:os"
import "core:path/filepath"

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

// A run log whose columns changed between sessions is rewritten once with the
// new header: old values move to their columns by name, new columns stay
// empty in old rows, and later rows are appended as usual.
run_log_columns_test :: proc() {
	fmt.println("run_log_columns_test: a run log with other columns is rewritten under the new header")
	tmp, terr := os.make_directory_temp("", "skald_log_test_*", context.allocator)
	if terr != nil {
		check(false, "cannot create a temporary folder")
		return
	}
	defer {
		os.remove_all(tmp)
		delete(tmp)
	}
	path := filepath.join({tmp, "log.csv"}, context.temp_allocator) or_else ""
	_ = os.write_entire_file(path, transmute([]u8)string("step,loss,val\n1,0.5,-1\n2,0.25,0.75\n"))
	columns := []string{"step", "loss", "extra", "val"}
	for _ in 0 ..< 2 { 	// the second open finds the new header and leaves the file alone
		log, ok := train.run_log_open(tmp, columns, quiet = true)
		check(ok, "run_log_open failed")
		train.run_log_close(&log)
	}
	log, _ := train.run_log_open(tmp, columns, quiet = true)
	train.run_log_row(&log, 3, 0.125, 9, -1)
	train.run_log_close(&log)
	got, _ := os.read_entire_file(path, context.temp_allocator)
	want := "step,loss,extra,val\n1,0.5,,-1\n2,0.25,,0.75\n3,0.125,9,-1\n"
	check(string(got) == want, "log is %q, expected %q", string(got), want)
	fmt.println("    old rows moved to the new columns; new rows appended")
}

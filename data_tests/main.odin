// Real-data test suite: tests that need downloaded datasets.
//
//     odin run data_tests -debug
//
// Datasets are found under the data root ($SKALD_DATA, or data/ in the
// working directory; see skald/data). A missing dataset or derived file is a
// failed check, never a skip: these tests only make sense on real data. The
// suite still runs to the end. CI builds this program but does not run it,
// since CI has no datasets. Exit code 1 if any check failed.
package main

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

	libritts_audio_test()
	free_all(context.temp_allocator)
	flac_mp3_decode_test()
	free_all(context.temp_allocator)
	dsp_speech_test()
	free_all(context.temp_allocator)
	eval_speech_test()
	free_all(context.temp_allocator)
	cmudict_test()
	free_all(context.temp_allocator)
	ljspeech_prepare_test()
	free_all(context.temp_allocator)
	libritts_prepare_test()
	free_all(context.temp_allocator)
	vctk_prepare_test()
	free_all(context.temp_allocator)
	speaker_cache_data_test()
	free_all(context.temp_allocator)
	speaker_augment_data_test()
	free_all(context.temp_allocator)

	if failures > 0 {
		fmt.printfln("\n%d check(s) FAILED", failures)
		exit_code = 1
	} else {
		fmt.println("\nAll checks passed")
	}
}

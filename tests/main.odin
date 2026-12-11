// CPU test suite: one entry point for every CPU test.
//
//     odin run tests -debug
//
// Each test prints what it checks; a failed check prints FAIL. The debug build
// also reports leaked and wrongly freed memory. Exit code 1 if any check failed.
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

	mlp_training_test()
	free_all(context.temp_allocator)
	audio_buffer_test()
	free_all(context.temp_allocator)
	wav_read_test()
	free_all(context.temp_allocator)
	wav_round_trip_test()
	free_all(context.temp_allocator)
	resample_test()
	free_all(context.temp_allocator)
	loudness_test()
	free_all(context.temp_allocator)
	trim_test()
	free_all(context.temp_allocator)
	take_check_test()
	free_all(context.temp_allocator)
	audio_device_test()
	free_all(context.temp_allocator)
	fft_test()
	free_all(context.temp_allocator)
	stft_test()
	free_all(context.temp_allocator)
	mel_test()
	free_all(context.temp_allocator)
	f0_test()
	free_all(context.temp_allocator)
	griffin_lim_test()
	free_all(context.temp_allocator)
	dtw_mcd_test()
	free_all(context.temp_allocator)
	mel_inverse_test()
	free_all(context.temp_allocator)
	normalize_test()
	free_all(context.temp_allocator)
	phoneme_lexicon_test()
	free_all(context.temp_allocator)
	frontend_test()
	free_all(context.temp_allocator)
	g2p_metrics_test()
	free_all(context.temp_allocator)
	g2p_parity_test()
	free_all(context.temp_allocator)
	g2p_resume_test()
	free_all(context.temp_allocator)
	data_pipeline_test()
	free_all(context.temp_allocator)
	prompts_test()
	free_all(context.temp_allocator)
	data_split_test()
	free_all(context.temp_allocator)
	acoustic_align_test()
	free_all(context.temp_allocator)
	acoustic_parity_test()
	acoustic_speaker_parity_test()
	free_all(context.temp_allocator)
	acoustic_adapt_parity_test()
	free_all(context.temp_allocator)
	acoustic_resume_test()
	acoustic_warm_start_test()
	free_all(context.temp_allocator)
	acoustic_voice_file_test()
	free_all(context.temp_allocator)
	acoustic_adapt_test()
	free_all(context.temp_allocator)
	acoustic_pitch_reset_test()
	acoustic_pitch_fit_test()
	free_all(context.temp_allocator)
	acoustic_encoder_symbols_test()
	free_all(context.temp_allocator)
	run_log_columns_test()
	free_all(context.temp_allocator)
	vocoder_parity_test()
	free_all(context.temp_allocator)
	vocoder_resume_test()
	free_all(context.temp_allocator)
	speaker_parity_test()
	free_all(context.temp_allocator)
	speaker_eer_test()
	free_all(context.temp_allocator)
	speaker_enrolment_test()
	free_all(context.temp_allocator)
	speaker_features_test()
	free_all(context.temp_allocator)
	speaker_windows_test()
	free_all(context.temp_allocator)
	speaker_cache_test()
	free_all(context.temp_allocator)
	speaker_resume_test()
	free_all(context.temp_allocator)
	speaker_augment_test()
	free_all(context.temp_allocator)
	bundle_round_trip_test()
	free_all(context.temp_allocator)
	bundle_errors_test()
	free_all(context.temp_allocator)
	sentence_spans_test()
	free_all(context.temp_allocator)
	speak_test()
	free_all(context.temp_allocator)
	eval_scores_test()
	free_all(context.temp_allocator)
	eval_f0_errors_test()
	free_all(context.temp_allocator)
	eval_benchmark_test()
	free_all(context.temp_allocator)
	eval_trials_test()
	free_all(context.temp_allocator)

	if failures > 0 {
		fmt.printfln("\n%d check(s) FAILED", failures)
		exit_code = 1
	} else {
		fmt.println("\nAll checks passed")
	}
}

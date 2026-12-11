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
import infer "../skald/infer"
import speaker "../skald/speaker"
import common "../tests/common"
import text "../skald/text"
import vocoder "../skald/vocoder"
import "core:fmt"
import "core:math"
import "core:mem"
import "core:os"
import "core:path/filepath"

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
	gpu_acoustic_speaker_parity_test()
	free_all(context.temp_allocator)
	gpu_acoustic_adapt_parity_test()
	free_all(context.temp_allocator)
	gpu_determinism_test()
	free_all(context.temp_allocator)
	gpu_vocoder_parity_test()
	free_all(context.temp_allocator)
	gpu_speaker_parity_test()
	free_all(context.temp_allocator)
	gpu_speak_test()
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
	gpu_acoustic_parity_check(false, common.REF_ACOUSTIC_DURATIONS[:], common.REF_ACOUSTIC_LOSSES[:], common.REF_ACOUSTIC_GRADS[:], common.REF_ACOUSTIC_TRAIN[:])
}

// The same for the multi-speaker model (speaker projection and conditional
// layer norms).
gpu_acoustic_speaker_parity_test :: proc() {
	fmt.println("gpu_acoustic_speaker_parity_test: multi-speaker acoustic model on the GPU against PyTorch")
	gpu_acoustic_parity_check(true, common.REF_ACOUSTIC_SPK_DURATIONS[:], common.REF_ACOUSTIC_SPK_LOSSES[:], common.REF_ACOUSTIC_SPK_GRADS[:], common.REF_ACOUSTIC_SPK_TRAIN[:])
}

// Adaptation (tests/acoustic_test.odin) on the GPU in each mode: gradient
// norms of the trained parameters and the first 20 training losses to f32
// precision, frozen parameters unchanged, no op on the CPU fallback.
gpu_acoustic_adapt_parity_test :: proc() {
	fmt.println("gpu_acoustic_adapt_parity_test: adaptation (embedding, cln, decoder) on the GPU against PyTorch")
	Ref :: struct {
		mode:         acoustic.Adapt_Mode,
		grads, train: []f64,
	}
	refs := [3]Ref {
		{.Embedding, common.REF_ADAPT_EMBEDDING_GRADS[:], common.REF_ADAPT_EMBEDDING_TRAIN[:]},
		{.Cond_Norm, common.REF_ADAPT_CLN_GRADS[:], common.REF_ADAPT_CLN_TRAIN[:]},
		{.Decoder, common.REF_ADAPT_DECODER_GRADS[:], common.REF_ADAPT_DECODER_TRAIN[:]},
	}
	for ref in refs {
		gpu.reset_stats()
		r := common.acoustic_parity_adapt_run(ref.mode, true, proc(ps: []^t.Tensor) {gpu.to_device(ps)})
		defer delete(r.grads)
		st := gpu.stats()
		fallbacks := 0
		for op in t.Op {fallbacks += st.forward_fallbacks[op] + st.backward_fallbacks[op]}
		name := acoustic.ADAPT_MODE_NAMES[ref.mode]
		dg := 0.0
		for k := 0; k + 1 < min(len(r.grads), len(ref.grads)); k += 2 {
			g := ref.grads[k + 1]
			if g > 1e-12 {
				dg = max(dg, abs(math.sqrt(r.grads[k + 1]) - math.sqrt(g)) / math.sqrt(g))
			}
		}
		dt := 0.0
		for v, i in r.train[:20] {dt = max(dt, abs(v - ref.train[i]) / ref.train[i])}
		check(len(r.grads) == len(ref.grads), "%s: %d gradient values, torch %d", name, len(r.grads), len(ref.grads))
		check(dg <= 1e-3, "%s: gradient norms differ from torch by %.2e (relative)", name, dg)
		check(dt <= 1e-4, "%s: first 20 training losses differ from torch by %.2e (relative)", name, dt)
		check(r.frozen_changed == 0, "%s: %d frozen parameters changed", name, r.frozen_changed)
		check(fallbacks == 0, "%s: %d ops ran on the CPU fallback", name, fallbacks)
		fmt.printfln("    %s: gradient norms %.1e, first 20 training losses %.1e (relative to torch); frozen unchanged; %d fallbacks", name, dg, dt, fallbacks)
	}
}

@(private = "file")
gpu_acoustic_parity_check :: proc(speakers: bool, ref_dur: []int, ref_losses, ref_grads, ref_train: []f64) {
	gpu.reset_stats()
	m := common.acoustic_parity_model(speakers)
	defer acoustic.acoustic_model_free(&m)
	r := common.acoustic_parity_run(&m, true, proc(ps: []^t.Tensor) {gpu.to_device(ps)})
	defer delete(r.durations)
	defer delete(r.grads)
	st := gpu.stats()
	fallbacks := 0
	for op in t.Op {fallbacks += st.forward_fallbacks[op] + st.backward_fallbacks[op]}
	same_dur := len(r.durations) == len(ref_dur)
	for d, i in r.durations {same_dur &&= d == ref_dur[i]}
	dl := 0.0
	for v, i in r.losses {dl = max(dl, abs(v - ref_losses[i]) / abs(ref_losses[i]))}
	dg := 0.0
	for k := 0; k < len(r.grads); k += 2 {
		ref := ref_grads[k + 1]
		if ref > 1e-12 {
			dg = max(dg, abs(math.sqrt(r.grads[k + 1]) - math.sqrt(ref)) / math.sqrt(ref))
		}
	}
	dt := 0.0
	for v, i in r.train[:20] {
		dt = max(dt, abs(v - ref_train[i]) / ref_train[i])
	}
	check(same_dur, "durations %v, torch %v", r.durations, ref_dur)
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

// The vocoder's parity run (tests/vocoder_test.odin) on the GPU: the
// generated audio, the loss terms and gradient norms of the first step and
// the losses of 10 GAN steps to f32 precision, and no op on the CPU fallback.
gpu_vocoder_parity_test :: proc() {
	fmt.println("gpu_vocoder_parity_test: vocoder GAN step on the GPU against PyTorch")
	gpu.reset_stats()
	v := common.vocoder_parity_model()
	defer vocoder.vocoder_free(&v)
	vocoder.vocoder_to_device(&v)
	r := common.vocoder_parity_run(&v)
	defer delete(r.grads.disc)
	defer delete(r.grads.gen)
	st := gpu.stats()
	fallbacks := 0
	for op in t.Op {fallbacks += st.forward_fallbacks[op] + st.backward_fallbacks[op]}
	rel :: proc(a, b: f64) -> f64 {return abs(a - b) / max(abs(b), 1e-300)}
	da := 0.0
	for x, i in r.audio[:2] {da = max(da, rel(x, common.REF_VOCODER_AUDIO[i]))}
	s := r.first
	got := [9]f64{s.disc, s.disc_mpd, s.disc_mrd, s.gen, s.mel, s.gen_mpd, s.gen_mrd, s.fm_mpd, s.fm_mrd}
	ref := [9]f64{common.REF_VOCODER_DISC[0], common.REF_VOCODER_DISC[1], common.REF_VOCODER_DISC[2], common.REF_VOCODER_GEN[0], common.REF_VOCODER_GEN[1], common.REF_VOCODER_GEN[2], common.REF_VOCODER_GEN[3], common.REF_VOCODER_GEN[4], common.REF_VOCODER_GEN[5]}
	dl := 0.0
	for x, i in got {dl = max(dl, rel(x, ref[i]))}
	dg := 0.0
	norms :: proc(got, ref: []f64, dg: ^f64) {
		for k := 0; k + 1 < min(len(got), len(ref)); k += 2 {
			if ref[k + 1] > 1e-12 {dg^ = max(dg^, abs(math.sqrt(got[k + 1]) - math.sqrt(ref[k + 1])) / math.sqrt(ref[k + 1]))}
		}
	}
	norms(r.grads.disc[:], common.REF_VOCODER_DISC_GRADS[:], &dg)
	norms(r.grads.gen[:], common.REF_VOCODER_GEN_GRADS[:], &dg)
	dt := 0.0
	for x, i in r.train {dt = max(dt, rel(x, common.REF_VOCODER_TRAIN[i]))}
	check(da <= 1e-4, "generated audio differs from torch by %.2e (relative)", da)
	check(dl <= 1e-5, "losses differ from torch by %.2e (relative)", dl)
	check(dg <= 1e-3, "gradient norms differ from torch by %.2e (relative)", dg)
	check(dt <= 1e-4, "training losses differ from torch by %.2e (relative)", dt)
	check(fallbacks == 0, "%d ops ran on the CPU fallback", fallbacks)
	fmt.printfln("    audio %.1e, losses %.1e, gradient norms %.1e, 10 training losses %.1e (relative to torch); %d launches, %d fallbacks", da, dl, dg, dt, st.dispatches, fallbacks)
	if fallbacks > 0 {
		for op in t.Op {
			if n := st.forward_fallbacks[op] + st.backward_fallbacks[op]; n > 0 {fmt.printfln("    fallback %v: %d", op, n)}
		}
	}
	// a second identical run gives bitwise the same numbers (resuming on the GPU)
	v2 := common.vocoder_parity_model()
	defer vocoder.vocoder_free(&v2)
	vocoder.vocoder_to_device(&v2)
	r2 := common.vocoder_parity_run(&v2)
	defer delete(r2.grads.disc)
	defer delete(r2.grads.gen)
	differ := 0
	for x, i in r.train {differ += x != r2.train[i] ? 1 : 0}
	for x, i in r.grads.disc {differ += x != r2.grads.disc[i] ? 1 : 0}
	for x, i in r.grads.gen {differ += x != r2.grads.gen[i] ? 1 : 0}
	check(differ == 0, "a second GPU run differs in %d values", differ)
	fmt.printfln("    second run: %d of %d values differ", differ, len(r.train) + len(r.grads.disc) + len(r.grads.gen))
}

// The speaker encoder's parity run (tests/speaker_test.odin) on the GPU: the
// embeddings, the first loss, the gradient norms and 5 training steps to f32
// precision, no op on the CPU fallback, and a second run bitwise identical.
gpu_speaker_parity_test :: proc() {
	fmt.println("gpu_speaker_parity_test: speaker encoder and GE2E step on the GPU against PyTorch")
	gpu.reset_stats()
	e := common.speaker_parity_model()
	defer speaker.encoder_free(&e)
	speaker.encoder_to_device(&e)
	r := common.speaker_parity_run(&e)
	defer delete(r.grads)
	st := gpu.stats()
	fallbacks := 0
	for op in t.Op {fallbacks += st.forward_fallbacks[op] + st.backward_fallbacks[op]}
	rel :: proc(a, b: f64) -> f64 {return abs(a - b) / max(abs(b), 1e-300)}
	de := 0.0
	for x, i in r.embed[:2] {de = max(de, rel(x, common.REF_SPEAKER_EMBED[i]))}
	dl := rel(r.loss, common.REF_SPEAKER_LOSS[0])
	dg := 0.0
	for k := 0; k + 1 < min(len(r.grads), len(common.REF_SPEAKER_GRADS)); k += 2 {
		ref := common.REF_SPEAKER_GRADS[k + 1]
		if ref > 1e-12 {dg = max(dg, abs(math.sqrt(r.grads[k + 1]) - math.sqrt(ref)) / math.sqrt(ref))}
	}
	dt := 0.0
	for x, i in r.train {dt = max(dt, rel(x, common.REF_SPEAKER_TRAIN[i]))}
	check(de <= 1e-5, "embeddings differ from torch by %.2e (relative)", de)
	check(dl <= 1e-5, "loss differs from torch by %.2e (relative)", dl)
	check(dg <= 1e-3, "gradient norms differ from torch by %.2e (relative)", dg)
	check(dt <= 1e-4, "training losses and gradient norms differ from torch by %.2e (relative)", dt)
	check(fallbacks == 0, "%d ops ran on the CPU fallback", fallbacks)
	fmt.printfln("    embeddings %.1e, loss %.1e, gradient norms %.1e, 5 steps %.1e (relative to torch); %d launches, %d fallbacks", de, dl, dg, dt, st.dispatches, fallbacks)
	if fallbacks > 0 {
		for op in t.Op {
			if n := st.forward_fallbacks[op] + st.backward_fallbacks[op]; n > 0 {fmt.printfln("    fallback %v: %d", op, n)}
		}
	}
	e2 := common.speaker_parity_model()
	defer speaker.encoder_free(&e2)
	speaker.encoder_to_device(&e2)
	r2 := common.speaker_parity_run(&e2)
	defer delete(r2.grads)
	differ := 0
	for x, i in r.train {differ += x != r2.train[i] ? 1 : 0}
	for x, i in r.grads {differ += x != r2.grads[i] ? 1 : 0}
	check(differ == 0, "a second GPU run differs in %d values", differ)
	fmt.printfln("    second run: %d of %d values differ", differ, len(r.train) + len(r.grads))
}

// A tiny voice bundle speaks a text on the GPU as on the CPU: the same
// sentences and length, the samples to f32 precision, no op on the CPU
// fallback.
gpu_speak_test :: proc() {
	fmt.println("gpu_speak_test: a voice bundle speaks on the GPU as on the CPU")
	tmp, terr := os.make_directory_temp("", "skald_gpu_speak_*", context.allocator)
	if terr != nil {
		check(false, "cannot create a temporary folder")
		return
	}
	defer {
		os.remove_all(tmp)
		delete(tmp)
	}
	files, fok := common.tiny_voice_files(tmp)
	path := filepath.join({tmp, "v.skald"}, context.temp_allocator) or_else ""
	v, err := infer.voice_assemble({files.acoustic, files.vocoder, files.g2p, files.lexicon, common.TINY_SPEAKER, nil, .F32})
	check(fok && err == .None && infer.voice_save(&v, path) == .None, "cannot make the bundle: %v", err)
	if err == .None {infer.voice_free(&v)}
	speak :: proc(path: string, on_gpu: bool) -> (s: infer.Speech, ok: bool) {
		w, lerr := infer.voice_load(path)
		if lerr != .None {return {}, false}
		defer infer.voice_free(&w)
		if on_gpu {infer.voice_to_device(&w)}
		return infer.speak(&w, "Hello world. This is a test, again!", 40)
	}
	cpu, cok := speak(path, false)
	defer infer.speech_destroy(&cpu)
	gpu.reset_stats()
	dev, gok := speak(path, true)
	defer infer.speech_destroy(&dev)
	st := gpu.stats()
	fallbacks := 0
	for op in t.Op {fallbacks += st.forward_fallbacks[op] + st.backward_fallbacks[op]}
	check(cok && gok, "speak failed: CPU %v, GPU %v", cok, gok)
	if !cok || !gok {return}
	same_len := len(cpu.samples) == len(dev.samples) && cpu.sentences == dev.sentences
	check(same_len, "the GPU speech has %d samples in %d parts, the CPU's %d in %d", len(dev.samples), dev.sentences, len(cpu.samples), cpu.sentences)
	worst, peak := 0.0, 0.0
	if same_len {
		for x, i in cpu.samples {
			worst = max(worst, abs(x - dev.samples[i]))
			peak = max(peak, abs(x))
		}
	}
	check(worst <= 1e-4 * max(peak, 1e-12), "the GPU samples differ by %.2e (peak %.2e)", worst, peak)
	check(fallbacks == 0, "%d ops ran on the CPU fallback", fallbacks)
	fmt.printfln("    %d samples in %d parts; largest difference %.1e of a peak of %.1e; %d fallbacks", len(dev.samples), dev.sentences, worst, peak, fallbacks)
}

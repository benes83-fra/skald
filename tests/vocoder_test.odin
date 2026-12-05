package main

import data "../skald/data"
import train "../skald/train"
import vocoder "../skald/vocoder"
import common "common"
import "core:fmt"
import "core:math/rand"
import "core:os"
import "core:path/filepath"

// Reference values: tests/common/vocoder_parity.odin.

// The vocoder (generator, both discriminators, all losses, the training step
// with two AdamW optimizers) against a PyTorch copy with the same weights:
// the generated audio, every loss term and gradient of the first step, and
// the losses of 10 steps.
vocoder_parity_test :: proc() {
	fmt.println("vocoder_parity_test: vocoder GAN step against PyTorch (audio, losses, gradients, 10 steps)")
	v := common.vocoder_parity_model()
	defer vocoder.vocoder_free(&v)
	r := common.vocoder_parity_run(&v)
	defer delete(r.grads.disc)
	defer delete(r.grads.gen)
	d := common.vocoder_parity_compare(&r)
	check(d.counts_ok, "%d / %d gradient values, reference %d / %d", len(r.grads.disc), len(r.grads.gen), len(common.REF_VOCODER_DISC_GRADS), len(common.REF_VOCODER_GEN_GRADS))
	check(d.audio < 1e-12, "generated audio differs by %.2e", d.audio)
	check(d.losses < 1e-12, "loss terms differ by %.2e", d.losses)
	check(d.grads < 1e-9, "gradients differ by %.2e (value %d)", d.grads, d.worst_grad)
	check(d.train < 1e-9, "training losses differ by %.2e", d.train)
	fmt.printfln("    audio within %.1e, losses within %.1e, gradients within %.1e, 10 steps within %.1e (relative)", d.audio, d.losses, d.grads, d.train)
}

// Training resumed from a checkpoint repeats the uninterrupted run: the tiny
// vocoder trained 6 steps on the generated recordings of data_test.odin (of
// several rates and channel counts), against 3 steps, a checkpoint of both
// networks and optimizers, and 3 more after loading it. Every generator and
// discriminator value must be identical.
vocoder_resume_test :: proc() {
	fmt.println("vocoder_resume_test: vocoder training resumed from a checkpoint repeats the uninterrupted run")
	tmp, terr := os.make_directory_temp("", "skald_vocoder_test_*", context.allocator)
	if terr != nil {
		check(false, "cannot create a temporary folder")
		return
	}
	defer {
		os.remove_all(tmp)
		delete(tmp)
	}
	src := filepath.join({tmp, "src"}, context.temp_allocator) or_else ""
	os.make_directory(src)
	if !write_recordings(src) {
		check(false, "cannot write the generated recordings")
		return
	}
	files, fok := data.audio_files(src)
	check(fok, "no audio files found in %s", src)
	if !fok {return}
	defer data.audio_files_destroy(&files)

	tcfg := vocoder.VOCODER_TRAIN_DEFAULT
	tcfg.steps = 6
	tcfg.batch = 2
	tcfg.segment = 96
	tcfg.checkpoint_every = 3
	tcfg.eval_every = 1000
	tcfg.eval_utterances = 2
	tcfg.eval_samples = 1
	tcfg.log_every = 1000
	tcfg.learning_rate = 1e-3

	run :: proc(tcfg: vocoder.Train_Config, files: []string, dir: string, resume: bool) -> [dynamic]f64 {
		v: vocoder.Vocoder
		start := 0
		if resume {
			ok: bool
			g := filepath.join({dir, "checkpoint_gen.bin"}, context.temp_allocator) or_else ""
			d := filepath.join({dir, "checkpoint_disc.bin"}, context.temp_allocator) or_else ""
			v, start, ok = vocoder.vocoder_checkpoint_load(g, d, common.DISC_TINY, tcfg.learning_rate)
			check(ok && start == 3, "loading the checkpoint: ok %v, step %d", ok, start)
			if !ok {return {}}
		} else {
			rand.reset(tcfg.seed)
			v = vocoder.vocoder_new(common.VOCODER_TINY, common.DISC_TINY, tcfg.learning_rate)
		}
		defer vocoder.vocoder_free(&v)
		log, _ := train.run_log_open(dir, vocoder.VOCODER_LOG_COLUMNS, quiet = true)
		defer train.run_log_close(&log)
		_, ok := vocoder.vocoder_train(&v, files, files, tcfg, &log, dir, start)
		check(ok, "vocoder_train failed in %s", dir)
		out := make([dynamic]f64)
		gp := vocoder.generator_parameters(&v.gen, context.temp_allocator)
		dp := vocoder.discriminator_parameters(&v.disc, context.temp_allocator)
		for p in gp {append(&out, ..p.data.data)}
		for p in dp {append(&out, ..p.data.data)}
		return out
	}
	full_dir := filepath.join({tmp, "full"}, context.temp_allocator) or_else ""
	half_dir := filepath.join({tmp, "half"}, context.temp_allocator) or_else ""
	full := run(tcfg, files.paths, full_dir, false)
	defer delete(full)
	half_cfg := tcfg
	half_cfg.stop_step = 3
	first := run(half_cfg, files.paths, half_dir, false)
	delete(first)
	resumed := run(tcfg, files.paths, half_dir, true)
	defer delete(resumed)
	differ := len(full) != len(resumed) || len(full) == 0 ? -1 : 0
	if differ == 0 {
		for v, i in full {differ += v != resumed[i] ? 1 : 0}
	}
	check(differ == 0, "%d of %d parameter values differ between the uninterrupted and the resumed run", differ, len(full))
	_, serr := os.stat(filepath.join({full_dir, "vocoder.bin"}, context.temp_allocator) or_else "", context.temp_allocator)
	check(serr == nil, "no vocoder.bin after the last step")
	fmt.printfln("    %d files, 6 steps with a checkpoint at step 3: resumed run identical (%d of %d values differ)", len(files.paths), differ, len(full))
}

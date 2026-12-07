package main

import nn "../wotan/wotan/nn"
import data "../skald/data"
import audio "../skald/audio"
import speaker "../skald/speaker"
import train "../skald/train"
import common "common"
import "core:fmt"
import "core:math"
import "core:math/rand"
import "core:os"
import "core:path/filepath"
import "core:slice"

// Reference values: tests/common/speaker_parity.odin.

// The speaker encoder (3 LSTM layers, linear, ReLU, normalisation; the GE2E
// loss; the training step with the 0.01 gradient scaling, clipping and Adam)
// against a PyTorch copy with the same weights: the embeddings, the loss and
// every gradient of the first step, and the losses and gradient norms of 5
// steps.
speaker_parity_test :: proc() {
	fmt.println("speaker_parity_test: speaker encoder and GE2E step against PyTorch (embeddings, loss, gradients, 5 steps)")
	e := common.speaker_parity_model()
	defer speaker.encoder_free(&e)
	r := common.speaker_parity_run(&e)
	defer delete(r.grads)
	d := common.speaker_parity_compare(&r)
	check(d.counts_ok, "%d gradient values, reference %d", len(r.grads), len(common.REF_SPEAKER_GRADS))
	check(d.embed < 1e-12, "embeddings differ by %.2e", d.embed)
	check(d.loss < 1e-12, "loss differs by %.2e", d.loss)
	check(d.grads < 1e-9, "gradients differ by %.2e (value %d)", d.grads, d.worst_grad)
	check(d.train < 1e-9, "training losses and gradient norms differ by %.2e", d.train)
	fmt.printfln("    embeddings within %.1e, loss within %.1e, gradients within %.1e, 5 steps within %.1e (relative)", d.embed, d.loss, d.grads, d.train)
}

// The equal error rate against sklearn's ROC (with a tie between a target
// and a non-target score), and its limits: separated scores give 0,
// identical ones 0.5.
speaker_eer_test :: proc() {
	fmt.println("speaker_eer_test: equal error rate against sklearn.metrics.roc_curve")
	same, other := common.speaker_eer_scores()
	rate, thr := speaker.eer(same, other)
	check(abs(rate - common.REF_SPEAKER_EER[0]) < 1e-12, "EER %.15f, reference %.15f", rate, common.REF_SPEAKER_EER[0])
	check(abs(thr - common.REF_SPEAKER_EER[1]) < 1e-12, "threshold %.15f, reference %.15f", thr, common.REF_SPEAKER_EER[1])
	sep, _ := speaker.eer([]f64{0.9, 0.8}, []f64{0.1, 0.2, 0.3})
	check(sep == 0, "separated scores: EER %v", sep)
	tie, _ := speaker.eer([]f64{0.5, 0.5}, []f64{0.5, 0.5})
	check(abs(tie - 0.5) < 1e-15, "identical scores: EER %v", tie)
	fmt.printfln("    EER %.6f at %.6f (reference %.6f at %.6f); separated %v, identical %v", rate, thr, common.REF_SPEAKER_EER[0], common.REF_SPEAKER_EER[1], sep, tie)
}

// The encoder's features (silence trimmed, RMS scaled to -30 dBFS, 40-band
// log-mel) against librosa.
speaker_features_test :: proc() {
	fmt.println("speaker_features_test: encoder features against librosa (trim, level, log-mel)")
	x := common.speaker_feature_signal()
	m, ok := speaker.utterance_mel(x, speaker.ENCODER_BASE, context.temp_allocator)
	check(ok, "utterance_mel failed")
	if !ok {return}
	ref := common.REF_SPEAKER_MEL_STATS
	check(m.frames == int(ref[0]), "%d frames, reference %d", m.frames, int(ref[0]))
	if m.frames != int(ref[0]) {return}
	s, s2 := 0.0, 0.0
	for v in m.data {
		s += v
		s2 += v * v
	}
	M := m.n_mels
	got := [5]f64{s, s2, m.data[0], m.data[len(m.data) - 1], m.data[10 * M + 7]}
	worst := 0.0
	for g, i in got {worst = max(worst, abs(g - ref[i + 1]) / max(abs(ref[i + 1]), 1))}
	check(worst < 1e-9, "log-mel differs by %.2e", worst)
	fmt.printfln("    %d frames, log-mel within %.1e of librosa", m.frames, worst)
}

// Where an utterance's windows start: half-window steps, the last window
// ending at the last frame, one window for short utterances.
speaker_windows_test :: proc() {
	fmt.println("speaker_windows_test: window positions over utterances")
	Case :: struct {
		frames: int,
		want:   []int,
	}
	cases := []Case{{100, {0}}, {160, {0}}, {200, {0, 40}}, {240, {0, 80}}, {300, {0, 80, 140}}, {400, {0, 80, 160, 240}}}
	for c in cases {
		got := speaker.window_starts(c.frames, 160, context.temp_allocator)
		check(slice.equal(got, c.want), "%d frames: %v, want %v", c.frames, got, c.want)
	}
	fmt.printfln("    %d cases", len(cases))
}

// Recordings of 3 speakers × 2 chapters × 2 utterances (tones of different
// pitch per speaker, 16 or 24 kHz) in <dir>/<speaker>/<chapter>/, plus one
// silent file that the cache must skip.
@(private = "file")
write_speaker_corpus :: proc(dir: string) -> bool {
	for s in 0 ..< 3 {
		for ch in 0 ..< 2 {
			folder := filepath.join({dir, fmt.tprintf("spk%d", s), fmt.tprintf("ch%d", ch)}, context.temp_allocator) or_else ""
			if os.make_directory_all(folder) != nil {return false}
			for u in 0 ..< 2 {
				rate := (s + u) % 2 == 0 ? 16000 : 24000
				n := rate * (6 + 2 * u) / 10
				a := audio.audio_make(n, 1, rate, context.temp_allocator)
				f0 := 120.0 + 60 * f64(s)
				for i in 0 ..< n {
					tt := f64(i) / f64(rate)
					a.samples[i] = 0.2 * math.sin(2 * math.PI * f0 * tt) + 0.1 * math.sin(2 * math.PI * f0 * (2.5 + 0.3 * f64(ch)) * tt + f64(u))
				}
				name := fmt.tprintf("spk%d_ch%d_%d.wav", s, ch, u)
				if audio.wav_write(filepath.join({folder, name}, context.temp_allocator) or_else "", a, .PCM16) != nil {return false}
			}
		}
	}
	silent := audio.audio_make(8000, 1, 16000, context.temp_allocator)
	return audio.wav_write(filepath.join({dir, "spk0", "ch0", "silent.wav"}, context.temp_allocator) or_else "", silent, .PCM16) == nil
}

// The feature cache of a generated corpus: every utterance found with its
// speaker and chapter, the silent file skipped, the stored log-mels equal to
// utterance_mel_file's (as float32), a second build reused.
speaker_cache_test :: proc() {
	fmt.println("speaker_cache_test: feature cache of a generated corpus")
	tmp, terr := os.make_directory_temp("", "skald_speaker_test_*", context.allocator)
	if terr != nil {
		check(false, "cannot create a temporary folder")
		return
	}
	defer {
		os.remove_all(tmp)
		delete(tmp)
	}
	src := filepath.join({tmp, "src"}, context.temp_allocator) or_else ""
	out := filepath.join({tmp, "cache"}, context.temp_allocator) or_else ""
	if !write_speaker_corpus(src) {
		check(false, "cannot write the generated corpus")
		return
	}
	cfg := common.SPEAKER_TINY
	rep, ok := speaker.cache_build(src, out, cfg, threads = 3)
	check(ok, "cache_build failed")
	if !ok {return}
	check(rep.files == 13 && rep.utterances == 12 && rep.skipped == 1 && rep.speakers == 3 && !rep.reused, "report %v", rep)
	c, cok := speaker.cache_open(out)
	check(cok, "cache_open failed")
	if !cok {return}
	defer speaker.cache_close(&c)
	worst := 0.0
	for u, i in c.utterances {
		path := filepath.join({src, c.speakers[u.speaker], u.chapter, fmt.tprintf("%s.wav", u.id)}, context.temp_allocator) or_else ""
		want, wok := speaker.utterance_mel_file(path, cfg, context.temp_allocator)
		got, gok := speaker.cache_mel(&c, i, context.temp_allocator)
		check(wok && gok && want.frames == got.frames, "utterance %s: %v %v, %d / %d frames", u.id, wok, gok, want.frames, got.frames)
		if !wok || !gok || want.frames != got.frames {continue}
		for v, j in want.data {worst = max(worst, abs(f64(f32(v)) - got.data[j]))}
	}
	check(worst == 0, "stored log-mels differ by %.2e", worst)
	check(len(c.by_speaker) == 3 && len(c.by_speaker[1]) == 4, "utterances by speaker %v", c.by_speaker)
	again, aok := speaker.cache_build(src, out, cfg)
	check(aok && again.reused && again.utterances == 12, "second build: ok %v, %v", aok, again)
	fmt.printfln("    %d files: %d utterances of %d speakers, %d skipped; stored log-mels exact; second build reused", rep.files, rep.utterances, rep.speakers, rep.skipped)
}

// Training resumed from a checkpoint repeats the uninterrupted run: the tiny
// encoder trained 6 steps (2 speakers × 2 utterances) on the generated
// corpus, against 3 steps, a checkpoint and 3 more. Every parameter value
// must be identical.
speaker_resume_test :: proc() {
	fmt.println("speaker_resume_test: speaker encoder training resumed from a checkpoint repeats the uninterrupted run")
	tmp, terr := os.make_directory_temp("", "skald_speaker_test_*", context.allocator)
	if terr != nil {
		check(false, "cannot create a temporary folder")
		return
	}
	defer {
		os.remove_all(tmp)
		delete(tmp)
	}
	src := filepath.join({tmp, "src"}, context.temp_allocator) or_else ""
	cache_dir := filepath.join({tmp, "cache"}, context.temp_allocator) or_else ""
	if !write_speaker_corpus(src) {
		check(false, "cannot write the generated corpus")
		return
	}
	cfg := common.SPEAKER_TINY
	if _, ok := speaker.cache_build(src, cache_dir, cfg, threads = 2); !ok {
		check(false, "cache_build failed")
		return
	}
	c, cok := speaker.cache_open(cache_dir)
	if !cok {
		check(false, "cache_open failed")
		return
	}
	defer speaker.cache_close(&c)
	caches := []^speaker.Cache{&c}
	pool := speaker.speaker_pool_make(caches, cfg.frames, 2)
	defer speaker.speaker_pool_destroy(&pool)
	val, vok := speaker.validation_set_make(&c, 2)
	check(vok, "validation_set_make failed")
	defer speaker.validation_set_free(&val)

	tcfg := speaker.SPEAKER_TRAIN_DEFAULT
	tcfg.steps = 6
	tcfg.speakers = 2
	tcfg.utterances = 2
	tcfg.learning_rate = 1e-3
	tcfg.checkpoint_every = 3
	tcfg.eval_every = 2
	tcfg.log_every = 1000

	run :: proc(cfg: speaker.Encoder_Config, tcfg: speaker.Train_Config, pool: ^speaker.Speaker_Pool, val: ^speaker.Validation_Set, dir: string, resume: bool) -> [dynamic]f64 {
		e: speaker.Encoder
		opt: nn.Adam
		start := 0
		if resume {
			ok: bool
			e, opt, start, ok = speaker.speaker_checkpoint_load(filepath.join({dir, "checkpoint.bin"}, context.temp_allocator) or_else "", tcfg.learning_rate)
			check(ok && start == 3, "loading the checkpoint: ok %v, step %d", ok, start)
			if !ok {return {}}
		} else {
			rand.reset(tcfg.seed)
			e = speaker.encoder_new(cfg)
			opt = speaker.encoder_optimizer(&e, tcfg.learning_rate)
		}
		defer speaker.encoder_free(&e)
		defer nn.adam_free(&opt)
		log, _ := train.run_log_open(dir, speaker.SPEAKER_LOG_COLUMNS, quiet = true)
		defer train.run_log_close(&log)
		_, ok := speaker.speaker_train(&e, &opt, pool, val, tcfg, &log, dir, start)
		check(ok, "speaker_train failed in %s", dir)
		out := make([dynamic]f64)
		for p in speaker.encoder_parameters(&e, context.temp_allocator) {append(&out, ..p.data.data)}
		return out
	}
	full_dir := filepath.join({tmp, "full"}, context.temp_allocator) or_else ""
	half_dir := filepath.join({tmp, "half"}, context.temp_allocator) or_else ""
	full := run(cfg, tcfg, &pool, &val, full_dir, false)
	defer delete(full)
	half_cfg := tcfg
	half_cfg.stop_step = 3
	first := run(cfg, half_cfg, &pool, &val, half_dir, false)
	delete(first)
	resumed := run(cfg, tcfg, &pool, &val, half_dir, true)
	defer delete(resumed)
	differ := len(full) != len(resumed) || len(full) == 0 ? -1 : 0
	if differ == 0 {
		for v, i in full {differ += v != resumed[i] ? 1 : 0}
	}
	check(differ == 0, "%d of %d parameter values differ between the uninterrupted and the resumed run", differ, len(full))
	last, lok := speaker.encoder_file_info(filepath.join({full_dir, "encoder.bin"}, context.temp_allocator) or_else "")
	check(lok && last.step == 6 && last.val_eer >= 0, "encoder.bin after the last step: ok %v, step %d, val_eer %v", lok, last.step, last.val_eer)
	best, bok := speaker.encoder_file_info(filepath.join({full_dir, "encoder_best.bin"}, context.temp_allocator) or_else "")
	check(bok && best.val_eer >= 0 && best.val_eer <= last.val_eer && best.step % 2 == 0, "encoder_best.bin: ok %v, step %d, val_eer %v (last %v)", bok, best.step, best.val_eer, last.val_eer)
	best_resumed, rok := speaker.encoder_file_info(filepath.join({half_dir, "encoder_best.bin"}, context.temp_allocator) or_else "")
	check(rok && best_resumed.step == best.step && best_resumed.val_eer == best.val_eer, "encoder_best.bin of the resumed run: step %d, val_eer %v (uninterrupted: step %d, %v)", best_resumed.step, best_resumed.val_eer, best.step, best.val_eer)
	fmt.printfln("    %d speakers in the pool, 6 steps with a checkpoint at step 3: resumed run identical (%d of %d values differ), encoder_best.bin step %d (EER %.3f) in both", len(pool.speakers), differ, len(full), best.step, best.val_eer)
}

// Batches with a mix group: the generated corpus's cache opened twice, the
// second as the mix group (3 + 3 speakers). Every batch of 4 speakers with 2
// from the mix group has 2 distinct speakers of each group, both groups'
// speakers all occur over 200 batches, and too small a group is refused,
// also by speaker_train, which trains 2 steps with the mix.
speaker_mix_test :: proc() {
	fmt.println("speaker_mix_test: training batches draw a fixed number of speakers from the mix caches")
	tmp, terr := os.make_directory_temp("", "skald_speaker_test_*", context.allocator)
	if terr != nil {
		check(false, "cannot create a temporary folder")
		return
	}
	defer {
		os.remove_all(tmp)
		delete(tmp)
	}
	src := filepath.join({tmp, "src"}, context.temp_allocator) or_else ""
	cache_dir := filepath.join({tmp, "cache"}, context.temp_allocator) or_else ""
	if !write_speaker_corpus(src) {
		check(false, "cannot write the generated corpus")
		return
	}
	cfg := common.SPEAKER_TINY
	if _, ok := speaker.cache_build(src, cache_dir, cfg, threads = 2); !ok {
		check(false, "cache_build failed")
		return
	}
	c, cok := speaker.cache_open(cache_dir)
	if !cok {
		check(false, "cache_open failed")
		return
	}
	defer speaker.cache_close(&c)
	caches := []^speaker.Cache{&c, &c}
	pool := speaker.speaker_pool_make(caches, cfg.frames, 2, mix_from = 1)
	defer speaker.speaker_pool_destroy(&pool)
	check(len(pool.speakers) == 6 && pool.mix_start == 3, "pool: %d speakers, mix group from %d", len(pool.speakers), pool.mix_start)
	if len(pool.speakers) != 6 || pool.mix_start != 3 {return}

	seen: [6]int
	bad := 0
	for seed in 0 ..< 200 {
		r := data.Split_Mix{u64(seed)}
		picks, ok := speaker.batch_speakers(&pool, 4, 2, &r)
		if !ok || len(picks) != 4 {
			bad += 1
			continue
		}
		good := picks[0] < 3 && picks[1] < 3 && picks[0] != picks[1] && picks[2] >= 3 && picks[3] >= 3 && picks[2] != picks[3]
		if !good {bad += 1}
		for p in picks {seen[p] += 1}
	}
	check(bad == 0, "%d of 200 batches without 2 distinct speakers of each group", bad)
	check(slice.all_of_proc(seen[:], proc(n: int) -> bool {return n > 0}), "speakers drawn over 200 batches: %v", seen)
	r := data.Split_Mix{}
	_, ok_big_mix := speaker.batch_speakers(&pool, 4, 4, &r)
	_, ok_big_rest := speaker.batch_speakers(&pool, 5, 1, &r)
	_, ok_uniform := speaker.batch_speakers(&pool, 6, 0, &r)
	check(!ok_big_mix && !ok_big_rest && ok_uniform, "4 of 3 mix speakers accepted %v, 4 of 3 other speakers accepted %v, 6 of 6 uniform accepted %v", ok_big_mix, ok_big_rest, ok_uniform)

	val, vok := speaker.validation_set_make(&c, 2)
	check(vok, "validation_set_make failed")
	defer speaker.validation_set_free(&val)
	tcfg := speaker.SPEAKER_TRAIN_DEFAULT
	tcfg.steps = 2
	tcfg.speakers = 4
	tcfg.mix_speakers = 2
	tcfg.utterances = 2
	tcfg.eval_every = 2
	tcfg.log_every = 1000
	rand.reset(tcfg.seed)
	e := speaker.encoder_new(cfg)
	opt := speaker.encoder_optimizer(&e, tcfg.learning_rate)
	defer speaker.encoder_free(&e)
	defer nn.adam_free(&opt)
	dir := filepath.join({tmp, "run"}, context.temp_allocator) or_else ""
	log, _ := train.run_log_open(dir, speaker.SPEAKER_LOG_COLUMNS, quiet = true)
	defer train.run_log_close(&log)
	res, ok := speaker.speaker_train(&e, &opt, &pool, &val, tcfg, &log, dir, 0)
	check(ok && res.step == 2, "speaker_train with 2 of 4 speakers from the mix group: ok %v, step %d", ok, res.step)
	too_many := tcfg
	too_many.speakers = 5
	too_many.mix_speakers = 1
	_, tok := speaker.speaker_train(&e, &opt, &pool, &val, too_many, &log, dir, 0)
	check(!tok, "speaker_train accepted a batch of 5 with 1 mix speaker (4 of the 3 other speakers)")
	fmt.printfln("    200 batches of 2 + 2 speakers: %d wrong, draws per speaker %v; oversized groups refused; 2 training steps with the mix", bad, seen)
}

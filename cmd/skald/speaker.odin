package main

import gpu "../../wotan/wotan/gpu"
import nn "../../wotan/wotan/nn"
import t "../../wotan/wotan/tensor"
import data "../../skald/data"
import dsp "../../skald/dsp"
import speaker "../../skald/speaker"
import train "../../skald/train"
import "core:fmt"
import "core:math/rand"
import "core:mem/virtual"
import "core:os"
import "core:path/filepath"
import "core:strconv"
import "core:strings"

// <data root>/prepared/speaker/<name>: the default feature cache of a corpus.
speaker_cache_dir :: proc(name: string) -> string {
	return train.run_file(data.data_root(context.temp_allocator), fmt.tprintf("prepared/speaker/%s", name), context.temp_allocator)
}

// A corpus argument: a LibriTTS-R subset name (under <data root>/LibriTTS_R)
// or a folder; its audio folder and its cache name.
@(private = "file")
corpus_dir :: proc(arg: string) -> (dir, name: string, ok: bool) {
	if d, found := data.libritts_r_dir(arg, context.temp_allocator); found {
		return d, arg, true
	}
	if os.is_dir(arg) {
		return arg, filepath.base(filepath.clean(arg, context.temp_allocator) or_else arg), true
	}
	return "", "", false
}

cmd_spk_prepare :: proc(args: []string) -> int {
	threads := 0
	out := ""
	corpora := make([dynamic]string, context.temp_allocator)
	for i := 0; i < len(args); i += 1 {
		value := i + 1 < len(args) ? args[i + 1] : ""
		switch args[i] {
		case "--threads":
			threads, _ = strconv.parse_int(value)
			i += 1
		case "--out":
			out = value
			i += 1
		case:
			if strings.has_prefix(args[i], "--") {
				fmt.eprintfln("skald spk-prepare: unknown option %q", args[i])
				return 2
			}
			append(&corpora, args[i])
		}
	}
	if len(corpora) == 0 {
		fmt.eprintln("skald spk-prepare: no corpus given (a LibriTTS-R subset name or a folder)")
		return 2
	}
	if out != "" && len(corpora) > 1 {
		fmt.eprintln("skald spk-prepare: --out needs a single corpus")
		return 2
	}
	for c in corpora {
		dir, name, ok := corpus_dir(c)
		if !ok {
			fmt.eprintfln("skald spk-prepare: %s is neither a LibriTTS-R subset under the data root nor a folder", c)
			return 1
		}
		dest := out != "" ? out : speaker_cache_dir(name)
		fmt.printfln("%s -> %s", dir, dest)
		r, rok := speaker.cache_build(dir, dest, threads = threads, progress = true)
		if !rok {
			fmt.eprintfln("skald spk-prepare: preparing %s failed (no audio, or writing %s)", dir, dest)
			return 1
		}
		hours := f64(r.frames) * f64(speaker.ENCODER_BASE.hop) / f64(speaker.ENCODER_BASE.sample_rate) / 3600
		if r.reused {
			fmt.printfln("%s: complete already: %d utterances of %d speakers, %.1f h", dest, r.utterances, r.speakers, hours)
		} else {
			fmt.printfln("%s: %d utterances of %d speakers (%.1f h), %d of %d files skipped, %.0f s", dest, r.utterances, r.speakers, hours, r.skipped, r.files, r.seconds)
		}
	}
	return 0
}

@(private = "file")
open_caches :: proc(dirs: []string, cmd: string) -> (caches: [dynamic]^speaker.Cache, ok: bool) {
	caches = make([dynamic]^speaker.Cache)
	for d in dirs {
		c := new(speaker.Cache)
		cok: bool
		c^, cok = speaker.cache_open(d)
		if !cok {
			fmt.eprintfln("skald %s: no feature cache in %s (run skald spk-prepare)", cmd, d)
			free(c)
			close_caches(&caches)
			return {}, false
		}
		append(&caches, c)
	}
	return caches, true
}

@(private = "file")
close_caches :: proc(caches: ^[dynamic]^speaker.Cache) {
	for c in caches {
		speaker.cache_close(c)
		free(c)
	}
	delete(caches^)
}

cmd_spk_train :: proc(args: []string) -> int {
	root := data.data_root(context.temp_allocator)
	data_dirs := []string{speaker_cache_dir("train-clean-100"), speaker_cache_dir("train-clean-360")}
	val_dir := speaker_cache_dir("dev-clean")
	dir := train.run_file(root, "runs/speaker", context.temp_allocator)
	cfg := speaker.SPEAKER_TRAIN_DEFAULT
	fresh, cpu_only := false, false
	for i := 0; i < len(args); i += 1 {
		value := i + 1 < len(args) ? args[i + 1] : ""
		switch args[i] {
		case "--data":
			data_dirs = strings.split(value, ",", context.temp_allocator)
			i += 1
		case "--val":
			val_dir = value
			i += 1
		case "--out":
			dir = value
			i += 1
		case "--steps":
			cfg.steps, _ = strconv.parse_int(value)
			i += 1
		case "--speakers":
			cfg.speakers, _ = strconv.parse_int(value)
			i += 1
		case "--hours":
			h, _ := strconv.parse_f64(value)
			cfg.max_seconds = 3600 * h
			i += 1
		case "--fresh":
			fresh = true
		case "--no-augment":
			cfg.augment = {}
		case "--cpu":
			cpu_only = true
		case:
			fmt.eprintfln("skald spk-train: unknown option %q", args[i])
			return 2
		}
	}
	if cfg.steps <= 0 || cfg.speakers < 2 {
		fmt.eprintln("skald spk-train: --steps must be positive and --speakers at least 2")
		return 2
	}
	caches, cok := open_caches(data_dirs, "spk-train")
	if !cok {return 1}
	defer close_caches(&caches)
	val_cache: speaker.Cache
	vok: bool
	val_cache, vok = speaker.cache_open(val_dir)
	if !vok {
		fmt.eprintfln("skald spk-train: no feature cache in %s (run skald spk-prepare dev-clean)", val_dir)
		return 1
	}
	defer speaker.cache_close(&val_cache)
	for c in caches {
		if c.settings != val_cache.settings {
			fmt.eprintfln("skald spk-train: %s and %s hold features of different settings", c.dir, val_dir)
			return 1
		}
	}
	if !train.make_run_dir(dir) {
		fmt.eprintfln("skald spk-train: cannot create %s", dir)
		return 1
	}
	on_gpu := open_gpu(cpu_only)
	defer if on_gpu {
		gpu.shutdown()
	}
	ckpt := train.run_file(dir, "checkpoint.bin", context.temp_allocator)
	e: speaker.Encoder
	opt: nn.Adam
	start := 0
	if !fresh && os.exists(ckpt) {
		ok: bool
		e, opt, start, ok = speaker.speaker_checkpoint_load(ckpt, cfg.learning_rate)
		if !ok {
			fmt.eprintfln("skald spk-train: cannot read the checkpoint %s (use --fresh to start over)", ckpt)
			return 1
		}
		fmt.printfln("resuming %s at step %d", dir, start)
	} else {
		rand.reset(cfg.seed)
		e = speaker.encoder_new()
		opt = speaker.encoder_optimizer(&e, cfg.learning_rate)
	}
	defer speaker.encoder_free(&e)
	defer nn.adam_free(&opt)
	if speaker.features_line(e.cfg, context.temp_allocator) != val_cache.settings {
		fmt.eprintfln("skald spk-train: the feature caches were made with other settings than the encoder's (rerun skald spk-prepare)")
		return 1
	}
	if on_gpu {
		speaker.encoder_to_device(&e)
	}
	pool := speaker.speaker_pool_make(caches[:], e.cfg.frames, cfg.utterances)
	defer speaker.speaker_pool_destroy(&pool)
	val, valok := speaker.validation_set_make(&val_cache, cfg.eval_utterances)
	if !valok {
		fmt.eprintfln("skald spk-train: cannot read the held-out features in %s", val_dir)
		return 1
	}
	defer speaker.validation_set_free(&val)
	n_params := 0
	for p in speaker.encoder_parameters(&e, context.temp_allocator) {n_params += t.tensor_numel(p)}
	fmt.printfln(
		"speaker encoder: %d parameters; steps %d to %d, %d speakers x %d utterances; %d training speakers in %d caches, %d held-out utterances of %d speakers; run folder %s",
		n_params,
		start,
		cfg.steps,
		cfg.speakers,
		cfg.utterances,
		len(pool.speakers),
		len(caches),
		len(val.mels),
		len(val_cache.speakers),
		dir,
	)
	if cfg.augment.p > 0 {
		a := cfg.augment
		fmt.printfln(
			"augmentation: %.0f%% of the windows, reverberation (RT60 %.1f-%.1f s, DRR %.0f-%.0f dB), noise (SNR %.0f-%.0f dB), channel EQ (tilt +-%.0f dB, ripple +-%.0f dB)",
			100 * a.p, a.rt60[0], a.rt60[1], a.drr_db[0], a.drr_db[1], a.snr_db[0], a.snr_db[1], a.eq_tilt_db, a.eq_ripple_db,
		)
	}
	if cfg.max_seconds > 0 {
		fmt.printfln("session limit: %.2f h", cfg.max_seconds / 3600)
	}
	log, log_ok := train.run_log_open(dir, speaker.SPEAKER_LOG_COLUMNS)
	if !log_ok {
		fmt.eprintfln("skald spk-train: cannot write the log in %s", dir)
		return 1
	}
	defer train.run_log_close(&log)
	r, rok := speaker.speaker_train(&e, &opt, &pool, &val, cfg, &log, dir, start)
	if !rok {
		fmt.eprintln("skald spk-train: training failed (too few speakers, reading features or writing a checkpoint)")
		return 1
	}
	if r.stopped {
		fmt.printfln("session limit reached at step %d; run the same command again to continue", r.step)
	} else {
		fmt.printfln("done at step %d", r.step)
	}
	return 0
}

default_speaker_model :: proc() -> string {
	return train.run_file(data.data_root(context.temp_allocator), "runs/speaker/encoder_best.bin", context.temp_allocator)
}

cmd_spk_eval :: proc(args: []string) -> int {
	model := default_speaker_model()
	per_speaker := 0
	emb_out := ""
	enrol, group := 0, 1
	cpu_only := false
	// the cache folders outlive the temporary allocator, which is freed after each
	dirs := make([dynamic]string)
	defer {
		for d in dirs {delete(d)}
		delete(dirs)
	}
	for i := 0; i < len(args); i += 1 {
		value := i + 1 < len(args) ? args[i + 1] : ""
		switch args[i] {
		case "--model":
			model = value
			i += 1
		case "--per-speaker":
			per_speaker, _ = strconv.parse_int(value)
			i += 1
		case "--embeddings":
			emb_out = value
			i += 1
		case "--enrol":
			enrol, _ = strconv.parse_int(value)
			i += 1
		case "--group":
			group, _ = strconv.parse_int(value)
			i += 1
		case "--cpu":
			cpu_only = true
		case:
			if strings.has_prefix(args[i], "--") {
				fmt.eprintfln("skald spk-eval: unknown option %q", args[i])
				return 2
			}
			d := args[i]
			if !os.is_dir(d) {d = speaker_cache_dir(d)}
			append(&dirs, strings.clone(d))
		}
	}
	if enrol < 0 || group < 1 {
		fmt.eprintln("skald spk-eval: --enrol must be at least 0 and --group at least 1")
		return 2
	}
	if len(dirs) == 0 {
		append(&dirs, strings.clone(speaker_cache_dir("dev-clean")), strings.clone(speaker_cache_dir("test-clean")))
	}
	e, step, ok := speaker.encoder_load(model)
	if !ok {
		fmt.eprintfln("skald spk-eval: cannot load %s", model)
		return 1
	}
	defer speaker.encoder_free(&e)
	on_gpu := open_gpu(cpu_only)
	defer if on_gpu {
		gpu.shutdown()
	}
	if on_gpu {speaker.encoder_to_device(&e)}
	fmt.printfln("%s (step %d)", model, step)
	emb_file: ^os.File
	if emb_out != "" {
		ferr: os.Error
		emb_file, ferr = os.create(emb_out)
		if ferr != nil {
			fmt.eprintfln("skald spk-eval: cannot write %s", emb_out)
			return 1
		}
		fmt.fprintln(emb_file, "corpus\tspeaker\tchapter\tid\tembedding")
	}
	defer if emb_file != nil {os.close(emb_file)}
	for d in dirs {
		c, cok := speaker.cache_open(d)
		if !cok {
			fmt.eprintfln("skald spk-eval: no feature cache in %s (run skald spk-prepare)", d)
			return 1
		}
		defer speaker.cache_close(&c)
		if c.settings != speaker.features_line(e.cfg, context.temp_allocator) {
			fmt.eprintfln("skald spk-eval: %s holds features of other settings than the encoder's", d)
			return 1
		}
		vs, vok := speaker.validation_set_make(&c, per_speaker)
		if !vok {
			fmt.eprintfln("skald spk-eval: cannot read the features in %s", d)
			return 1
		}
		defer speaker.validation_set_free(&vs)
		emb := speaker.embed_utterances(&e, vs.mels, allocator = context.temp_allocator)
		all := speaker.pair_scores(emb, vs.speakers, vs.chapters, false)
		defer speaker.pair_scores_destroy(&all)
		cross := speaker.pair_scores(emb, vs.speakers, vs.chapters, true)
		defer speaker.pair_scores_destroy(&cross)
		rate, thr := speaker.eer(all.same[:], all.other[:])
		rate_s, thr_s := speaker.eer(cross.same[:], cross.other[:])
		mean :: proc(xs: []f64) -> f64 {
			s := 0.0
			for x in xs {s += x}
			return s / f64(max(len(xs), 1))
		}
		fmt.printfln("%s: %d utterances of %d speakers", d, len(vs.mels), len(c.speakers))
		fmt.printfln("    EER %.2f %% at cosine %.3f (%d target, %d non-target pairs)", 100 * rate, thr, len(all.same), len(all.other))
		fmt.printfln("    across sessions (target pairs of different chapters): EER %.2f %% at cosine %.3f (%d target pairs)", 100 * rate_s, thr_s, len(cross.same))
		fmt.printfln("    mean cosine: same speaker %.3f, same speaker across sessions %.3f, different speakers %.3f", mean(all.same[:]), mean(cross.same[:]), mean(all.other[:]))
		if enrol > 0 {
			en := speaker.enrolment_scores(emb, vs.speakers, enrol, group)
			defer speaker.pair_scores_destroy(&en)
			rate_e, thr_e := speaker.eer(en.same[:], en.other[:])
			m1, t1 := speaker.miss_rate_at(en.same[:], en.other[:], 0.01)
			m01, t01 := speaker.miss_rate_at(en.same[:], en.other[:], 0.001)
			fmt.printfln("    enrolment of %d utterances against tests of %d (%d target, %d non-target trials): EER %.2f %% at cosine %.3f", enrol, group, len(en.same), len(en.other), 100 * rate_e, thr_e)
			fmt.printfln("    misses at 1 %% false acceptance: %.2f %% (cosine %.3f); at 0.1 %%: %.2f %% (cosine %.3f)", 100 * m1, t1, 100 * m01, t01)
		}
		if emb_file != nil {
			name := filepath.base(filepath.clean(d, context.temp_allocator) or_else d)
			for row, i in emb {
				fmt.fprintf(emb_file, "%s\t%s\t%s\t%s\t", name, c.speakers[vs.speakers[i]], vs.chapters[i], vs.ids[i])
				for v, k in row {fmt.fprintf(emb_file, k == 0 ? "%.6f" : ",%.6f", v)}
				fmt.fprintln(emb_file)
			}
		}
		free_all(context.temp_allocator)
	}
	return 0
}

cmd_spk_similarity :: proc(args: []string) -> int {
	model := default_speaker_model()
	cpu_only := false
	files := make([dynamic]string, context.temp_allocator)
	for i := 0; i < len(args); i += 1 {
		value := i + 1 < len(args) ? args[i + 1] : ""
		switch args[i] {
		case "--model":
			model = value
			i += 1
		case "--cpu":
			cpu_only = true
		case:
			append(&files, args[i])
		}
	}
	if len(files) < 2 {
		fmt.eprintln("skald spk-similarity: give at least two audio files")
		return 2
	}
	e, _, ok := speaker.encoder_load(model)
	if !ok {
		fmt.eprintfln("skald spk-similarity: cannot load %s", model)
		return 1
	}
	defer speaker.encoder_free(&e)
	on_gpu := open_gpu(cpu_only)
	defer if on_gpu {
		gpu.shutdown()
	}
	if on_gpu {speaker.encoder_to_device(&e)}
	mels := make([]dsp.Mel_Spectrogram, len(files), context.temp_allocator)
	for f, i in files {
		m, mok := speaker.utterance_mel_file(f, e.cfg, context.temp_allocator)
		if !mok {
			fmt.eprintfln("skald spk-similarity: cannot read %s (or it is silent)", f)
			return 1
		}
		mels[i] = m
	}
	emb := speaker.embed_utterances(&e, mels, allocator = context.temp_allocator)
	for f, i in files[1:] {
		s := 0.0
		for v, k in emb[0] {s += v * emb[i + 1][k]}
		fmt.printfln("%.4f  %s ~ %s", s, files[0], f)
	}
	return 0
}

// The speaker embedding of every utterance of a prepared dataset, for
// multi-speaker training, into <dataset>/speaker_embeddings.bin. The
// log-mels come from the speaker feature caches (matched by utterance id),
// or from the audio files when a cache lacks an utterance and --audio names
// the folder the dataset's audio paths are relative to.
cmd_spk_embed :: proc(args: []string) -> int {
	model := default_speaker_model()
	cpu_only := false
	audio_dir := ""
	dataset := ""
	caches := make([dynamic]string, context.temp_allocator)
	no_cache := false
	for i := 0; i < len(args); i += 1 {
		value := i + 1 < len(args) ? args[i + 1] : ""
		switch args[i] {
		case "--model":
			model = value
			i += 1
		case "--no-cache":
			no_cache = true
		case "--cache":
			for c in strings.split(value, ",", context.temp_allocator) {append(&caches, c)}
			i += 1
		case "--audio":
			audio_dir = value
			i += 1
		case "--cpu":
			cpu_only = true
		case:
			if strings.has_prefix(args[i], "--") || dataset != "" {
				fmt.eprintfln("skald spk-embed: unexpected argument %q", args[i])
				return 2
			}
			dataset = args[i]
		}
	}
	if dataset == "" {
		fmt.eprintln("skald spk-embed: name a prepared dataset folder")
		return 2
	}
	if len(caches) == 0 && !no_cache {
		for name in ([]string{"train-clean-100", "train-clean-360", "dev-clean", "test-clean"}) {
			if dir := speaker_cache_dir(name); os.is_dir(dir) {append(&caches, dir)}
		}
	}
	ds, dok := data.dataset_open(dataset)
	if !dok {
		fmt.eprintfln("skald spk-embed: no prepared dataset in %s", dataset)
		return 1
	}
	defer data.dataset_close(&ds)
	e, _, ok := speaker.encoder_load(model)
	if !ok {
		fmt.eprintfln("skald spk-embed: cannot load %s", model)
		return 1
	}
	defer speaker.encoder_free(&e)

	// where each utterance's log-mel comes from
	Place :: struct {
		cache, index: int, // cache -1: the audio file
	}
	opened := make([dynamic]speaker.Cache, context.temp_allocator)
	defer for &c in opened {speaker.cache_close(&c)}
	by_id := make(map[string]Place, allocator = context.temp_allocator)
	for dir in caches {
		c, cok := speaker.cache_open(dir)
		if !cok {
			fmt.eprintfln("skald spk-embed: no speaker feature cache in %s", dir)
			return 1
		}
		if c.n_mels != e.cfg.n_mels {
			fmt.eprintfln("skald spk-embed: the cache %s has %d mel bands, the encoder %d", dir, c.n_mels, e.cfg.n_mels)
			return 1
		}
		append(&opened, c)
		for u, i in c.utterances {by_id[u.id] = {len(opened) - 1, i}}
	}
	places := make([]Place, len(ds.utterances), context.temp_allocator)
	missing := 0
	for u, i in ds.utterances {
		p, found := by_id[u.id]
		if !found {
			p = {-1, i}
			missing += 1
		}
		places[i] = p
	}
	if missing > 0 && audio_dir == "" {
		fmt.eprintfln("skald spk-embed: %d of %d utterances are in no cache (%v); give --audio DIR to compute them from the audio files", missing, len(ds.utterances), caches[:])
		return 1
	}
	fmt.printfln("%d utterances: %d from %d caches, %d from the audio files; encoder %s", len(ds.utterances), len(ds.utterances) - missing, len(opened), missing, model)

	on_gpu := open_gpu(cpu_only)
	defer if on_gpu {
		gpu.shutdown()
	}
	if on_gpu {speaker.encoder_to_device(&e)}
	E := e.cfg.embed
	values := make([]f32, len(ds.utterances) * E)
	defer delete(values)
	ids := make([]string, len(ds.utterances), context.temp_allocator)
	scope: t.Graph_Scope
	defer t.graph_scope_destroy(&scope)
	// each chunk's temporary memory in an arena of its own, freed after it
	chunk_mem: virtual.Arena
	_ = virtual.arena_init_growing(&chunk_mem)
	defer virtual.arena_destroy(&chunk_mem)
	outer_temp := context.temp_allocator
	CHUNK :: 512
	for lo := 0; lo < len(ds.utterances); lo += CHUNK {
		context.temp_allocator = virtual.arena_allocator(&chunk_mem)
		defer context.temp_allocator = outer_temp
		hi := min(lo + CHUNK, len(ds.utterances))
		mels := make([]dsp.Mel_Spectrogram, hi - lo, context.temp_allocator)
		for i in lo ..< hi {
			u := ds.utterances[i]
			ids[i] = u.id
			p := places[i]
			mok: bool
			if p.cache >= 0 {
				mels[i - lo], mok = speaker.cache_mel(&opened[p.cache], p.index, context.temp_allocator)
			} else {
				path, _ := filepath.join({audio_dir, u.audio}, context.temp_allocator)
				mels[i - lo], mok = speaker.utterance_mel_file(path, e.cfg, context.temp_allocator)
			}
			if !mok {
				fmt.eprintfln("skald spk-embed: cannot read the features of %s", u.id)
				return 1
			}
		}
		emb := speaker.embed_utterances(&e, mels, &scope, allocator = context.temp_allocator)
		for row, k in emb {
			for v, j in row {values[(lo + k) * E + j] = f32(v)}
		}
		virtual.arena_free_all(&chunk_mem)
		if hi % (20 * CHUNK) == 0 || hi == len(ds.utterances) {
			fmt.printfln("%d / %d", hi, len(ds.utterances))
		}
	}
	note := fmt.tprintf("skald-embeddings 1 dim=%d model=%s", E, model)
	out := data.embeddings_path(dataset, context.temp_allocator)
	if !data.embeddings_write(out, note, E, ids, values) {
		fmt.eprintfln("skald spk-embed: cannot write %s", out)
		return 1
	}
	fmt.printfln("wrote %s", out)
	return 0
}

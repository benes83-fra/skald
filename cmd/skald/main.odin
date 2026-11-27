// The skald command-line tool. The commands of the later work packages
// (record, clone, detect, eval) come with them.
package main

import gpu "../../wotan/wotan/gpu"
import nn "../../wotan/wotan/nn"
import t "../../wotan/wotan/tensor"
import skald "../../skald"
import acoustic "../../skald/acoustic"
import audio "../../skald/audio"
import data "../../skald/data"
import text "../../skald/text"
import train "../../skald/train"
import "core:fmt"
import "core:math/rand"
import "core:os"
import "core:strconv"
import "core:strings"
import "core:time"

USAGE :: `usage: skald <command> [options]

commands:
  phonemize [--model FILE] TEXT...   print the phonemes of TEXT (dictionary,
                                     then the G2P model for other words)
  g2p-train [options]                train the G2P model on CMUdict
      --out DIR        run folder (default <data root>/runs/g2p); a
                       checkpoint there is resumed
      --steps N        total training steps (default 30000)
      --batch N        words per batch (default 256)
      --warmup N       learning-rate warmup steps (default 2000)
      --fresh          start over even if DIR has a checkpoint
      --cpu            train on the CPU even if a GPU is available
  g2p-eval [--model FILE] [--split test|dev] [--cpu]
                                     phoneme and word error rates of a G2P model
  prepare DATASET [options]          prepare a dataset into a feature store
      DATASET          ljspeech | vctk | libritts-r SUBSET | user DIR SPEAKER
      --out DIR        output folder (default <data root>/prepared/<name>);
                       a stopped preparation there is resumed
      --threads N      worker threads (default: one per core)
      --limit N        only the first N utterances (by id)
      --mic mic1|mic2  VCTK microphone (default mic1)
      --model FILE     G2P model for words outside CMUdict
      --fresh          start over even if DIR holds a preparation
  dataset-info DIR                   summary of a prepared dataset
  tts-train [options]                train the acoustic model; a checkpoint in
                                     the run folder is resumed
      --data DIR       prepared dataset (default <data root>/prepared/ljspeech)
      --out DIR        run folder (default <data root>/runs/acoustic)
      --steps N        total training steps (default 1000000)
      --hours H        stop after H hours with a checkpoint (one session)
      --fresh          start over even if DIR has a checkpoint
      --reset-pitch    resume with a new, untrained pitch predictor
      --cpu            train on the CPU even if a GPU is available
  tts-fit-pitch [options]            fit a new pitch predictor to a trained
                                     acoustic model, the rest frozen, stopping
                                     early on the validation error
      --model FILE     model (default <data root>/runs/acoustic/acoustic.bin)
      --data DIR       prepared dataset (default <data root>/prepared/ljspeech)
      --out DIR        output folder (default <data root>/runs/acoustic/pitch_fit):
                       acoustic.bin (the best fit) and log.csv; a fit starts over
      --hours H        stop after H hours
      --eval           only print the model's pitch error on the validation split
      --cpu            train on the CPU even if a GPU is available
  say [options] TEXT...              synthesise TEXT to a WAV file (Griffin-Lim)
      --model FILE     acoustic model (default <data root>/runs/acoustic/acoustic.bin)
      -o FILE          output (default say.wav)
      --pace X         speaking pace, > 1 slower (default 1)
      --iters N        Griffin-Lim iterations (default 64)
      --cpu            run on the CPU
  --version                          print the version
  --help                             print this help

The data root is $SKALD_DATA, or data/ in the working directory (see README).
The G2P model defaults to <data root>/runs/g2p/g2p.bin.
`

main :: proc() {
	args := os.args[1:]
	if len(args) == 0 {
		fmt.eprint(USAGE)
		os.exit(2)
	}
	code := 0
	switch args[0] {
	case "--version", "-v":
		fmt.printfln("skald %s", skald.VERSION)
	case "--help", "-h":
		fmt.print(USAGE)
	case "phonemize":
		code = cmd_phonemize(args[1:])
	case "g2p-train":
		code = cmd_g2p_train(args[1:])
	case "g2p-eval":
		code = cmd_g2p_eval(args[1:])
	case "prepare":
		code = cmd_prepare(args[1:])
	case "dataset-info":
		code = cmd_dataset_info(args[1:])
	case "tts-train":
		code = cmd_tts_train(args[1:])
	case "tts-fit-pitch":
		code = cmd_tts_fit_pitch(args[1:])
	case "say":
		code = cmd_say(args[1:])
	case:
		fmt.eprintfln("skald: unknown command %q", args[0])
		fmt.eprint(USAGE)
		code = 2
	}
	os.exit(code)
}

default_run_dir :: proc() -> string {
	return train.run_file(data.data_root(context.temp_allocator), "runs/g2p", context.temp_allocator)
}

default_model :: proc() -> string {
	return train.run_file(default_run_dir(), "g2p.bin", context.temp_allocator)
}

load_lexicon :: proc() -> (lex: text.Lexicon, ok: bool) {
	path, found := data.cmudict_path(context.temp_allocator)
	if !found {
		fmt.eprintfln("skald: %s not found (download CMUdict into the data root, see README)", path)
		return {}, false
	}
	lex, ok = text.load_cmudict(path)
	if !ok {
		fmt.eprintfln("skald: cannot parse %s", path)
	}
	return
}

// Opens the GPU unless --cpu; false means the CPU is used.
open_gpu :: proc(cpu_only: bool) -> bool {
	if cpu_only {
		fmt.println("device: CPU (--cpu)")
		return false
	}
	if !gpu.init() {
		fmt.println("device: CPU (no GPU:", gpu.init_error(), ")")
		return false
	}
	info := gpu.device_info()
	fmt.printfln("device: %s (%v)", info.name, info.backend)
	return true
}

cmd_phonemize :: proc(args: []string) -> int {
	model := default_model()
	words := make([dynamic]string, context.temp_allocator)
	for i := 0; i < len(args); i += 1 {
		if args[i] == "--model" && i + 1 < len(args) {
			model = args[i + 1]
			i += 1
		} else {
			append(&words, args[i])
		}
	}
	if len(words) == 0 {
		fmt.eprintln("skald phonemize: no text given")
		return 2
	}
	lex, ok := load_lexicon()
	if !ok {
		return 1
	}
	defer text.lexicon_destroy(&lex)
	fe := text.Frontend{lexicon = &lex}
	m, _, model_ok := text.g2p_load(model)
	if model_ok {
		fe.g2p = &m
	}
	defer if model_ok {
		text.g2p_model_free(&m)
	}
	r, rok := text.text_to_symbols(fe, strings.join(words[:], " ", context.temp_allocator))
	if !rok {
		fmt.eprintfln("skald phonemize: a word is not in the dictionary and there is no G2P model at %s", model)
		return 1
	}
	defer text.front_result_destroy(&r)
	fmt.println(r.text)
	fmt.println(text.symbols_to_string(r.symbols, context.temp_allocator))
	for tok in r.tokens {
		if tok.source == .G2P && !tok.punctuation {
			fmt.printfln("  (G2P) %s", tok.word)
		}
	}
	return 0
}

G2P_Train_State :: struct {
	m:    ^text.G2P_Model,
	opt:  ^nn.Adam,
	ckpt: string,
}

cmd_g2p_train :: proc(args: []string) -> int {
	dir := default_run_dir()
	cfg := text.G2P_TRAIN_DEFAULT
	fresh, cpu_only := false, false
	for i := 0; i < len(args); i += 1 {
		value := i + 1 < len(args) ? args[i + 1] : ""
		switch args[i] {
		case "--out":
			dir = value
			i += 1
		case "--steps":
			cfg.steps, _ = strconv.parse_int(value)
			i += 1
		case "--batch":
			cfg.batch_size, _ = strconv.parse_int(value)
			i += 1
		case "--warmup":
			cfg.warmup_steps, _ = strconv.parse_int(value)
			i += 1
		case "--fresh":
			fresh = true
		case "--cpu":
			cpu_only = true
		case:
			fmt.eprintfln("skald g2p-train: unknown option %q", args[i])
			return 2
		}
	}
	if cfg.steps <= cfg.warmup_steps || cfg.batch_size < 1 {
		fmt.eprintfln("skald g2p-train: --steps must exceed --warmup (%d) and --batch be positive", cfg.warmup_steps)
		return 2
	}
	lex, ok := load_lexicon()
	if !ok {
		return 1
	}
	defer text.lexicon_destroy(&lex)
	if !train.make_run_dir(dir) {
		fmt.eprintfln("skald g2p-train: cannot create %s", dir)
		return 1
	}
	on_gpu := open_gpu(cpu_only)
	defer if on_gpu {
		gpu.shutdown()
	}
	// counter-based dropout masks: computed on the GPU, identical on the CPU
	prev_masks := t.set_dropout_masks(.Counter)
	defer t.set_dropout_masks(prev_masks)

	ckpt := train.run_file(dir, "checkpoint.bin", context.temp_allocator)
	opt := nn.adam_new()
	defer nn.adam_free(&opt)
	m: text.G2P_Model
	start := 0
	resumed := false
	if !fresh && os.exists(ckpt) {
		m, start, resumed = text.g2p_load(ckpt, &opt, text.g2p_register)
		if !resumed {
			fmt.eprintfln("skald g2p-train: cannot read the checkpoint %s (use --fresh to start over)", ckpt)
			return 1
		}
		fmt.printfln("resuming %s at step %d", ckpt, start)
	} else {
		rand.reset(cfg.seed)
		m = text.g2p_model_new()
		text.g2p_register(&opt, &m)
	}
	defer text.g2p_model_free(&m)
	fmt.printfln("G2P model: %d parameters; %d training steps of %d words; run folder %s", text.g2p_parameter_count(&m), cfg.steps, cfg.batch_size, dir)
	if on_gpu {
		ps := text.g2p_parameters(&m, context.temp_allocator)
		gpu.to_device(ps[:])
	}

	log, log_ok := train.run_log_open(dir, text.G2P_LOG_COLUMNS)
	if !log_ok {
		fmt.eprintfln("skald g2p-train: cannot write the log in %s", dir)
		return 1
	}
	defer train.run_log_close(&log)
	state := G2P_Train_State{&m, &opt, ckpt}
	if start < cfg.steps {
		text.g2p_train(&m, &opt, &lex, cfg, &log, start, proc(user: rawptr, step: int) {
				s := (^G2P_Train_State)(user)
				if !text.g2p_save(s.m, s.ckpt, s.opt, step) {
					fmt.eprintfln("skald g2p-train: writing the checkpoint %s failed", s.ckpt)
				}
			}, &state)
	}

	model := train.run_file(dir, "g2p.bin", context.temp_allocator)
	if !text.g2p_save(&m, model, nil, cfg.steps) {
		fmt.eprintfln("skald g2p-train: writing %s failed", model)
		return 1
	}
	scores := text.g2p_evaluate(&m, &lex, .Test)
	report_scores("test", scores)
	fmt.printfln("model: %s", model)
	return 0
}

cmd_g2p_eval :: proc(args: []string) -> int {
	model := default_model()
	split := text.G2P_Split.Test
	cpu_only := false
	for i := 0; i < len(args); i += 1 {
		value := i + 1 < len(args) ? args[i + 1] : ""
		switch args[i] {
		case "--model":
			model = value
			i += 1
		case "--split":
			switch value {
			case "test":
				split = .Test
			case "dev":
				split = .Dev
			case:
				fmt.eprintfln("skald g2p-eval: --split is test or dev, not %q", value)
				return 2
			}
			i += 1
		case "--cpu":
			cpu_only = true
		case:
			fmt.eprintfln("skald g2p-eval: unknown option %q", args[i])
			return 2
		}
	}
	lex, ok := load_lexicon()
	if !ok {
		return 1
	}
	defer text.lexicon_destroy(&lex)
	m, step, mok := text.g2p_load(model)
	if !mok {
		fmt.eprintfln("skald g2p-eval: cannot load %s", model)
		return 1
	}
	defer text.g2p_model_free(&m)
	on_gpu := open_gpu(cpu_only)
	defer if on_gpu {
		gpu.shutdown()
	}
	if on_gpu {
		ps := text.g2p_parameters(&m, context.temp_allocator)
		gpu.to_device(ps[:])
	}
	fmt.printfln("model %s (trained %d steps)", model, step)
	report_scores(split == .Test ? "test" : "dev", text.g2p_evaluate(&m, &lex, split))
	return 0
}

report_scores :: proc(split: string, s: text.G2P_Scores) {
	fmt.printfln("%s split, %d words: PER %.2f %%, WER %.2f %% (without stress: PER %.2f %%, WER %.2f %%)", split, s.words, 100 * s.per, 100 * s.wer, 100 * s.per_nostress, 100 * s.wer_nostress)
}

cmd_prepare :: proc(args: []string) -> int {
	cfg := data.PREPARE_DEFAULT
	cfg.progress = true
	model := default_model()
	out, mic := "", "mic1"
	positional := make([dynamic]string, context.temp_allocator)
	for i := 0; i < len(args); i += 1 {
		value := i + 1 < len(args) ? args[i + 1] : ""
		switch args[i] {
		case "--out":
			out = value
			i += 1
		case "--threads":
			cfg.threads, _ = strconv.parse_int(value)
			i += 1
		case "--limit":
			cfg.limit, _ = strconv.parse_int(value)
			i += 1
		case "--mic":
			mic = value
			i += 1
		case "--model":
			model = value
			i += 1
		case "--fresh":
			cfg.fresh = true
		case:
			if strings.has_prefix(args[i], "--") {
				fmt.eprintfln("skald prepare: unknown option %q", args[i])
				return 2
			}
			append(&positional, args[i])
		}
	}
	if len(positional) == 0 {
		fmt.eprintln("skald prepare: name a dataset: ljspeech, vctk, libritts-r SUBSET or user DIR SPEAKER")
		return 2
	}

	// the sources and the default output name
	list: data.Source_List
	found, listed := false, false
	name, src_dir := "", ""
	switch positional[0] {
	case "ljspeech":
		src_dir, found = data.ljspeech_dir(context.temp_allocator)
		if found {
			list, listed = data.list_ljspeech(src_dir)
		}
		name = "ljspeech"
	case "vctk":
		src_dir, found = data.vctk_dir(context.temp_allocator)
		if found {
			list, listed = data.list_vctk(src_dir, mic)
		}
		name = mic == "mic1" ? "vctk" : fmt.tprintf("vctk-%s", mic)
	case "libritts-r":
		if len(positional) < 2 {
			fmt.eprintln("skald prepare libritts-r: name the subset, for example dev-clean")
			return 2
		}
		src_dir, found = data.libritts_r_dir(positional[1], context.temp_allocator)
		if found {
			list, listed = data.list_libritts_r(src_dir)
		}
		name = fmt.tprintf("libritts-r-%s", positional[1])
	case "user":
		if len(positional) < 3 {
			fmt.eprintln("skald prepare user: give the folder and the speaker name")
			return 2
		}
		src_dir, found = positional[1], os.is_dir(positional[1])
		if found {
			list, listed = data.list_user_recordings(positional[1], positional[2])
		}
		name = fmt.tprintf("user-%s", positional[2])
	case:
		fmt.eprintfln("skald prepare: unknown dataset %q", positional[0])
		return 2
	}
	if !found || !listed {
		fmt.eprintfln("skald prepare: no %s utterances found at %s (see README, Data)", positional[0], src_dir)
		return 1
	}
	defer data.source_list_destroy(&list)
	if out == "" {
		out, _ = data.prepared_dir(name, context.temp_allocator)
	}

	lex, ok := load_lexicon()
	if !ok {
		return 1
	}
	defer text.lexicon_destroy(&lex)
	fe := text.Frontend{lexicon = &lex}
	m, _, model_ok := text.g2p_load(model)
	if model_ok {
		fe.g2p = &m
	} else {
		fmt.printfln("no G2P model at %s: utterances with words outside CMUdict are left out", model)
	}
	defer if model_ok {
		text.g2p_model_free(&m)
	}
	fmt.printfln("preparing %d utterances from %s into %s", cfg.limit > 0 ? min(cfg.limit, len(list.sources)) : len(list.sources), src_dir, out)
	r, rok := data.prepare(&list, out, fe, cfg)
	if !rok {
		fmt.eprintfln("skald prepare: failed in %s (another preparation with other settings? use --fresh)", out)
		return 1
	}
	fmt.printfln(
		"%d of %d utterances prepared (%.2f h); left out: %d unreadable or too short, %d without pronunciation; %d words from the G2P model; %d of %d shards from an earlier run; %.0f s",
		r.prepared,
		r.utterances,
		r.hours,
		r.skipped_audio,
		r.skipped_text,
		r.g2p_words,
		r.shards_reused,
		r.shards,
		r.seconds,
	)
	return 0
}

cmd_dataset_info :: proc(args: []string) -> int {
	if len(args) != 1 {
		fmt.eprintln("skald dataset-info: give the folder of a prepared dataset")
		return 2
	}
	ds, ok := data.dataset_open(args[0])
	if !ok {
		fmt.eprintfln("skald dataset-info: no complete preparation in %s", args[0])
		return 1
	}
	defer data.dataset_close(&ds)
	all := make([]int, len(ds.utterances), context.temp_allocator)
	frames_max := 0
	for &v, i in all {
		v = i
		frames_max = max(frames_max, ds.utterances[i].frames)
	}
	st := data.dataset_stats(&ds, all)
	fmt.printfln("%s", ds.settings)
	fmt.printfln("%d utterances, %.2f h, %d speakers; left out: %d (audio), %d (text)", len(ds.utterances), data.dataset_hours(&ds), len(ds.speakers), ds.skipped[.Audio], ds.skipped[.Text])
	fmt.printfln("frames: %d in total, longest utterance %d", st.frames, frames_max)
	fmt.printfln("F0: mean %.1f Hz, std %.1f Hz over %d voiced frames (%.1f %%)", st.f0_mean, st.f0_std, st.voiced, 100 * f64(st.voiced) / f64(max(st.frames, 1)))
	fmt.printfln("energy: mean %.3f, std %.3f", st.energy_mean, st.energy_std)
	return 0
}

cmd_tts_train :: proc(args: []string) -> int {
	root := data.data_root(context.temp_allocator)
	data_dir := train.run_file(root, "prepared/ljspeech", context.temp_allocator)
	dir := train.run_file(root, "runs/acoustic", context.temp_allocator)
	cfg := acoustic.ACOUSTIC_TRAIN_DEFAULT
	fresh, cpu_only, reset_pitch := false, false, false
	for i := 0; i < len(args); i += 1 {
		value := i + 1 < len(args) ? args[i + 1] : ""
		switch args[i] {
		case "--data":
			data_dir = value
			i += 1
		case "--out":
			dir = value
			i += 1
		case "--reset-pitch":
			reset_pitch = true
		case "--steps":
			cfg.steps, _ = strconv.parse_int(value)
			i += 1
		case "--hours":
			h, _ := strconv.parse_f64(value)
			cfg.max_seconds = 3600 * h
			i += 1
		case "--fresh":
			fresh = true
		case "--cpu":
			cpu_only = true
		case:
			fmt.eprintfln("skald tts-train: unknown option %q", args[i])
			return 2
		}
	}
	ds, dok := data.dataset_open(data_dir)
	if !dok {
		fmt.eprintfln("skald tts-train: no prepared dataset in %s (skald prepare ljspeech)", data_dir)
		return 1
	}
	defer data.dataset_close(&ds)
	if !train.make_run_dir(dir) {
		fmt.eprintfln("skald tts-train: cannot create %s", dir)
		return 1
	}
	on_gpu := open_gpu(cpu_only)
	defer if on_gpu {
		gpu.shutdown()
	}
	prev_masks := t.set_dropout_masks(.Counter)
	defer t.set_dropout_masks(prev_masks)

	ckpt := train.run_file(dir, "checkpoint.bin", context.temp_allocator)
	opt := nn.adam_new(1e-3, 0.9, 0.98, 1e-9)
	defer nn.adam_free(&opt)
	m: acoustic.Acoustic_Model
	start := 0
	if !fresh && os.exists(ckpt) {
		ok: bool
		m, start, ok = acoustic.acoustic_load(ckpt, &opt)
		if !ok {
			fmt.eprintfln("skald tts-train: cannot read the checkpoint %s (use --fresh to start over)", ckpt)
			return 1
		}
		fmt.printfln("resuming %s at step %d", ckpt, start)
		if reset_pitch {
			rand.reset(cfg.seed + u64(start))
			if !acoustic.acoustic_reset_pitch_predictor(&m, &opt) {
				fmt.eprintln("skald tts-train: cannot reset the pitch predictor")
				return 1
			}
			fmt.println("pitch predictor reset to new random weights")
		}
	} else {
		rand.reset(cfg.seed)
		m = acoustic.acoustic_model_new()
		tr, _ := acoustic.acoustic_split(&ds, cfg, context.temp_allocator)
		st := data.dataset_stats(&ds, tr[:])
		m.f0_mean, m.f0_std, m.energy_mean, m.energy_std = st.f0_mean, st.f0_std, st.energy_mean, st.energy_std
		ps := acoustic.acoustic_parameters(&m, context.temp_allocator)
		for p in ps {nn.adam_add_param(&opt, p)}
	}
	defer acoustic.acoustic_model_free(&m)
	if on_gpu {
		ps := acoustic.acoustic_parameters(&m, context.temp_allocator)
		gpu.to_device(ps[:])
	}
	fmt.printfln("acoustic model: %d parameters; steps %d to %d; data %s (%d utterances); run folder %s", acoustic.acoustic_parameter_count(&m), start, cfg.steps, data_dir, len(ds.utterances), dir)
	if cfg.max_seconds > 0 {
		fmt.printfln("session limit: %.2f h", cfg.max_seconds / 3600)
	}
	log, log_ok := train.run_log_open(dir, acoustic.ACOUSTIC_LOG_COLUMNS)
	if !log_ok {
		fmt.eprintfln("skald tts-train: cannot write the log in %s", dir)
		return 1
	}
	defer train.run_log_close(&log)
	r, rok := acoustic.acoustic_train(&m, &opt, &ds, cfg, &log, dir, start)
	if !rok {
		fmt.eprintln("skald tts-train: training failed (reading a batch or writing a checkpoint)")
		return 1
	}
	if r.stopped {
		fmt.printfln("session limit reached at step %d; run the same command again to continue", r.step)
	} else {
		fmt.printfln("done at step %d", r.step)
	}
	return 0
}

cmd_tts_fit_pitch :: proc(args: []string) -> int {
	root := data.data_root(context.temp_allocator)
	data_dir := train.run_file(root, "prepared/ljspeech", context.temp_allocator)
	model := train.run_file(root, "runs/acoustic/acoustic.bin", context.temp_allocator)
	dir := train.run_file(root, "runs/acoustic/pitch_fit", context.temp_allocator)
	tcfg := acoustic.ACOUSTIC_TRAIN_DEFAULT
	fcfg := acoustic.PITCH_FIT_DEFAULT
	cpu_only, eval_only := false, false
	for i := 0; i < len(args); i += 1 {
		value := i + 1 < len(args) ? args[i + 1] : ""
		switch args[i] {
		case "--model":
			model = value
			i += 1
		case "--data":
			data_dir = value
			i += 1
		case "--out":
			dir = value
			i += 1
		case "--hours":
			h, _ := strconv.parse_f64(value)
			fcfg.max_seconds = 3600 * h
			i += 1
		case "--eval":
			eval_only = true
		case "--cpu":
			cpu_only = true
		case:
			fmt.eprintfln("skald tts-fit-pitch: unknown option %q", args[i])
			return 2
		}
	}
	ds, dok := data.dataset_open(data_dir)
	if !dok {
		fmt.eprintfln("skald tts-fit-pitch: no prepared dataset in %s (skald prepare ljspeech)", data_dir)
		return 1
	}
	defer data.dataset_close(&ds)
	m, step, mok := acoustic.acoustic_load(model)
	if !mok {
		fmt.eprintfln("skald tts-fit-pitch: cannot load %s", model)
		return 1
	}
	defer acoustic.acoustic_model_free(&m)
	if eval_only {
		on_gpu := open_gpu(cpu_only)
		defer if on_gpu {
			gpu.shutdown()
		}
		if on_gpu {
			ps := acoustic.acoustic_parameters(&m, context.temp_allocator)
			gpu.to_device(ps[:])
		}
		err, eok := acoustic.acoustic_pitch_error(&m, &ds, tcfg)
		if !eok {
			fmt.eprintln("skald tts-fit-pitch: no validation utterances")
			return 1
		}
		fmt.printfln("%s (step %d): pitch error %.4f on the validation split", model, step, err)
		return 0
	}
	if !train.make_run_dir(dir) {
		fmt.eprintfln("skald tts-fit-pitch: cannot create %s", dir)
		return 1
	}
	out := train.run_file(dir, "acoustic.bin", context.temp_allocator)
	log_path := train.run_file(dir, "log.csv", context.temp_allocator)
	for p in ([]string{out, log_path}) {
		if os.exists(p) && os.remove(p) != nil {
			fmt.eprintfln("skald tts-fit-pitch: cannot replace %s", p)
			return 1
		}
	}
	rand.reset(fcfg.seed)
	if !acoustic.acoustic_reset_pitch_predictor(&m) {
		fmt.eprintln("skald tts-fit-pitch: cannot reset the pitch predictor")
		return 1
	}
	opt := nn.adam_new(fcfg.learning_rate, 0.9, 0.98, 1e-9)
	defer nn.adam_free(&opt)
	pitch := make([dynamic]^t.Tensor, context.temp_allocator)
	acoustic.predictor_parameters(&pitch, &m.pitch)
	for p in pitch {nn.adam_add_param(&opt, p)}
	on_gpu := open_gpu(cpu_only)
	defer if on_gpu {
		gpu.shutdown()
	}
	prev_masks := t.set_dropout_masks(.Counter)
	defer t.set_dropout_masks(prev_masks)
	if on_gpu {
		ps := acoustic.acoustic_parameters(&m, context.temp_allocator)
		gpu.to_device(ps[:])
	}
	fmt.printfln("fitting a new pitch predictor to %s (step %d); data %s; output %s", model, step, data_dir, out)
	log, log_ok := train.run_log_open(dir, acoustic.PITCH_FIT_LOG_COLUMNS)
	if !log_ok {
		fmt.eprintfln("skald tts-fit-pitch: cannot write the log in %s", dir)
		return 1
	}
	defer train.run_log_close(&log)
	r, rok := acoustic.acoustic_fit_pitch(&m, &opt, &ds, tcfg, fcfg, &log, out, step)
	if !rok {
		fmt.eprintln("skald tts-fit-pitch: fit failed (reading a batch or writing the model)")
		return 1
	}
	reason := r.early_stop ? "no improvement" : "step or time limit"
	if r.best_step == 0 {
		fmt.printfln("stopped after %d steps (%s) before the first validation; nothing saved", r.steps, reason)
		return 1
	}
	fmt.printfln("stopped after %d steps (%s); best validation pitch error %.4f at step %d, saved to %s", r.steps, reason, r.best_val, r.best_step, out)
	return 0
}

cmd_say :: proc(args: []string) -> int {
	model := train.run_file(data.data_root(context.temp_allocator), "runs/acoustic/acoustic.bin", context.temp_allocator)
	out := "say.wav"
	pace := 1.0
	iters := 64
	cpu_only := false
	words := make([dynamic]string, context.temp_allocator)
	for i := 0; i < len(args); i += 1 {
		value := i + 1 < len(args) ? args[i + 1] : ""
		switch args[i] {
		case "--model":
			model = value
			i += 1
		case "-o":
			out = value
			i += 1
		case "--pace":
			pace, _ = strconv.parse_f64(value)
			i += 1
		case "--iters":
			iters, _ = strconv.parse_int(value)
			i += 1
		case "--cpu":
			cpu_only = true
		case:
			append(&words, args[i])
		}
	}
	if len(words) == 0 {
		fmt.eprintln("skald say: no text given")
		return 2
	}
	lex, ok := load_lexicon()
	if !ok {
		return 1
	}
	defer text.lexicon_destroy(&lex)
	fe := text.Frontend{lexicon = &lex}
	g, _, g_ok := text.g2p_load(default_model())
	if g_ok {
		fe.g2p = &g
	}
	defer if g_ok {
		text.g2p_model_free(&g)
	}
	r, rok := text.text_to_symbols(fe, strings.join(words[:], " ", context.temp_allocator))
	if !rok {
		fmt.eprintln("skald say: a word is not in the dictionary and there is no G2P model")
		return 1
	}
	defer text.front_result_destroy(&r)
	m, step, mok := acoustic.acoustic_load(model)
	if !mok {
		fmt.eprintfln("skald say: cannot load %s", model)
		return 1
	}
	defer acoustic.acoustic_model_free(&m)
	on_gpu := open_gpu(cpu_only)
	defer if on_gpu {
		gpu.shutdown()
	}
	if on_gpu {
		ps := acoustic.acoustic_parameters(&m, context.temp_allocator)
		gpu.to_device(ps[:])
	}
	start := time.tick_now()
	syn, sok := acoustic.synthesize(&m, r.symbols, pace)
	if !sok {
		fmt.eprintln("skald say: nothing to say")
		return 1
	}
	defer acoustic.synthesis_destroy(&syn)
	samples := acoustic.mel_to_audio(syn.mel, iters)
	defer delete(samples)
	a := audio.audio_make(len(samples), 1, 24000)
	defer audio.audio_destroy(&a)
	copy(a.samples, samples)
	audio.normalize_peak(&a, -1)
	if audio.wav_write(out, a, .PCM16) != .None {
		fmt.eprintfln("skald say: cannot write %s", out)
		return 1
	}
	secs := f64(len(samples)) / 24000
	fmt.printfln("%s: %.2f s of audio from model %s (step %d), %.2f s to synthesise", out, secs, model, step, time.duration_seconds(time.tick_since(start)))
	fmt.println(text.symbols_to_string(r.symbols, context.temp_allocator))
	return 0
}

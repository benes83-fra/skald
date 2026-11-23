// The skald command-line tool. The commands of the later work packages
// (prepare, train, record, clone, say, detect, eval) come with them.
package main

import gpu "../../wotan/wotan/gpu"
import nn "../../wotan/wotan/nn"
import t "../../wotan/wotan/tensor"
import skald "../../skald"
import data "../../skald/data"
import text "../../skald/text"
import train "../../skald/train"
import "core:fmt"
import "core:math/rand"
import "core:os"
import "core:strconv"
import "core:strings"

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

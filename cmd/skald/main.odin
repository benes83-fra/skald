// The skald command-line tool: the user-facing commands (record, prepare,
// train, clone, bundle, say; voice.odin; eval, eval.odin) and the advanced
// commands behind them.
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
import dsp "../../skald/dsp"
import speaker "../../skald/speaker"
import vocoder "../../skald/vocoder"
import util "../../wotan/wotan/util"
import "core:fmt"
import "core:math"
import "core:math/rand"
import "core:os"
import "core:strconv"
import "core:strings"
import "core:time"

USAGE :: `usage: skald <command> [options]

commands:
  record [options] DIR               recording mode: read prompts aloud into DIR
                                     (<id>.wav and <id>.txt per take, for
                                     prepare user DIR SPEAKER); each take is
                                     checked for clipping, level, noise and
                                     cut-off speech; prompts already recorded
                                     are skipped, so a session can stop any time
      --prompts FILE   prompt list: Festival lines ( id "text" ) or one
                       sentence per line (default <data root>/cmu_arctic/cmuarctic.data)
      --device N       capture device (default: the system's default)
      --list-devices   list the capture devices and exit
      --rate R         sample rate (default 48000)
      --check          check the takes already in DIR (recorded or imported
                       .wav/.flac/.mp3 files with a .txt beside them) and exit
  prepare DATASET [options]          prepare a dataset into a feature store
      DATASET          ljspeech | vctk | libritts-r SUBSET... | user DIR SPEAKER;
                       several LibriTTS-R subsets make one store, for example
                       libritts-r train-clean-100 train-clean-360
      --out DIR        output folder (default <data root>/prepared/<name>);
                       a stopped preparation there is resumed
      --threads N      worker threads (default: one per core)
      --limit N        only the first N utterances (by id)
      --mic mic1|mic2  VCTK microphone (default mic1)
      --model FILE     G2P model for words outside CMUdict
      --fresh          start over even if DIR holds a preparation
  train MODEL [options]              train a model: acoustic (tts-train), vocoder
                                     (voc-train), speaker (spk-train) or g2p
                                     (g2p-train); the options are theirs
  clone [options] DIR                clone the voice of a recording folder (skald
                                     record DIR) into a voice bundle: prepare,
                                     speaker embeddings, adaptation (tts-adapt,
                                     every recording not used for validation
                                     trains), bundle
      -o FILE          the bundle (default NAME.skald)
      --name NAME      the voice's name (default: the folder's name)
      --mode M         adaptation mode (default decoder; see tts-adapt)
      --steps N, --lr X, --dev N
                       adaptation settings (see tts-adapt; --dev default 10)
      --work DIR       working folder (default <data root>/runs/clone/NAME):
                       prepared data, embeddings, the adapted model
      --speaker-model FILE
                       speaker encoder (default <data root>/runs/speaker/encoder_best.bin)
      --cpu            adapt on the CPU (slow: about ten times the GPU time)
      and the model options of bundle (--model is the base model)
  bundle [options] -o FILE           make a voice bundle (.skald): one file with
                                     the acoustic model, vocoder, G2P model,
                                     dictionary, the speaker's embedding and a
                                     description, checked by a SHA-256 checksum
      --model FILE     acoustic model: adapted (tts-adapt, clone), multi-speaker
                       with --voice (zero-shot) or single-speaker (default
                       <data root>/runs/acoustic_multi/acoustic.bin)
      --voice FILE,... recordings of the voice; their mean speaker embedding
                       is stored (needed for a multi-speaker model that is
                       not adapted)
      --vocoder FILE   vocoder (default <data root>/runs/vocoder/vocoder.bin)
      --g2p FILE       G2P model (default <data root>/runs/g2p/g2p.bin)
      --lexicon FILE   dictionary (default <data root>/cmudict/cmudict.dict)
      --name NAME      the voice's name (default: the file's name)
      --licence TEXT   a licence line (repeatable; default: the training data
                       of skald's stock models)
      --precision P    f32 (default; half the size) or f64 (the weights
                       exactly as trained)
      --speaker-model FILE
                       speaker encoder for --voice
  bundle-info FILE                   check a bundle and print its description
  say [options] TEXT...              speak TEXT in a voice into a WAV file
      --voice FILE     voice bundle (.skald)
      -o FILE          output (default say.wav)
      --text FILE      read (more) text from FILE
      --pace X         speaking pace, > 1 slower (default 1)
      --gpu            synthesise on the GPU when there is one (default: CPU)
  eval [options] LIST                score voices on the test sentences of a
                                     benchmark list (benchmarks/ljspeech.tsv,
                                     benchmarks/vctk.tsv): each sentence is
                                     synthesised and compared with its
                                     recording (MCD-DTW, F0 RMSE, voicing
                                     error, speaker similarity to the list's
                                     enrolment recordings, EER, RTF)
      --voice [SPEAKER=]FILE
                       voice bundle for SPEAKER's sentences (repeatable);
                       without SPEAKER= for every speaker of the list
      --wavs DIR       score WAVs made elsewhere instead (DIR/<speaker>/<id>.wav
                       or DIR/<id>.wav) for every speaker of the list
      -o DIR           output (default <data root>/runs/eval/<list name>):
                       the WAVs, sentences.tsv and summary.txt
      --limit N        only the first N test sentences of each speaker
      --speaker-model FILE
                       speaker encoder (default <data root>/runs/speaker/encoder_best.bin;
                       without it no similarity scores)
      --no-similarity  skip the speaker similarity scores
      --gpu            synthesise and embed on the GPU when there is one
  dataset-info DIR                   summary of a prepared dataset
  phonemize [--model FILE] TEXT...   print the phonemes of TEXT (dictionary,
                                     then the G2P model for other words)

advanced commands (the steps behind the commands above):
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
  tts-train [options]                train the acoustic model; a checkpoint in
                                     the run folder is resumed
      --data DIR       prepared dataset (default <data root>/prepared/ljspeech);
                       with speaker embeddings beside it (spk-embed) the
                       model is multi-speaker
      --out DIR        run folder (default <data root>/runs/acoustic)
      --init FILE      start a new run from a single-speaker model of the
                       same size (a warm start; the speaker layers start
                       neutral)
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
  tts-zero-shot [options]            zero-shot evaluation of a multi-speaker
                                     model on unseen speakers: each speaker's
                                     first utterances as the reference clip,
                                     the next ones synthesised and scored
                                     with the speaker encoder against the
                                     rest (the recordings give the ceiling)
      --model FILE     model (default <data root>/runs/acoustic_multi/acoustic.bin)
      --vocoder FILE   vocoder (default <data root>/runs/vocoder/vocoder.bin)
      --data DIR       prepared held-out set (default
                       <data root>/prepared/libritts-r-test-clean)
      --audio DIR      its audio folder (default <data root>/LibriTTS_R/test-clean)
      --speaker-model FILE
                       speaker encoder (default <data root>/runs/speaker/encoder_best.bin)
      --ref-seconds S  length of the reference clips (default 10)
      --sentences N    synthesised sentences per speaker (default 5)
      --speakers N     at most N speakers (default all)
      --out DIR        output (default: zero_shot beside the model)
      --cpu            run on the CPU
  tts-adapt [options] SPEAKER        clone a voice by adaptation: fine-tune a
                                     multi-speaker model on one speaker of a
                                     prepared dataset with speaker embeddings
                                     (spk-embed); its utterances are split into
                                     held-out, dev and training sentences
      --model FILE     base model (default <data root>/runs/acoustic_multi/acoustic.bin)
      --data DIR       prepared dataset (default <data root>/prepared/vctk)
      --mode M         what trains: embedding (the voice alone), cln (the voice,
                       speaker projection and conditional layer norms; default)
                       or decoder (those and the decoder, mel layer and postnet)
      --minutes M      training audio (default 10; all: every utterance
                       not held out)
      --test N         held-out sentences (default 20)
      --dev N          dev sentences, validated every 250 steps; the model with
                       the lowest dev mel L1 is kept (default 10)
      --steps N        steps (default by mode: 1000, 1500, 1000)
      --lr X           learning rate (default by mode: 2e-3, 5e-4, 2e-4)
      --hours H        stop after H hours
      --out DIR        output (default <data root>/runs/adapt/<speaker>_<mode>):
                       acoustic.bin (the adapted model), log.csv, split.tsv
      --cpu            run on the CPU
  tts-adapt-eval [options] SPEAKER SPEAKER...
                                     adaptation against zero-shot on the
                                     speakers' held-out sentences (the split of
                                     tts-adapt): S8 similarity to each
                                     speaker's training audio, MCD-DTW
      --base FILE      zero-shot model (default <data root>/runs/acoustic_multi/acoustic.bin)
      --runs DIR       folder of the adapted models <speaker>_<mode>
                       (default <data root>/runs/adapt)
      --modes M,...    adapted systems to score (default embedding,cln,decoder)
      --data DIR       prepared dataset (default <data root>/prepared/vctk)
      --audio DIR      its audio folder (default <data root>/VCTK-Corpus-0.92)
      --vocoder FILE   vocoder (default <data root>/runs/vocoder/vocoder.bin)
      --speaker-model FILE
                       speaker encoder (default <data root>/runs/speaker/encoder_best.bin)
      --minutes M, --test N, --dev N
                       the split, as given to tts-adapt (defaults 10, 20, 10)
      --out DIR        output (default <data root>/runs/adapt/eval)
      --cpu            run on the CPU
  tts-say [options] TEXT...          synthesise TEXT to a WAV file from model
                                     files (no bundle)
      --model FILE     acoustic model (default <data root>/runs/acoustic/acoustic.bin)
      --vocoder FILE   neural vocoder (vocoder.bin); without it Griffin-Lim
      -o FILE          output (default say.wav)
      --pace X         speaking pace, > 1 slower (default 1)
      --voice FILE,... recordings of the voice to speak in (multi-speaker
                       models; zero-shot: a 10-s clip of anyone works); an
                       adapted model (tts-adapt) speaks in its own voice
                       without it
      --speaker-model FILE
                       speaker encoder for --voice (default
                       <data root>/runs/speaker/encoder_best.bin)
      --iters N        Griffin-Lim iterations (default 64)
      --cpu            run on the CPU
  voc-train [options]                train the vocoder; a checkpoint in the run
                                     folder is resumed
      --data DIR       training audio: the .wav, .flac and .mp3 files under DIR
                       (default <data root>/LibriTTS_R/train-clean-100)
      --val DIR        held-out audio (default <data root>/LibriTTS_R/dev-clean)
      --out DIR        run folder (default <data root>/runs/vocoder)
      --steps N        total steps, the length of the cosine schedule (default 300000)
      --batch N        segments per step (default 4)
      --hours H        stop after H hours with a checkpoint (one session)
      --fresh          start over even if DIR has a checkpoint
      --cpu            train on the CPU even if a GPU is available
  vocode [options] FILE              copy synthesis: the log-mel of an audio
                                     file back to audio through the vocoder
      --model FILE     vocoder (default <data root>/runs/vocoder/vocoder.bin)
      -o FILE          output (default vocode.wav)
      --threads N      CPU threads (default: one per core)
      --cpu            run on the CPU
  spk-prepare CORPUS... [options]    compute the speaker encoder's features of
                                     a corpus into a feature cache
      CORPUS           a LibriTTS-R subset (train-clean-100, dev-clean, ...)
                       or a folder of <speaker>/<chapter>/<file> audio
      --out DIR        cache folder (default <data root>/prepared/speaker/<name>);
                       a complete cache there is kept
      --threads N      worker threads (default: one per core)
  spk-train [options]                train the speaker encoder; a checkpoint in
                                     the run folder is resumed
      --data DIR,...   training caches (default prepared/speaker/train-clean-100
                       and train-clean-360 under the data root)
      --val DIR        held-out cache (default prepared/speaker/dev-clean)
      --out DIR        run folder (default <data root>/runs/speaker)
      --steps N        total steps (default 300000)
      --speakers N     speakers per batch, 10 utterances each (default 64)
      --hours H        stop after H hours with a checkpoint (one session)
      --fresh          start over even if DIR has a checkpoint
      --no-augment     train without reverberation, noise and channel EQ on
                       half of the windows (pass it on every session)
      --cpu            train on the CPU even if a GPU is available
  spk-eval [options] [CACHE...]      equal error rates of the speaker encoder on
                                     held-out caches (default dev-clean and
                                     test-clean; a name or a folder)
      --model FILE     encoder (default <data root>/runs/speaker/encoder_best.bin)
      --per-speaker N  at most N utterances of each speaker (default all)
      --embeddings F   write every utterance's embedding to F (TSV)
      --enrol K        also verify against enrolments: each speaker's first K
                       utterances averaged, tested with its other utterances
      --group G        ... averaged in groups of G (default 1)
      --cpu            run on the CPU
  spk-similarity [options] FILE FILE...
                                     cosine similarity of the first file's
                                     speaker embedding to the others'
      --model FILE     encoder (default <data root>/runs/speaker/encoder_best.bin)
      --cpu            run on the CPU
  spk-embed [options] DATASET        speaker embedding of every utterance of a
                                     prepared dataset, for multi-speaker
                                     training (DATASET/speaker_embeddings.bin)
      --cache DIR,...  speaker feature caches holding the utterances (default
                       prepared/speaker/train-clean-100, train-clean-360,
                       dev-clean and test-clean, those that exist)
      --audio DIR      compute utterances missing from the caches from the
                       audio files (DIR: the folder of the dataset's audio)
      --no-cache       use no caches: every utterance from --audio
      --model FILE     encoder (default <data root>/runs/speaker/encoder_best.bin)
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
	case "tts-say":
		code = cmd_tts_say(args[1:])
	case "bundle":
		code = cmd_bundle(args[1:])
	case "bundle-info":
		code = cmd_bundle_info(args[1:])
	case "eval":
		code = cmd_eval(args[1:])
	case "clone":
		code = cmd_clone(args[1:])
	case "train":
		code = cmd_train(args[1:])
	case "voc-train":
		code = cmd_voc_train(args[1:])
	case "vocode":
		code = cmd_vocode(args[1:])
	case "spk-prepare":
		code = cmd_spk_prepare(args[1:])
	case "spk-train":
		code = cmd_spk_train(args[1:])
	case "spk-eval":
		code = cmd_spk_eval(args[1:])
	case "spk-similarity":
		code = cmd_spk_similarity(args[1:])
	case "spk-embed":
		code = cmd_spk_embed(args[1:])
	case "tts-zero-shot":
		code = cmd_tts_zero_shot(args[1:])
	case "record":
		code = cmd_record(args[1:])
	case "tts-adapt":
		code = cmd_tts_adapt(args[1:])
	case "tts-adapt-eval":
		code = cmd_tts_adapt_eval(args[1:])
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
		fmt.eprintln("skald prepare: name a dataset: ljspeech, vctk, libritts-r SUBSET..., or user DIR SPEAKER")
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
		subsets := positional[1:]
		if len(subsets) == 1 {
			src_dir, found = data.libritts_r_dir(subsets[0], context.temp_allocator)
			if found {
				list, listed = data.list_libritts_r(src_dir)
			}
		} else {
			src_dir, found = data.libritts_r_dir("", context.temp_allocator)
			if found {
				list, listed = data.list_libritts_r_subsets(src_dir, subsets)
			}
		}
		name = fmt.tprintf("libritts-r-%s", strings.join(subsets, "+", context.temp_allocator))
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
	init_from := ""
	for i := 0; i < len(args); i += 1 {
		value := i + 1 < len(args) ? args[i + 1] : ""
		switch args[i] {
		case "--data":
			data_dir = value
			i += 1
		case "--out":
			dir = value
			i += 1
		case "--init":
			init_from = value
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
	emb, multi, eok := dataset_embeddings(data_dir)
	if !eok {
		fmt.eprintfln("skald tts-train: cannot read %s", data.embeddings_path(data_dir, context.temp_allocator))
		return 1
	}
	defer if multi {
		data.embeddings_destroy(&emb)
	}
	st: acoustic.Speaker_Table
	if multi {
		st = acoustic.speaker_table_make(&emb, &ds)
	}
	defer acoustic.speaker_table_destroy(&st)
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
		if m.cfg.speaker_dim != (multi ? emb.dim : 0) {
			fmt.eprintfln("skald tts-train: the checkpoint takes speaker embeddings of length %d, the dataset has %d", m.cfg.speaker_dim, multi ? emb.dim : 0)
			acoustic.acoustic_model_free(&m)
			return 1
		}
		if init_from != "" {
			fmt.println("--init is ignored: the run resumes from its checkpoint")
		}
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
		mcfg := acoustic.ACOUSTIC_BASE
		mcfg.speaker_dim = multi ? emb.dim : 0
		m = acoustic.acoustic_model_new(mcfg)
		if init_from != "" {
			if !acoustic.acoustic_init_from(&m, init_from) {
				fmt.eprintfln("skald tts-train: cannot start from %s (a single-speaker model of the same size)", init_from)
				acoustic.acoustic_model_free(&m)
				return 1
			}
			fmt.printfln("starting from the weights of %s", init_from)
		}
		tr, _ := acoustic.acoustic_split(&ds, cfg, context.temp_allocator, st.rows)
		fs := data.dataset_stats(&ds, tr[:])
		m.f0_mean, m.f0_std, m.energy_mean, m.energy_std = fs.f0_mean, fs.f0_std, fs.energy_mean, fs.energy_std
		ps := acoustic.acoustic_parameters(&m, context.temp_allocator)
		for p in ps {nn.adam_add_param(&opt, p)}
	}
	defer acoustic.acoustic_model_free(&m)
	if on_gpu {
		ps := acoustic.acoustic_parameters(&m, context.temp_allocator)
		gpu.to_device(ps[:])
	}
	fmt.printfln("acoustic model: %d parameters; steps %d to %d; data %s (%d utterances); run folder %s", acoustic.acoustic_parameter_count(&m), start, cfg.steps, data_dir, len(ds.utterances), dir)
	if multi {
		tr, _ := acoustic.acoustic_split(&ds, cfg, context.temp_allocator, st.rows)
		fmt.printfln("multi-speaker: %d speakers, %d training utterances with speaker embeddings (%s)", len(ds.speakers), len(tr), emb.note)
	}
	if cfg.max_seconds > 0 {
		fmt.printfln("session limit: %.2f h", cfg.max_seconds / 3600)
	}
	log, log_ok := train.run_log_open(dir, acoustic.ACOUSTIC_LOG_COLUMNS)
	if !log_ok {
		fmt.eprintfln("skald tts-train: cannot write the log in %s", dir)
		return 1
	}
	defer train.run_log_close(&log)
	r, rok := acoustic.acoustic_train(&m, &opt, &ds, cfg, &log, dir, start, st)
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

// The speaker embeddings of a prepared dataset (data.EMBEDDINGS_FILE in its
// folder), which make training multi-speaker. `found` is false without the
// file; ok is false if it exists but cannot be read.
dataset_embeddings :: proc(dir: string) -> (e: data.Embeddings, found, ok: bool) {
	path := data.embeddings_path(dir, context.temp_allocator)
	if !os.exists(path) {
		return {}, false, true
	}
	e, ok = data.embeddings_read(path)
	return e, ok, ok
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
	emb, multi, eok := dataset_embeddings(data_dir)
	if !eok {
		fmt.eprintfln("skald tts-fit-pitch: cannot read %s", data.embeddings_path(data_dir, context.temp_allocator))
		return 1
	}
	defer if multi {
		data.embeddings_destroy(&emb)
	}
	st: acoustic.Speaker_Table
	if multi {
		st = acoustic.speaker_table_make(&emb, &ds)
	}
	defer acoustic.speaker_table_destroy(&st)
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
		err, perr_ok := acoustic.acoustic_pitch_error(&m, &ds, tcfg, st)
		if !perr_ok {
			fmt.eprintln("skald tts-fit-pitch: no validation utterances (or the model and the dataset's speaker embeddings do not fit)")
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
	r, rok := acoustic.acoustic_fit_pitch(&m, &opt, &ds, tcfg, fcfg, &log, out, step, st)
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

cmd_tts_say :: proc(args: []string) -> int {
	model := train.run_file(data.data_root(context.temp_allocator), "runs/acoustic/acoustic.bin", context.temp_allocator)
	out := "say.wav"
	pace := 1.0
	iters := 64
	cpu_only := false
	voc_path := ""
	spk_model := default_speaker_model()
	voices := make([dynamic]string, context.temp_allocator)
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
		case "--vocoder":
			voc_path = value
			i += 1
		case "--voice":
			for v in strings.split(value, ",", context.temp_allocator) {append(&voices, v)}
			i += 1
		case "--speaker-model":
			spk_model = value
			i += 1
		case "--cpu":
			cpu_only = true
		case:
			append(&words, args[i])
		}
	}
	if len(words) == 0 {
		fmt.eprintln("skald tts-say: no text given")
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
		fmt.eprintln("skald tts-say: a word is not in the dictionary and there is no G2P model")
		return 1
	}
	defer text.front_result_destroy(&r)
	m, step, mok := acoustic.acoustic_load(model)
	if !mok {
		fmt.eprintfln("skald tts-say: cannot load %s", model)
		return 1
	}
	defer acoustic.acoustic_model_free(&m)
	if m.cfg.speaker_dim > 0 && m.voice == nil && len(voices) == 0 {
		fmt.eprintfln("skald tts-say: %s is a multi-speaker model; give the voice with --voice FILE (a recording of the speaker)", model)
		return 2
	}
	if m.cfg.speaker_dim == 0 && len(voices) > 0 {
		fmt.eprintfln("skald tts-say: %s is a single-speaker model; it cannot take --voice", model)
		return 2
	}
	voc: vocoder.Generator
	if voc_path != "" {
		vok: bool
		voc, _, vok = vocoder.generator_load(voc_path)
		if !vok {
			fmt.eprintfln("skald tts-say: cannot load the vocoder %s", voc_path)
			return 1
		}
	}
	defer if voc_path != "" {
		vocoder.generator_free(&voc)
	}
	on_gpu := open_gpu(cpu_only)
	defer if on_gpu {
		gpu.shutdown()
	}
	if on_gpu {
		ps := acoustic.acoustic_parameters(&m, context.temp_allocator)
		gpu.to_device(ps[:])
		if voc_path != "" {
			vp := vocoder.generator_parameters(&voc, context.temp_allocator)
			gpu.to_device(vp[:])
			vc := vocoder.generator_constants(&voc)
			gpu.to_device(vc[:])
		}
	}
	start := time.tick_now()
	voice: []f64
	if len(voices) > 0 {
		vok: bool
		voice, vok = voice_embedding(voices[:], spk_model, on_gpu)
		if !vok {
			return 1
		}
		if len(voice) != m.cfg.speaker_dim {
			fmt.eprintfln("skald tts-say: the speaker encoder %s gives embeddings of length %d, the model takes %d", spk_model, len(voice), m.cfg.speaker_dim)
			return 1
		}
	}
	syn, sok := acoustic.synthesize(&m, r.symbols, pace, voice)
	if !sok {
		fmt.eprintln("skald tts-say: nothing to say")
		return 1
	}
	defer acoustic.synthesis_destroy(&syn)
	samples := voc_path != "" ? vocoder.vocode(&voc, syn.mel) : acoustic.mel_to_audio(syn.mel, iters)
	defer delete(samples)
	a := audio.audio_make(len(samples), 1, 24000)
	defer audio.audio_destroy(&a)
	copy(a.samples, samples)
	audio.normalize_peak(&a, -1)
	if audio.wav_write(out, a, .PCM16) != .None {
		fmt.eprintfln("skald tts-say: cannot write %s", out)
		return 1
	}
	secs := f64(len(samples)) / 24000
	fmt.printfln("%s: %.2f s of audio from model %s (step %d) through %s, %.2f s to synthesise", out, secs, model, step, voc_path != "" ? voc_path : "Griffin-Lim", time.duration_seconds(time.tick_since(start)))
	fmt.println(text.symbols_to_string(r.symbols, context.temp_allocator))
	return 0
}

// The voice of the recordings `files` as one speaker embedding: the mean of
// their embeddings, scaled to length 1 (as each embedding is), from the
// speaker encoder `model` (on the GPU when `on_gpu`). Allocated with the
// temporary allocator; prints the reason when it fails.
voice_embedding :: proc(files: []string, model: string, on_gpu: bool) -> (v: []f64, ok: bool) {
	e, _, eok := speaker.encoder_load(model)
	if !eok {
		fmt.eprintfln("skald: cannot load the speaker encoder %s", model)
		return nil, false
	}
	defer speaker.encoder_free(&e)
	if on_gpu {speaker.encoder_to_device(&e)}
	mels := make([]dsp.Mel_Spectrogram, len(files), context.temp_allocator)
	for f, i in files {
		mel, mok := speaker.utterance_mel_file(f, e.cfg, context.temp_allocator)
		if !mok {
			fmt.eprintfln("skald: cannot read %s (or it is silent)", f)
			return nil, false
		}
		mels[i] = mel
	}
	emb := speaker.embed_utterances(&e, mels, allocator = context.temp_allocator)
	v = make([]f64, e.cfg.embed, context.temp_allocator)
	for row in emb {
		for x, k in row {v[k] += x}
	}
	norm := 0.0
	for x in v {norm += x * x}
	norm = math.sqrt(norm)
	if norm == 0 {
		fmt.eprintln("skald: the speaker embedding of the voice recordings is zero")
		return nil, false
	}
	for &x in v {x /= norm}
	return v, true
}

cmd_voc_train :: proc(args: []string) -> int {
	root := data.data_root(context.temp_allocator)
	train_dir := train.run_file(root, "LibriTTS_R/train-clean-100", context.temp_allocator)
	val_dir := train.run_file(root, "LibriTTS_R/dev-clean", context.temp_allocator)
	dir := train.run_file(root, "runs/vocoder", context.temp_allocator)
	cfg := vocoder.VOCODER_TRAIN_DEFAULT
	fresh, cpu_only := false, false
	for i := 0; i < len(args); i += 1 {
		value := i + 1 < len(args) ? args[i + 1] : ""
		switch args[i] {
		case "--data":
			train_dir = value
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
		case "--batch":
			cfg.batch, _ = strconv.parse_int(value)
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
			fmt.eprintfln("skald voc-train: unknown option %q", args[i])
			return 2
		}
	}
	if cfg.steps <= 0 || cfg.batch <= 0 {
		fmt.eprintln("skald voc-train: --steps and --batch must be positive")
		return 2
	}
	files, fok := data.audio_files(train_dir)
	if !fok {
		fmt.eprintfln("skald voc-train: no training audio in %s (LibriTTS-R layout, see README)", train_dir)
		return 1
	}
	defer data.audio_files_destroy(&files)
	val_files, vok := data.audio_files(val_dir)
	if !vok {
		fmt.eprintfln("skald voc-train: no validation audio in %s", val_dir)
		return 1
	}
	defer data.audio_files_destroy(&val_files)
	if !train.make_run_dir(dir) {
		fmt.eprintfln("skald voc-train: cannot create %s", dir)
		return 1
	}
	on_gpu := open_gpu(cpu_only)
	defer if on_gpu {
		gpu.shutdown()
	}
	ckpt_g := train.run_file(dir, "checkpoint_gen.bin", context.temp_allocator)
	ckpt_d := train.run_file(dir, "checkpoint_disc.bin", context.temp_allocator)
	v: vocoder.Vocoder
	start := 0
	if !fresh && (os.exists(ckpt_g) || os.exists(ckpt_d)) {
		ok: bool
		v, start, ok = vocoder.vocoder_checkpoint_load(ckpt_g, ckpt_d, lr = cfg.learning_rate)
		if !ok {
			fmt.eprintfln("skald voc-train: cannot read the checkpoint %s and %s, or their steps differ (use --fresh to start over)", ckpt_g, ckpt_d)
			return 1
		}
		fmt.printfln("resuming %s at step %d", dir, start)
	} else {
		rand.reset(cfg.seed)
		v = vocoder.vocoder_new(lr = cfg.learning_rate)
	}
	defer vocoder.vocoder_free(&v)
	if on_gpu {
		vocoder.vocoder_to_device(&v)
	}
	gp := vocoder.generator_parameters(&v.gen, context.temp_allocator)
	dp := vocoder.discriminator_parameters(&v.disc, context.temp_allocator)
	fmt.printfln(
		"vocoder: generator %d, discriminators %d parameters; steps %d to %d, batch %d; %d training files in %s, %d held-out files in %s; run folder %s",
		vocoder.parameter_count(gp[:]),
		vocoder.parameter_count(dp[:]),
		start,
		cfg.steps,
		cfg.batch,
		len(files.paths),
		train_dir,
		len(val_files.paths),
		val_dir,
		dir,
	)
	if cfg.max_seconds > 0 {
		fmt.printfln("session limit: %.2f h", cfg.max_seconds / 3600)
	}
	log, log_ok := train.run_log_open(dir, vocoder.VOCODER_LOG_COLUMNS)
	if !log_ok {
		fmt.eprintfln("skald voc-train: cannot write the log in %s", dir)
		return 1
	}
	defer train.run_log_close(&log)
	r, rok := vocoder.vocoder_train(&v, files.paths, val_files.paths, cfg, &log, dir, start)
	if !rok {
		fmt.eprintln("skald voc-train: training failed (reading audio or writing a checkpoint)")
		return 1
	}
	if r.stopped {
		fmt.printfln("session limit reached at step %d; run the same command again to continue", r.step)
	} else {
		fmt.printfln("done at step %d", r.step)
	}
	return 0
}

cmd_vocode :: proc(args: []string) -> int {
	model := train.run_file(data.data_root(context.temp_allocator), "runs/vocoder/vocoder.bin", context.temp_allocator)
	out := "vocode.wav"
	input := ""
	cpu_only := false
	for i := 0; i < len(args); i += 1 {
		value := i + 1 < len(args) ? args[i + 1] : ""
		switch args[i] {
		case "--model":
			model = value
			i += 1
		case "-o":
			out = value
			i += 1
		case "--threads":
			util.parallel_max_threads, _ = strconv.parse_int(value)
			i += 1
		case "--cpu":
			cpu_only = true
		case:
			if input != "" {
				fmt.eprintfln("skald vocode: one input file only (%q)", args[i])
				return 2
			}
			input = args[i]
		}
	}
	if input == "" {
		fmt.eprintln("skald vocode: no input file given")
		return 2
	}
	g, step, ok := vocoder.generator_load(model)
	if !ok {
		fmt.eprintfln("skald vocode: cannot load %s", model)
		return 1
	}
	defer vocoder.generator_free(&g)
	x, xok := data.load_mono(input, g.cfg.sample_rate)
	if !xok {
		fmt.eprintfln("skald vocode: cannot read %s", input)
		return 1
	}
	defer delete(x)
	on_gpu := open_gpu(cpu_only)
	defer if on_gpu {
		gpu.shutdown()
	}
	if on_gpu {
		vp := vocoder.generator_parameters(&g, context.temp_allocator)
		gpu.to_device(vp[:])
		vc := vocoder.generator_constants(&g)
		gpu.to_device(vc[:])
	}
	mel := vocoder.log_mel_of(x, g.cfg)
	defer dsp.mel_spectrogram_destroy(&mel)
	start := time.tick_now()
	y := vocoder.vocode(&g, mel)
	secs := time.duration_seconds(time.tick_since(start))
	defer delete(y)
	a := audio.audio_make(len(y), 1, g.cfg.sample_rate)
	defer audio.audio_destroy(&a)
	copy(a.samples, y)
	if audio.wav_write(out, a, .PCM16) != .None {
		fmt.eprintfln("skald vocode: cannot write %s", out)
		return 1
	}
	dur := f64(len(y)) / f64(g.cfg.sample_rate)
	where_ := on_gpu ? "GPU" : fmt.tprintf("CPU, %d threads", util.parallel_thread_count())
	fmt.printfln("%s: %.2f s of audio from %s through %s (step %d) in %.3f s (%s), real-time factor %.3f", out, dur, input, model, step, secs, where_, secs / max(dur, 1e-9))
	return 0
}

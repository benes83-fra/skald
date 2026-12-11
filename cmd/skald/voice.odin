package main

import gpu "../../wotan/wotan/gpu"
import skald "../../skald"
import acoustic "../../skald/acoustic"
import audio "../../skald/audio"
import data "../../skald/data"
import infer "../../skald/infer"
import train "../../skald/train"
import "core:fmt"
import "core:math"
import "core:os"
import "core:path/filepath"
import "core:strconv"
import "core:strings"
import "core:time"

// The user-facing commands: voice bundles (bundle, bundle-info, clone), speech
// from a bundle (say) and training under one name (train).

// What the stock models were trained on, written into a bundle when no
// --licence is given.
STOCK_LICENCES :: []string {
	"acoustic model: LibriTTS-R (CC BY 4.0), started from a model trained on LJSpeech (public domain)",
	"vocoder: LibriTTS-R (CC BY 4.0)",
	"G2P model and dictionary: CMUdict (BSD 2-clause)",
}

Bundle_Options :: struct {
	model, vocoder, g2p, lexicon: string,
	name:                         string,
	precision:                    infer.Precision,
	licences:                     [dynamic]string,
}

bundle_options_default :: proc() -> Bundle_Options {
	root := data.data_root(context.temp_allocator)
	lex, _ := data.cmudict_path(context.temp_allocator)
	return Bundle_Options {
		model = train.run_file(root, "runs/acoustic_multi/acoustic.bin", context.temp_allocator),
		vocoder = train.run_file(root, "runs/vocoder/vocoder.bin", context.temp_allocator),
		g2p = default_model(),
		lexicon = lex,
		precision = .F32,
		licences = make([dynamic]string, context.temp_allocator),
	}
}

// Parses an option shared by bundle and clone; false if `args[i^]` is not one.
bundle_option :: proc(o: ^Bundle_Options, args: []string, i: ^int) -> (matched, ok: bool) {
	value := i^ + 1 < len(args) ? args[i^ + 1] : ""
	switch args[i^] {
	case "--model":
		o.model = value
	case "--vocoder":
		o.vocoder = value
	case "--g2p":
		o.g2p = value
	case "--lexicon":
		o.lexicon = value
	case "--name":
		o.name = value
	case "--licence":
		append(&o.licences, value)
	case "--precision":
		switch value {
		case "f32":
			o.precision = .F32
		case "f64":
			o.precision = .F64
		case:
			fmt.eprintfln("skald: --precision is f32 or f64, not %q", value)
			return true, false
		}
	case:
		return false, true
	}
	i^ += 1
	return true, true
}

// Assembles and writes a bundle; `kind` describes the voice (adapted,
// zero-shot, single-speaker). Prints the result.
write_bundle :: proc(o: ^Bundle_Options, out: string, speaker: []f64, kind: string, extra: []infer.Info_Field = nil) -> int {
	now := time.now()
	y, mon, d := time.date(now)
	info := make([dynamic]infer.Info_Field, context.temp_allocator)
	append(&info, infer.Info_Field{"name", o.name})
	append(&info, infer.Info_Field{"voice", kind})
	append(&info, infer.Info_Field{"created", fmt.tprintf("%04d-%02d-%02d", y, int(mon), d)})
	append(&info, infer.Info_Field{"skald", skald.VERSION})
	for f in extra {append(&info, f)}
	licences := len(o.licences) > 0 ? o.licences[:] : STOCK_LICENCES
	for l in licences {append(&info, infer.Info_Field{"licence", l})}
	parts := infer.Voice_Parts {
		acoustic_path = o.model,
		vocoder_path  = o.vocoder,
		g2p_path      = o.g2p,
		lexicon_path  = o.lexicon,
		speaker       = speaker,
		info          = info[:],
		precision     = o.precision,
	}
	v, err := infer.voice_assemble(parts)
	if err != .None {
		what := ""
		#partial switch err {
		case .Acoustic:
			what = o.model
		case .Vocoder:
			what = o.vocoder
		case .G2P:
			what = o.g2p
		case .Lexicon:
			what = o.lexicon
		}
		fmt.eprintfln("skald: %s%s%s", infer.BUNDLE_ERROR_TEXT[err], what != "" ? ": " : "", what)
		return 1
	}
	defer infer.voice_free(&v)
	if serr := infer.voice_save(&v, out); serr != .None {
		fmt.eprintfln("skald: cannot write %s", out)
		return 1
	}
	size: i64
	if fi, serr := os.stat(out, context.temp_allocator); serr == nil {size = fi.size}
	fmt.printfln("%s: voice %q (%s, %s weights), %.1f MB", out, o.name, kind, infer.PRECISION_NAMES[o.precision], f64(size) / 1e6)
	return 0
}

cmd_bundle :: proc(args: []string) -> int {
	o := bundle_options_default()
	out := ""
	spk_model := default_speaker_model()
	voices := make([dynamic]string, context.temp_allocator)
	for i := 0; i < len(args); i += 1 {
		matched, ok := bundle_option(&o, args, &i)
		if !ok {return 2}
		if matched {continue}
		value := i + 1 < len(args) ? args[i + 1] : ""
		switch args[i] {
		case "-o":
			out = value
			i += 1
		case "--voice":
			for v in strings.split(value, ",", context.temp_allocator) {append(&voices, v)}
			i += 1
		case "--speaker-model":
			spk_model = value
			i += 1
		case:
			fmt.eprintfln("skald bundle: unexpected argument %q", args[i])
			return 2
		}
	}
	if out == "" {
		fmt.eprintln("skald bundle: give the output file with -o FILE.skald")
		return 2
	}
	if o.name == "" {o.name = filepath.stem(out)}
	info, iok := acoustic.acoustic_file_info(o.model)
	if !iok {
		fmt.eprintfln("skald bundle: cannot load the acoustic model %s", o.model)
		return 1
	}
	kind := "single-speaker"
	speaker: []f64
	extra := make([dynamic]infer.Info_Field, context.temp_allocator)
	if info.cfg.speaker_dim > 0 {
		kind = info.voice ? "adapted" : "zero-shot"
		if !info.voice && len(voices) == 0 {
			fmt.eprintfln("skald bundle: %s is a multi-speaker model; give recordings of the voice with --voice FILE,...", o.model)
			return 2
		}
	} else if len(voices) > 0 {
		fmt.eprintfln("skald bundle: %s is a single-speaker model; it cannot take --voice", o.model)
		return 2
	}
	if len(voices) > 0 {
		ok: bool
		speaker, ok = voice_embedding(voices[:], spk_model, false)
		if !ok {return 1}
		append(&extra, infer.Info_Field{"reference_seconds", fmt.tprintf("%.1f", recordings_seconds(voices[:]))})
	}
	return write_bundle(&o, out, speaker, kind, extra[:])
}

// The total length of audio files (0 for files that can't be read).
recordings_seconds :: proc(files: []string) -> f64 {
	total := 0.0
	for f in files {
		x, rate, ok := record_load(f)
		if ok {total += f64(len(x)) / f64(rate)}
	}
	return total
}

cmd_bundle_info :: proc(args: []string) -> int {
	if len(args) != 1 {
		fmt.eprintln("skald bundle-info: give one bundle file")
		return 2
	}
	s, err := infer.bundle_summary(args[0])
	if err != .None {
		fmt.eprintfln("skald bundle-info: %s: %s", args[0], infer.BUNDLE_ERROR_TEXT[err])
		return 1
	}
	fmt.printfln("%s: skald voice bundle, %.1f MB, checksum OK", args[0], f64(s.bytes) / 1e6)
	for f in s.info {fmt.printfln("  %-18s %s", f.key, f.value)}
	fmt.println("  sections:")
	for sec, i in s.sections {fmt.printfln("    %-10s %10.1f MB", sec.name, f64(s.sizes[i]) / 1e6)}
	return 0
}

cmd_say :: proc(args: []string) -> int {
	voice_path := ""
	out := "say.wav"
	pace := 1.0
	use_gpu := false
	text_file := ""
	words := make([dynamic]string, context.temp_allocator)
	for i := 0; i < len(args); i += 1 {
		value := i + 1 < len(args) ? args[i + 1] : ""
		switch args[i] {
		case "--voice":
			voice_path = value
			i += 1
		case "-o":
			out = value
			i += 1
		case "--pace":
			p, ok := strconv.parse_f64(value)
			if !ok || p <= 0 {
				fmt.eprintfln("skald say: --pace takes a positive number, not %q", value)
				return 2
			}
			pace = p
			i += 1
		case "--text":
			text_file = value
			i += 1
		case "--gpu":
			use_gpu = true
		case:
			if strings.has_prefix(args[i], "--") {
				fmt.eprintfln("skald say: unknown option %q", args[i])
				return 2
			}
			append(&words, args[i])
		}
	}
	if voice_path == "" {
		fmt.eprintln("skald say: give the voice with --voice FILE.skald (make one with skald clone or skald bundle)")
		return 2
	}
	input := strings.join(words[:], " ", context.temp_allocator)
	if text_file != "" {
		b, err := os.read_entire_file(text_file, context.temp_allocator)
		if err != nil {
			fmt.eprintfln("skald say: cannot read %s", text_file)
			return 1
		}
		input = strings.concatenate({input, " ", string(b)}, context.temp_allocator)
	}
	if strings.trim_space(input) == "" {
		fmt.eprintln("skald say: no text given")
		return 2
	}
	load_start := time.tick_now()
	v, err := infer.voice_load(voice_path)
	if err != .None {
		fmt.eprintfln("skald say: %s: %s", voice_path, infer.BUNDLE_ERROR_TEXT[err])
		return 1
	}
	defer infer.voice_free(&v)
	load_seconds := time.duration_seconds(time.tick_since(load_start))
	on_gpu := false
	if use_gpu {
		on_gpu = open_gpu(false)
		if on_gpu {infer.voice_to_device(&v)}
	} else {
		fmt.println("device: CPU")
	}
	defer if on_gpu {gpu.shutdown()}
	sp, ok := infer.speak(&v, input, pace)
	if !ok {
		fmt.eprintln("skald say: nothing to say (or a word cannot be pronounced)")
		return 1
	}
	defer infer.speech_destroy(&sp)
	a := audio.audio_make(len(sp.samples), 1, sp.rate)
	defer audio.audio_destroy(&a)
	copy(a.samples, sp.samples)
	audio.normalize_peak(&a, -1)
	if audio.wav_write(out, a, .PCM16) != .None {
		fmt.eprintfln("skald say: cannot write %s", out)
		return 1
	}
	secs := f64(len(sp.samples)) / f64(sp.rate)
	fmt.printfln("%s: %.2f s of audio in the voice %q, %d sentence(s)", out, secs, infer.voice_info(&v, "name"), sp.sentences)
	fmt.printfln("synthesis %.2f s, real-time factor %.3f (bundle load %.2f s)", sp.seconds, infer.speech_rtf(sp), load_seconds)
	return 0
}

cmd_train :: proc(args: []string) -> int {
	if len(args) == 0 {
		fmt.eprintln("skald train: name the model to train: acoustic, vocoder, speaker or g2p")
		return 2
	}
	switch args[0] {
	case "acoustic":
		return cmd_tts_train(args[1:])
	case "vocoder":
		return cmd_voc_train(args[1:])
	case "speaker":
		return cmd_spk_train(args[1:])
	case "g2p":
		return cmd_g2p_train(args[1:])
	}
	fmt.eprintfln("skald train: unknown model %q (acoustic, vocoder, speaker or g2p)", args[0])
	return 2
}

// Clones the voice of a recording folder (skald record) into a bundle:
// prepares the recordings, computes their speaker embeddings, adapts the
// multi-speaker model to them (tts-adapt, every recording not used for
// validation trains) and bundles the adapted model.
cmd_clone :: proc(args: []string) -> int {
	o := bundle_options_default()
	out, work := "", ""
	spk_model := default_speaker_model()
	mode := "decoder"
	steps, lr, dev := "", "", "10"
	cpu_only := false
	dir := ""
	for i := 0; i < len(args); i += 1 {
		matched, ok := bundle_option(&o, args, &i)
		if !ok {return 2}
		if matched {continue}
		value := i + 1 < len(args) ? args[i + 1] : ""
		switch args[i] {
		case "-o":
			out = value
			i += 1
		case "--work":
			work = value
			i += 1
		case "--speaker-model":
			spk_model = value
			i += 1
		case "--mode":
			mode = value
			i += 1
		case "--steps":
			steps = value
			i += 1
		case "--lr":
			lr = value
			i += 1
		case "--dev":
			dev = value
			i += 1
		case "--cpu":
			cpu_only = true
		case:
			if strings.has_prefix(args[i], "--") || dir != "" {
				fmt.eprintfln("skald clone: unexpected argument %q", args[i])
				return 2
			}
			dir = args[i]
		}
	}
	if dir == "" || !os.is_dir(dir) {
		fmt.eprintln("skald clone: give the folder of the recordings (skald record DIR)")
		return 2
	}
	if _, mok := adapt_mode_parse(mode); !mok {
		fmt.eprintfln("skald clone: unknown mode %q (embedding, cln or decoder)", mode)
		return 2
	}
	if o.name == "" {
		abs, _ := filepath.abs(dir, context.temp_allocator)
		o.name = filepath.base(abs)
	}
	for c in o.name {
		if !(c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' || c == '_' || c == '-') {
			fmt.eprintfln("skald clone: the name %q may only use letters, digits, - and _ (give one with --name)", o.name)
			return 2
		}
	}
	if out == "" {out = fmt.tprintf("%s%s", o.name, infer.BUNDLE_EXTENSION)}
	if work == "" {
		work = train.run_file(data.data_root(context.temp_allocator), fmt.tprintf("runs/clone/%s", o.name), context.temp_allocator)
	}
	prepared := train.run_file(work, "prepared", context.temp_allocator)
	adapted := train.run_file(work, "adapt", context.temp_allocator)

	fmt.printfln("== 1/4 preparing the recordings in %s", dir)
	if code := cmd_prepare({"user", dir, o.name, "--out", prepared, "--model", o.g2p}); code != 0 {return code}
	fmt.println("== 2/4 speaker embeddings")
	embed_args := make([dynamic]string, context.temp_allocator)
	append(&embed_args, prepared, "--no-cache", "--audio", dir, "--model", spk_model)
	if cpu_only {append(&embed_args, "--cpu")}
	if code := cmd_spk_embed(embed_args[:]); code != 0 {return code}
	fmt.printfln("== 3/4 adapting %s (mode %s)", o.model, mode)
	adapt_args := make([dynamic]string, context.temp_allocator)
	append(&adapt_args, o.name, "--model", o.model, "--data", prepared, "--out", adapted, "--mode", mode, "--test", "0", "--dev", dev, "--minutes", "all")
	if steps != "" {append(&adapt_args, "--steps", steps)}
	if lr != "" {append(&adapt_args, "--lr", lr)}
	if cpu_only {append(&adapt_args, "--cpu")}
	if code := cmd_tts_adapt(adapt_args[:]); code != 0 {return code}

	fmt.printfln("== 4/4 bundling into %s", out)
	emb, eok := data.embeddings_read(data.embeddings_path(prepared, context.temp_allocator))
	if !eok || len(emb.ids) == 0 {
		fmt.eprintfln("skald clone: cannot read the speaker embeddings of %s", prepared)
		return 1
	}
	defer data.embeddings_destroy(&emb)
	speaker := make([]f64, emb.dim, context.temp_allocator)
	for r in 0 ..< len(emb.ids) {
		for x, k in data.embedding_row(&emb, r) {speaker[k] += f64(x)}
	}
	norm := 0.0
	for x in speaker {norm += x * x}
	norm = math.sqrt(norm)
	if norm == 0 {
		fmt.eprintln("skald clone: the speaker embedding of the recordings is zero")
		return 1
	}
	for &x in speaker {x /= norm}
	o.model = train.run_file(adapted, "acoustic.bin", context.temp_allocator)
	ds, dok := data.dataset_open(prepared)
	seconds := 0.0
	if dok {
		for u in ds.utterances {seconds += f64(u.frames) * 256.0 / 24000.0}
		data.dataset_close(&ds)
	}
	if len(o.licences) == 0 {
		for l in STOCK_LICENCES {append(&o.licences, l)}
		append(&o.licences, fmt.tprintf("voice: recordings of %s", o.name))
	}
	extra := []infer.Info_Field{{"adaptation", mode}, {"recorded_seconds", fmt.tprintf("%.1f", seconds)}}
	return write_bundle(&o, out, speaker, "adapted", extra)
}

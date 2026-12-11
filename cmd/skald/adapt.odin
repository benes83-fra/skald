package main

import gpu "../../wotan/wotan/gpu"
import nn "../../wotan/wotan/nn"
import t "../../wotan/wotan/tensor"
import acoustic "../../skald/acoustic"
import audio "../../skald/audio"
import data "../../skald/data"
import dsp "../../skald/dsp"
import speaker "../../skald/speaker"
import train "../../skald/train"
import vocoder "../../skald/vocoder"
import "core:fmt"
import "core:math"
import "core:os"
import "core:path/filepath"
import "core:strconv"
import "core:strings"

// Held-out and dev utterances per speaker, the defaults of tts-adapt and
// tts-adapt-eval (both must use the same split).
ADAPT_TEST_SENTENCES :: 20
ADAPT_DEV_SENTENCES :: 10

adapt_mode_parse :: proc(s: string) -> (mode: acoustic.Adapt_Mode, ok: bool) {
	for name, m in acoustic.ADAPT_MODE_NAMES {
		if name == s {return m, true}
	}
	return {}, false
}

// Adapts a multi-speaker acoustic model to one speaker of a prepared dataset
// (cloning by adaptation): the speaker's utterances are split by
// acoustic.adapt_split into held-out test sentences, dev sentences and
// --minutes of training audio; the model gets the speaker's mean embedding as
// its voice and trains the parameters of --mode.
cmd_tts_adapt :: proc(args: []string) -> int {
	root := data.data_root(context.temp_allocator)
	model := train.run_file(root, "runs/acoustic_multi/acoustic.bin", context.temp_allocator)
	data_dir := train.run_file(root, "prepared/vctk", context.temp_allocator)
	out := ""
	mode := acoustic.Adapt_Mode.Cond_Norm
	minutes := 10.0
	n_test, n_dev := ADAPT_TEST_SENTENCES, ADAPT_DEV_SENTENCES
	steps, lr, hours := -1, -1.0, 0.0
	cpu_only := false
	spk := ""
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
			out = value
			i += 1
		case "--mode":
			ok: bool
			mode, ok = adapt_mode_parse(value)
			if !ok {
				fmt.eprintfln("skald tts-adapt: unknown mode %q (embedding, cln or decoder)", value)
				return 2
			}
			i += 1
		case "--minutes":
			if value == "all" {
				minutes = math.INF_F64
			} else {
				minutes, _ = strconv.parse_f64(value)
			}
			i += 1
		case "--test":
			n_test, _ = strconv.parse_int(value)
			i += 1
		case "--dev":
			n_dev, _ = strconv.parse_int(value)
			i += 1
		case "--steps":
			steps, _ = strconv.parse_int(value)
			i += 1
		case "--lr":
			lr, _ = strconv.parse_f64(value)
			i += 1
		case "--hours":
			hours, _ = strconv.parse_f64(value)
			i += 1
		case "--cpu":
			cpu_only = true
		case:
			if strings.has_prefix(args[i], "--") || spk != "" {
				fmt.eprintfln("skald tts-adapt: unexpected argument %q", args[i])
				return 2
			}
			spk = args[i]
		}
	}
	if spk == "" {
		fmt.eprintln("skald tts-adapt: name the speaker to adapt to")
		return 2
	}
	if minutes <= 0 || n_test < 0 || n_dev < 1 {
		fmt.eprintln("skald tts-adapt: --minutes must be positive, --test at least 0 and --dev at least 1")
		return 2
	}
	cfg := acoustic.adapt_default(mode)
	if steps > 0 {cfg.steps = steps}
	if lr > 0 {cfg.learning_rate = lr}
	cfg.max_seconds = 3600 * hours
	if out == "" {
		out = train.run_file(root, fmt.tprintf("runs/adapt/%s_%s", spk, acoustic.ADAPT_MODE_NAMES[mode]), context.temp_allocator)
	}

	ds, dok := data.dataset_open(data_dir)
	if !dok {
		fmt.eprintfln("skald tts-adapt: no prepared dataset in %s (skald prepare vctk)", data_dir)
		return 1
	}
	defer data.dataset_close(&ds)
	emb, found, eok := dataset_embeddings(data_dir)
	if !found || !eok {
		fmt.eprintfln("skald tts-adapt: no speaker embeddings in %s (skald spk-embed %s --audio DIR)", data.embeddings_path(data_dir, context.temp_allocator), data_dir)
		return 1
	}
	defer data.embeddings_destroy(&emb)
	tr, dev, test, sok := acoustic.adapt_split(&ds, spk, n_test, n_dev, minutes, context.temp_allocator)
	if !sok {
		fmt.eprintfln("skald tts-adapt: speaker %q has fewer than %d usable utterances in %s", spk, n_test + n_dev + 1, data_dir)
		return 1
	}
	seconds := 0.0
	for i in tr {seconds += f64(ds.utterances[i].frames) * acoustic.HOP_SECONDS}
	if seconds < 60 * minutes && minutes < math.INF_F64 {
		fmt.printfln("note: %s has only %.1f minutes left for training (asked for %.1f)", spk, seconds / 60, minutes)
	}

	// the voice: the mean embedding of the training utterances, length 1
	rows := data.embedding_rows(&emb, &ds, context.temp_allocator)
	voice := make([]f64, emb.dim, context.temp_allocator)
	for i in tr {
		if rows[i] < 0 {
			fmt.eprintfln("skald tts-adapt: %s has no speaker embedding (run spk-embed again)", ds.utterances[i].id)
			return 1
		}
		for v, k in data.embedding_row(&emb, rows[i]) {voice[k] += f64(v)}
	}
	norm := 0.0
	for v in voice {norm += v * v}
	for &v in voice {v /= math.sqrt(norm)}

	m, base_step, mok := acoustic.acoustic_load(model)
	if !mok {
		fmt.eprintfln("skald tts-adapt: cannot load %s", model)
		return 1
	}
	defer acoustic.acoustic_model_free(&m)
	if m.cfg.speaker_dim != emb.dim || m.voice != nil {
		fmt.eprintfln("skald tts-adapt: %s is not a multi-speaker base model for embeddings of length %d", model, emb.dim)
		return 1
	}
	acoustic.acoustic_set_voice(&m, voice)
	opt := nn.adam_new(cfg.learning_rate, 0.9, 0.98, 1e-9)
	defer nn.adam_free(&opt)
	acoustic.acoustic_adapt_setup(&m, &opt, mode)
	trained := 0
	for p in opt.parameters {trained += t.tensor_numel(p)}

	if !train.make_run_dir(out) {
		fmt.eprintfln("skald tts-adapt: cannot create %s", out)
		return 1
	}
	out_model := train.run_file(out, "acoustic.bin", context.temp_allocator)
	for name in ([]string{"acoustic.bin", "log.csv"}) {
		p := train.run_file(out, name, context.temp_allocator)
		if os.exists(p) && os.remove(p) != nil {
			fmt.eprintfln("skald tts-adapt: cannot replace %s", p)
			return 1
		}
	}
	split := strings.builder_make(context.temp_allocator)
	strings.write_string(&split, "set\tid\tseconds\n")
	sets := [3]struct {
		name: string,
		idx:  []int,
	}{{"train", tr}, {"dev", dev}, {"test", test}}
	for s in sets {
		for i in s.idx {
			fmt.sbprintf(&split, "%s\t%s\t%.2f\n", s.name, ds.utterances[i].id, f64(ds.utterances[i].frames) * acoustic.HOP_SECONDS)
		}
	}
	if os.write_entire_file(train.run_file(out, "split.tsv", context.temp_allocator), split.buf[:]) != nil {
		fmt.eprintfln("skald tts-adapt: cannot write the split into %s", out)
		return 1
	}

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
	fmt.printfln(
		"adapting %s (step %d) to %s: mode %s (%d parameters), %d training utterances (%.1f min), %d dev, %d held out; %d steps at lr %g; output %s",
		model,
		base_step,
		spk,
		acoustic.ADAPT_MODE_NAMES[mode],
		trained,
		len(tr),
		seconds / 60,
		len(dev),
		len(test),
		cfg.steps,
		cfg.learning_rate,
		out,
	)
	log, log_ok := train.run_log_open(out, acoustic.ADAPT_LOG_COLUMNS)
	if !log_ok {
		fmt.eprintfln("skald tts-adapt: cannot write the log in %s", out)
		return 1
	}
	defer train.run_log_close(&log)
	r, rok := acoustic.acoustic_adapt(&m, &opt, &ds, tr, dev, cfg, &log, out, out_model)
	if !rok {
		fmt.eprintln("skald tts-adapt: adaptation failed (reading a batch or writing the model)")
		return 1
	}
	fmt.printfln(
		"%d steps in %.0f s (%.3f s per step, validation excluded)%s; dev mel L1 %.4f before, best %.4f at step %d, saved to %s",
		r.steps,
		r.seconds,
		r.seconds / f64(max(r.steps, 1)),
		r.stopped ? " (time limit)" : "",
		r.start_dev_mel,
		r.best_dev_mel,
		r.best_step,
		out_model,
	)
	return 0
}

// Evaluates cloning by adaptation against zero-shot on held-out sentences.
// For each speaker the split of tts-adapt (acoustic.adapt_split) gives the
// held-out test sentences and the training utterances; the zero-shot system
// is the base model conditioned on a 10-s reference clip cut from the
// training utterances, the adapted systems are the models of tts-adapt found
// in <runs>/<speaker>_<mode>/acoustic.bin. Every system synthesises the test
// sentences (through the vocoder); the S8 encoder scores them and the
// recordings against every speaker's enrolment (the mean embedding of its
// training utterances), and MCD-DTW compares them with the recordings.
cmd_tts_adapt_eval :: proc(args: []string) -> int {
	root := data.data_root(context.temp_allocator)
	base := train.run_file(root, "runs/acoustic_multi/acoustic.bin", context.temp_allocator)
	voc_path := train.run_file(root, "runs/vocoder/vocoder.bin", context.temp_allocator)
	data_dir := train.run_file(root, "prepared/vctk", context.temp_allocator)
	audio_dir, _ := data.vctk_dir(context.temp_allocator)
	runs := train.run_file(root, "runs/adapt", context.temp_allocator)
	spk_model := default_speaker_model()
	out := ""
	minutes := 10.0
	ref_seconds, enrol_seconds := 10.0, 60.0
	n_test, n_dev := ADAPT_TEST_SENTENCES, ADAPT_DEV_SENTENCES
	cpu_only := false
	speakers := make([dynamic]string, context.temp_allocator)
	modes := make([dynamic]acoustic.Adapt_Mode, context.temp_allocator)
	for i := 0; i < len(args); i += 1 {
		value := i + 1 < len(args) ? args[i + 1] : ""
		switch args[i] {
		case "--base":
			base = value
			i += 1
		case "--vocoder":
			voc_path = value
			i += 1
		case "--data":
			data_dir = value
			i += 1
		case "--audio":
			audio_dir = value
			i += 1
		case "--runs":
			runs = value
			i += 1
		case "--speaker-model":
			spk_model = value
			i += 1
		case "--out":
			out = value
			i += 1
		case "--minutes":
			minutes, _ = strconv.parse_f64(value)
			i += 1
		case "--test":
			n_test, _ = strconv.parse_int(value)
			i += 1
		case "--dev":
			n_dev, _ = strconv.parse_int(value)
			i += 1
		case "--modes":
			for s in strings.split(value, ",", context.temp_allocator) {
				md, ok := adapt_mode_parse(s)
				if !ok {
					fmt.eprintfln("skald tts-adapt-eval: unknown mode %q (embedding, cln or decoder)", s)
					return 2
				}
				append(&modes, md)
			}
			i += 1
		case "--cpu":
			cpu_only = true
		case:
			if strings.has_prefix(args[i], "--") {
				fmt.eprintfln("skald tts-adapt-eval: unknown option %q", args[i])
				return 2
			}
			append(&speakers, args[i])
		}
	}
	if len(speakers) < 2 || n_test < 1 {
		fmt.eprintln("skald tts-adapt-eval: name at least two speakers (they score against each other) and keep --test at least 1")
		return 2
	}
	if len(modes) == 0 {
		for md in acoustic.Adapt_Mode {append(&modes, md)}
	}
	if out == "" {
		out = train.run_file(runs, "eval", context.temp_allocator)
	}
	ds, dok := data.dataset_open(data_dir)
	if !dok {
		fmt.eprintfln("skald tts-adapt-eval: no prepared dataset in %s", data_dir)
		return 1
	}
	defer data.dataset_close(&ds)
	rate := data.settings_int(ds.settings, "sample_rate")

	// systems: zero-shot, then the adapted modes; one model each per speaker
	System :: struct {
		name:  string,
		mode:  acoustic.Adapt_Mode,
		zero:  bool,
	}
	systems := make([dynamic]System, context.temp_allocator)
	append(&systems, System{name = "zero-shot", zero = true})
	for md in modes {append(&systems, System{name = acoustic.ADAPT_MODE_NAMES[md], mode = md})}
	for s in speakers {
		for sys in systems[1:] {
			p := train.run_file(runs, fmt.tprintf("%s_%s/acoustic.bin", s, sys.name), context.temp_allocator)
			if !os.exists(p) {
				fmt.eprintfln("skald tts-adapt-eval: no adapted model %s (skald tts-adapt %s --mode %s)", p, s, sys.name)
				return 1
			}
		}
	}
	base_m, base_step, bok := acoustic.acoustic_load(base)
	if !bok || base_m.cfg.speaker_dim <= 0 {
		fmt.eprintfln("skald tts-adapt-eval: cannot load the multi-speaker model %s", base)
		return 1
	}
	defer acoustic.acoustic_model_free(&base_m)
	voc, _, vok := vocoder.generator_load(voc_path)
	if !vok {
		fmt.eprintfln("skald tts-adapt-eval: cannot load the vocoder %s", voc_path)
		return 1
	}
	defer vocoder.generator_free(&voc)
	enc, _, eok := speaker.encoder_load(spk_model)
	if !eok || enc.cfg.embed != base_m.cfg.speaker_dim {
		fmt.eprintfln("skald tts-adapt-eval: cannot load the speaker encoder %s (or its embeddings do not fit the model)", spk_model)
		return 1
	}
	defer speaker.encoder_free(&enc)
	for sys in systems {
		dir := train.run_file(out, sys.name, context.temp_allocator)
		if !train.make_run_dir(dir) {
			fmt.eprintfln("skald tts-adapt-eval: cannot create %s", dir)
			return 1
		}
	}
	if !train.make_run_dir(train.run_file(out, "real", context.temp_allocator)) {
		fmt.eprintfln("skald tts-adapt-eval: cannot create %s", out)
		return 1
	}
	on_gpu := open_gpu(cpu_only)
	defer if on_gpu {
		gpu.shutdown()
	}
	if on_gpu {
		ps := acoustic.acoustic_parameters(&base_m, context.temp_allocator)
		gpu.to_device(ps[:])
		vp := vocoder.generator_parameters(&voc, context.temp_allocator)
		gpu.to_device(vp[:])
		vc := vocoder.generator_constants(&voc)
		gpu.to_device(vc[:])
		speaker.encoder_to_device(&enc)
	}
	fmt.printfln("adaptation benchmark: %d speakers of %s, %d held-out sentences each; systems: zero-shot (%s, step %d, %.0f-s reference clips) and the adapted models in %s; output %s", len(speakers), data_dir, n_test, base, base_step, ref_seconds, runs, out)

	S, Y, E := len(speakers), len(systems), enc.cfg.embed
	enrols := make([][]f64, S, context.temp_allocator)
	// embeddings [system][speaker][sentence]; real recordings separately
	synth := make([][][][]f64, Y, context.temp_allocator)
	for &x in synth {x = make([][][]f64, S, context.temp_allocator)}
	real := make([][][]f64, S, context.temp_allocator)
	mcd := make([][][]f64, Y, context.temp_allocator)
	for &x in mcd {x = make([][]f64, S, context.temp_allocator)}
	tests := make([][]int, S, context.temp_allocator)
	for name, s in speakers {
		tr, _, test, sok := acoustic.adapt_split(&ds, name, n_test, n_dev, minutes, context.temp_allocator)
		if !sok {
			fmt.eprintfln("skald tts-adapt-eval: speaker %q has too few utterances in %s", name, data_dir)
			return 1
		}
		tests[s] = test
		// enrolment: the training utterances; the reference clip and the
		// enrolment clip (for the dev-time check) are cut from them
		clip := make([dynamic]f64, context.temp_allocator)
		mels := make([dynamic]dsp.Mel_Spectrogram, context.temp_allocator)
		for i in tr {
			x, ok := adapt_recording(&ds, i, audio_dir, rate)
			if !ok {
				fmt.eprintfln("skald tts-adapt-eval: cannot read %s", ds.utterances[i].audio)
				return 1
			}
			if len(clip) < int(enrol_seconds * f64(rate)) {append(&clip, ..x)}
			mel, mel_ok := adapt_enc_mel(x, rate, enc.cfg)
			if mel_ok {append(&mels, mel)}
		}
		enrols[s] = make([]f64, E, context.temp_allocator)
		for e in speaker.embed_utterances(&enc, mels[:], allocator = context.temp_allocator) {
			for v, k in e {enrols[s][k] += v}
		}
		adapt_normalize(enrols[s])
		ref := clip[:min(len(clip), int(ref_seconds * f64(rate)))]
		adapt_write_wav(train.run_file(out, fmt.tprintf("%s_reference.wav", name), context.temp_allocator), ref, rate)
		adapt_write_wav(train.run_file(out, fmt.tprintf("%s_enrol.wav", name), context.temp_allocator), clip[:min(len(clip), int(enrol_seconds * f64(rate)))], rate)
		ref_mel, rok := adapt_enc_mel(ref, rate, enc.cfg)
		if !rok {
			fmt.eprintfln("skald tts-adapt-eval: the reference clip of %s is silent", name)
			return 1
		}
		ref_emb := speaker.embed_utterances(&enc, {ref_mel}, allocator = context.temp_allocator)[0]

		// real recordings of the test sentences
		clear(&mels)
		for i in test {
			x, ok := adapt_recording(&ds, i, audio_dir, rate)
			mel: dsp.Mel_Spectrogram
			mel_ok := false
			if ok {mel, mel_ok = adapt_enc_mel(x, rate, enc.cfg)}
			if !mel_ok {
				fmt.eprintfln("skald tts-adapt-eval: cannot read %s", ds.utterances[i].audio)
				return 1
			}
			adapt_write_wav(train.run_file(out, fmt.tprintf("real/%s.wav", ds.utterances[i].id), context.temp_allocator), x, rate)
			append(&mels, mel)
		}
		real[s] = speaker.embed_utterances(&enc, mels[:], allocator = context.temp_allocator)

		for sys, y in systems {
			m := &base_m
			adapted: acoustic.Acoustic_Model
			if !sys.zero {
				p := train.run_file(runs, fmt.tprintf("%s_%s/acoustic.bin", name, sys.name), context.temp_allocator)
				aok: bool
				adapted, _, aok = acoustic.acoustic_load(p)
				if !aok || adapted.voice == nil || adapted.cfg != base_m.cfg {
					fmt.eprintfln("skald tts-adapt-eval: %s is not an adapted model of the base model's size", p)
					if aok {acoustic.acoustic_model_free(&adapted)}
					return 1
				}
				if on_gpu {
					ps := acoustic.acoustic_parameters(&adapted, context.temp_allocator)
					gpu.to_device(ps[:])
				}
				m = &adapted
			}
			defer if !sys.zero {acoustic.acoustic_model_free(&adapted)}
			clear(&mels)
			mcd[y][s] = make([]f64, len(test), context.temp_allocator)
			for i, k in test {
				f, fok := data.read_features(&ds, i, context.temp_allocator)
				if !fok {
					fmt.eprintfln("skald tts-adapt-eval: cannot read the features of %s", ds.utterances[i].id)
					return 1
				}
				symbols := make([]int, len(f.symbols), context.temp_allocator)
				for v, j in f.symbols {symbols[j] = int(v)}
				syn, synok := acoustic.synthesize(m, symbols, speaker = sys.zero ? ref_emb : nil, allocator = context.temp_allocator)
				if !synok {
					fmt.eprintfln("skald tts-adapt-eval: cannot synthesise %s", ds.utterances[i].id)
					return 1
				}
				target := dsp.Mel_Spectrogram{data = make([]f64, len(f.mel), context.temp_allocator), frames = f.frames, n_mels = f.n_mels}
				for v, j in f.mel {target.data[j] = f64(v)}
				mcd[y][s][k], _ = dsp.mcd_dtw(syn.mel, target)
				wav := vocoder.vocode(&voc, syn.mel, allocator = context.temp_allocator)
				adapt_write_wav(train.run_file(out, fmt.tprintf("%s/%s.wav", sys.name, ds.utterances[i].id), context.temp_allocator), wav, rate)
				sm, smok := adapt_enc_mel(wav, rate, enc.cfg)
				if !smok {
					fmt.eprintfln("skald tts-adapt-eval: the synthesis of %s by %s is silent", ds.utterances[i].id, sys.name)
					return 1
				}
				append(&mels, sm)
			}
			synth[y][s] = speaker.embed_utterances(&enc, mels[:], allocator = context.temp_allocator)
		}
		fmt.printfln("%s: %d training utterances (enrolment), %d held-out sentences", name, len(tr), len(test))
	}

	// scores
	Score :: struct {
		same, other: [dynamic]f64,
	}
	score_of :: proc(embs: [][][]f64, enrols: [][]f64) -> (sc: Score) {
		sc.same = make([dynamic]f64, context.temp_allocator)
		sc.other = make([dynamic]f64, context.temp_allocator)
		for per, s in embs {
			for e in per {
				for en, j in enrols {append(j == s ? &sc.same : &sc.other, adapt_dot(e, en))}
			}
		}
		return
	}
	mean :: proc(v: []f64) -> f64 {
		s := 0.0
		for x in v {s += x}
		return len(v) > 0 ? s / f64(len(v)) : 0
	}
	summary := strings.builder_make(context.temp_allocator)
	fmt.sbprintf(&summary, "adaptation benchmark: %d speakers of %s, %d held-out sentences each, %.0f minutes of adaptation audio; zero-shot from %.0f-s reference clips (base %s, step %d)\n", S, data_dir, n_test, minutes, ref_seconds, base, base_step)
	fmt.sbprintf(&summary, "speaker similarity to the speaker's enrolment (S8 encoder cosine), MCD-DTW against the recordings:\n")
	fmt.sbprintf(&summary, "  %-11s same %s other %s EER %s MCD\n", "system", "  ", "  ", "     ")
	for sys, y in systems {
		sc := score_of(synth[y], enrols)
		e, _ := speaker.eer(sc.same[:], sc.other[:])
		all_mcd := make([dynamic]f64, context.temp_allocator)
		for per in mcd[y] {append(&all_mcd, ..per)}
		fmt.sbprintf(&summary, "  %-11s %.4f  %.4f  %5.2f %%  %.2f\n", sys.name, mean(sc.same[:]), mean(sc.other[:]), 100 * e, mean(all_mcd[:]))
	}
	rsc := score_of(real, enrols)
	re, _ := speaker.eer(rsc.same[:], rsc.other[:])
	fmt.sbprintf(&summary, "  %-11s %.4f  %.4f  %5.2f %%  (the ceiling)\n", "recordings", mean(rsc.same[:]), mean(rsc.other[:]), 100 * re)
	fmt.sbprintf(&summary, "per speaker, same-speaker cosine / MCD:\n  %-8s", "speaker")
	for sys in systems {fmt.sbprintf(&summary, " %16s", sys.name)}
	fmt.sbprintf(&summary, " %16s\n", "recordings")
	for name, s in speakers {
		fmt.sbprintf(&summary, "  %-8s", name)
		for _, y in systems {
			c := 0.0
			for e in synth[y][s] {c += adapt_dot(e, enrols[s])}
			fmt.sbprintf(&summary, "   %.3f / %6.2f", c / f64(len(synth[y][s])), mean(mcd[y][s]))
		}
		c := 0.0
		for e in real[s] {c += adapt_dot(e, enrols[s])}
		fmt.sbprintf(&summary, "   %.3f         \n", c / f64(len(real[s])))
	}
	rows := strings.builder_make(context.temp_allocator)
	strings.write_string(&rows, "speaker\tid\tsystem\tmcd\tcos\ttext\n")
	for name, s in speakers {
		for i, k in tests[s] {
			u := ds.utterances[i]
			for sys, y in systems {
				fmt.sbprintf(&rows, "%s\t%s\t%s\t%.3f\t%.4f\t%s\n", name, u.id, sys.name, mcd[y][s][k], adapt_dot(synth[y][s][k], enrols[s]), u.text)
			}
			fmt.sbprintf(&rows, "%s\t%s\t%s\t\t%.4f\t%s\n", name, u.id, "real", adapt_dot(real[s][k], enrols[s]), u.text)
		}
	}
	text := strings.to_string(summary)
	fmt.print(text)
	_ = os.write_entire_file(train.run_file(out, "sentences.tsv", context.temp_allocator), rows.buf[:])
	_ = os.write_entire_file(train.run_file(out, "summary.txt", context.temp_allocator), transmute([]u8)text)
	fmt.printfln("WAVs (<system>/<id>.wav, real/<id>.wav, <speaker>_reference.wav, <speaker>_enrol.wav), sentences.tsv and summary.txt in %s", out)
	return 0
}

// The encoder features of samples at `from_rate`.
@(private = "file")
adapt_enc_mel :: proc(x: []f64, from_rate: int, cfg: speaker.Encoder_Config) -> (mel: dsp.Mel_Spectrogram, ok: bool) {
	a := audio.Audio{samples = x, channels = 1, sample_rate = from_rate}
	r := audio.resample(a, cfg.sample_rate, context.temp_allocator) or_return
	return speaker.utterance_mel(r.samples, cfg, context.temp_allocator)
}

// The trimmed recording of utterance i at the dataset's rate.
@(private = "file")
adapt_recording :: proc(ds: ^data.Dataset, i: int, audio_dir: string, rate: int) -> (x: []f64, ok: bool) {
	u := ds.utterances[i]
	path, _ := filepath.join({audio_dir, u.audio}, context.temp_allocator)
	full := data.load_mono(path, rate, context.temp_allocator) or_return
	if u.trim_end > len(full) {return nil, false}
	return full[u.trim_start:u.trim_end], true
}

@(private = "file")
adapt_write_wav :: proc(path: string, x: []f64, rate: int) -> bool {
	a := audio.audio_make(len(x), 1, rate, context.temp_allocator)
	copy(a.samples, x)
	return audio.wav_write(path, a, .PCM16) == .None
}

@(private = "file")
adapt_normalize :: proc(v: []f64) {
	n := 0.0
	for x in v {n += x * x}
	n = math.sqrt(n)
	if n > 0 {for &x in v {x /= n}}
}

@(private = "file")
adapt_dot :: proc(a, b: []f64) -> f64 {
	s := 0.0
	for x, k in a {s += x * b[k]}
	return s
}

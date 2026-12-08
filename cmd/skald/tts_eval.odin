package main

import gpu "../../wotan/wotan/gpu"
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

// Zero-shot evaluation of a multi-speaker acoustic model on speakers it has
// not seen (a prepared held-out set, test-clean by default). Each speaker's
// utterances, in id order, are cut three ways: the first ones, joined and
// cut to --ref-seconds of audio, form the reference clip the model is
// conditioned on; the next --sentences are synthesised (through the vocoder)
// and compared with their recordings; the rest form the speaker's
// enrolment, the mean of their embeddings. The speaker encoder scores
// synthesised and real sentences alike against every enrolment, so the
// real sentences give the ceiling the synthesis can reach.
cmd_tts_zero_shot :: proc(args: []string) -> int {
	root := data.data_root(context.temp_allocator)
	model := train.run_file(root, "runs/acoustic_multi/acoustic.bin", context.temp_allocator)
	voc_path := train.run_file(root, "runs/vocoder/vocoder.bin", context.temp_allocator)
	data_dir := train.run_file(root, "prepared/libritts-r-test-clean", context.temp_allocator)
	audio_dir, _ := data.libritts_r_dir("test-clean", context.temp_allocator)
	spk_model := default_speaker_model()
	out := ""
	sentences, max_speakers := 5, 0
	ref_seconds := 10.0
	cpu_only := false
	for i := 0; i < len(args); i += 1 {
		value := i + 1 < len(args) ? args[i + 1] : ""
		switch args[i] {
		case "--model":
			model = value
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
		case "--speaker-model":
			spk_model = value
			i += 1
		case "--out":
			out = value
			i += 1
		case "--sentences":
			sentences, _ = strconv.parse_int(value)
			i += 1
		case "--speakers":
			max_speakers, _ = strconv.parse_int(value)
			i += 1
		case "--ref-seconds":
			ref_seconds, _ = strconv.parse_f64(value)
			i += 1
		case "--cpu":
			cpu_only = true
		case:
			fmt.eprintfln("skald tts-zero-shot: unknown option %q", args[i])
			return 2
		}
	}
	if sentences < 1 || ref_seconds <= 0 {
		fmt.eprintln("skald tts-zero-shot: --sentences and --ref-seconds must be positive")
		return 2
	}
	if out == "" {
		out = train.run_file(filepath.dir(model), "zero_shot", context.temp_allocator)
	}
	ds, dok := data.dataset_open(data_dir)
	if !dok {
		fmt.eprintfln("skald tts-zero-shot: no prepared dataset in %s (skald prepare libritts-r test-clean)", data_dir)
		return 1
	}
	defer data.dataset_close(&ds)
	rate := data.settings_int(ds.settings, "sample_rate")
	m, step, mok := acoustic.acoustic_load(model)
	if !mok {
		fmt.eprintfln("skald tts-zero-shot: cannot load %s", model)
		return 1
	}
	defer acoustic.acoustic_model_free(&m)
	if m.cfg.speaker_dim <= 0 {
		fmt.eprintfln("skald tts-zero-shot: %s is a single-speaker model", model)
		return 1
	}
	voc, _, vok := vocoder.generator_load(voc_path)
	if !vok {
		fmt.eprintfln("skald tts-zero-shot: cannot load the vocoder %s", voc_path)
		return 1
	}
	defer vocoder.generator_free(&voc)
	enc, _, eok := speaker.encoder_load(spk_model)
	if !eok {
		fmt.eprintfln("skald tts-zero-shot: cannot load the speaker encoder %s", spk_model)
		return 1
	}
	defer speaker.encoder_free(&enc)
	if enc.cfg.embed != m.cfg.speaker_dim {
		fmt.eprintfln("skald tts-zero-shot: the speaker encoder gives embeddings of length %d, the model takes %d", enc.cfg.embed, m.cfg.speaker_dim)
		return 1
	}
	if !train.make_run_dir(out) {
		fmt.eprintfln("skald tts-zero-shot: cannot create %s", out)
		return 1
	}
	on_gpu := open_gpu(cpu_only)
	defer if on_gpu {
		gpu.shutdown()
	}
	if on_gpu {
		ps := acoustic.acoustic_parameters(&m, context.temp_allocator)
		gpu.to_device(ps[:])
		vp := vocoder.generator_parameters(&voc, context.temp_allocator)
		gpu.to_device(vp[:])
		vc := vocoder.generator_constants(&voc)
		gpu.to_device(vc[:])
		speaker.encoder_to_device(&enc)
	}

	// per speaker: reference, test and enrolment utterances
	Plan :: struct {
		name:             string,
		ref, test, enrol: []int,
	}
	plans := make([dynamic]Plan, context.temp_allocator)
	by_speaker := make([][dynamic]int, len(ds.speakers), context.temp_allocator)
	for &b in by_speaker {b = make([dynamic]int, context.temp_allocator)}
	for u, i in ds.utterances {append(&by_speaker[u.speaker_index], i)}
	skipped := 0
	for utts, s in by_speaker {
		if max_speakers > 0 && len(plans) == max_speakers {break}
		secs, n_ref := 0.0, 0
		for secs < ref_seconds && n_ref < len(utts) {
			u := ds.utterances[utts[n_ref]]
			secs += f64(u.trim_end - u.trim_start) / f64(rate)
			n_ref += 1
		}
		// the test sentences must fit the model (MAX_FRAMES) and have symbols
		test := make([dynamic]int, context.temp_allocator)
		at := n_ref
		for at < len(utts) && len(test) < sentences {
			u := ds.utterances[utts[at]]
			if u.n_symbols > 0 && u.frames <= acoustic.MAX_FRAMES {append(&test, utts[at])}
			at += 1
		}
		if secs < ref_seconds || len(test) < sentences || len(utts) - at < 3 {
			skipped += 1
			continue
		}
		append(&plans, Plan{name = ds.speakers[s], ref = utts[:n_ref], test = test[:], enrol = utts[at:]})
	}
	if len(plans) < 2 {
		fmt.eprintfln("skald tts-zero-shot: fewer than two speakers have %.0f s of reference, %d test sentences and 3 more utterances", ref_seconds, sentences)
		return 1
	}
	fmt.printfln("zero-shot: model %s (step %d), %d speakers of %s (%d without enough audio left out), %.0f-s reference clips, %d sentences each; output %s", model, step, len(plans), data_dir, skipped, ref_seconds, sentences, out)

	// The encoder features of 24 kHz samples.
	enc_mel :: proc(x: []f64, from_rate: int, cfg: speaker.Encoder_Config) -> (mel: dsp.Mel_Spectrogram, ok: bool) {
		a := audio.Audio{samples = x, channels = 1, sample_rate = from_rate}
		r := audio.resample(a, cfg.sample_rate, context.temp_allocator) or_return
		return speaker.utterance_mel(r.samples, cfg, context.temp_allocator)
	}
	// The trimmed recording of utterance i at the dataset's rate.
	recording :: proc(ds: ^data.Dataset, i: int, audio_dir: string, rate: int) -> (x: []f64, ok: bool) {
		u := ds.utterances[i]
		path, _ := filepath.join({audio_dir, u.audio}, context.temp_allocator)
		full := data.load_mono(path, rate, context.temp_allocator) or_return
		if u.trim_end > len(full) {return nil, false}
		return full[u.trim_start:u.trim_end], true
	}
	write_wav :: proc(path: string, x: []f64, rate: int) -> bool {
		a := audio.audio_make(len(x), 1, rate, context.temp_allocator)
		copy(a.samples, x)
		return audio.wav_write(path, a, .PCM16) == .None
	}
	normalize :: proc(v: []f64) {
		n := 0.0
		for x in v {n += x * x}
		n = math.sqrt(n)
		if n > 0 {for &x in v {x /= n}}
	}
	dot :: proc(a, b: []f64) -> f64 {
		s := 0.0
		for x, k in a {s += x * b[k]}
		return s
	}

	S := len(plans)
	E := enc.cfg.embed
	refs := make([][]f64, S, context.temp_allocator)
	enrols := make([][]f64, S, context.temp_allocator)
	synth := make([][][]f64, S, context.temp_allocator)
	real := make([][][]f64, S, context.temp_allocator)
	mcd_sum, mcd_n := 0.0, 0
	rows := strings.builder_make(context.temp_allocator)
	strings.write_string(&rows, "speaker\tid\tmcd\tcos_synth\tcos_real\ttext\n")
	mcds := make([][]f64, S, context.temp_allocator)
	for p, s in plans {
		// reference clip
		clip := make([dynamic]f64, context.temp_allocator)
		for i in p.ref {
			x, ok := recording(&ds, i, audio_dir, rate)
			if !ok {
				fmt.eprintfln("skald tts-zero-shot: cannot read %s", ds.utterances[i].audio)
				return 1
			}
			append(&clip, ..x)
		}
		// exactly --ref-seconds: the end of the last utterance is cut off
		resize(&clip, min(len(clip), int(ref_seconds * f64(rate))))
		write_wav(train.run_file(out, fmt.tprintf("%s_reference.wav", p.name), context.temp_allocator), clip[:], rate)
		mels := make([dynamic]dsp.Mel_Spectrogram, context.temp_allocator)
		ref_mel, rok := enc_mel(clip[:], rate, enc.cfg)
		if !rok {
			fmt.eprintfln("skald tts-zero-shot: the reference clip of %s is silent", p.name)
			return 1
		}
		append(&mels, ref_mel)
		// test sentences, synthesised and real
		mcds[s] = make([]f64, len(p.test), context.temp_allocator)
		ref_emb := speaker.embed_utterances(&enc, mels[:], allocator = context.temp_allocator)[0]
		refs[s] = ref_emb
		clear(&mels)
		for i, k in p.test {
			f, fok := data.read_features(&ds, i, context.temp_allocator)
			if !fok {
				fmt.eprintfln("skald tts-zero-shot: cannot read the features of %s", ds.utterances[i].id)
				return 1
			}
			symbols := make([]int, len(f.symbols), context.temp_allocator)
			for v, j in f.symbols {symbols[j] = int(v)}
			syn, sok := acoustic.synthesize(&m, symbols, speaker = ref_emb, allocator = context.temp_allocator)
			if !sok {
				fmt.eprintfln("skald tts-zero-shot: cannot synthesise %s", ds.utterances[i].id)
				return 1
			}
			target := dsp.Mel_Spectrogram{data = make([]f64, len(f.mel), context.temp_allocator), frames = f.frames, n_mels = f.n_mels}
			for v, j in f.mel {target.data[j] = f64(v)}
			mcds[s][k], _ = dsp.mcd_dtw(syn.mel, target)
			mcd_sum += mcds[s][k]
			mcd_n += 1
			wav := vocoder.vocode(&voc, syn.mel, allocator = context.temp_allocator)
			write_wav(train.run_file(out, fmt.tprintf("%s_synth.wav", ds.utterances[i].id), context.temp_allocator), wav, rate)
			sm, smok := enc_mel(wav, rate, enc.cfg)
			x, xok := recording(&ds, i, audio_dir, rate)
			rm: dsp.Mel_Spectrogram
			rmok := false
			if xok {rm, rmok = enc_mel(x, rate, enc.cfg)}
			if !smok || !rmok {
				fmt.eprintfln("skald tts-zero-shot: no speaker features for %s (silent synthesis or unreadable recording)", ds.utterances[i].id)
				return 1
			}
			write_wav(train.run_file(out, fmt.tprintf("%s_real.wav", ds.utterances[i].id), context.temp_allocator), x, rate)
			append(&mels, sm, rm)
		}
		emb := speaker.embed_utterances(&enc, mels[:], allocator = context.temp_allocator)
		synth[s] = make([][]f64, len(p.test), context.temp_allocator)
		real[s] = make([][]f64, len(p.test), context.temp_allocator)
		for k in 0 ..< len(p.test) {
			synth[s][k], real[s][k] = emb[2 * k], emb[2 * k + 1]
		}
		// enrolment
		clear(&mels)
		for i in p.enrol {
			x, ok := recording(&ds, i, audio_dir, rate)
			if !ok {continue}
			mel, mel_ok := enc_mel(x, rate, enc.cfg)
			if mel_ok {append(&mels, mel)}
		}
		enrols[s] = make([]f64, E, context.temp_allocator)
		for e in speaker.embed_utterances(&enc, mels[:], allocator = context.temp_allocator) {
			for v, k in e {enrols[s][k] += v}
		}
		normalize(enrols[s])
		fmt.printfln("%s: reference %.1f s (%d utterances), %d sentences, enrolment %d utterances", p.name, f64(len(clip)) / f64(rate), len(p.ref), len(p.test), len(mels))
	}

	// scores against every enrolment
	Scores :: struct {
		same, other: [dynamic]f64,
	}
	score :: proc(embs: [][][]f64, enrols: [][]f64) -> (sc: Scores) {
		sc.same = make([dynamic]f64, context.temp_allocator)
		sc.other = make([dynamic]f64, context.temp_allocator)
		for per, s in embs {
			for e in per {
				for en, j in enrols {
					append(j == s ? &sc.same : &sc.other, dot(e, en))
				}
			}
		}
		return
	}
	mean :: proc(v: []f64) -> f64 {
		s := 0.0
		for x in v {s += x}
		return len(v) > 0 ? s / f64(len(v)) : 0
	}
	syn_sc := score(synth, enrols)
	real_sc := score(real, enrols)
	syn_eer, _ := speaker.eer(syn_sc.same[:], syn_sc.other[:])
	real_eer, _ := speaker.eer(real_sc.same[:], real_sc.other[:])
	ref_sum, ref_n := 0.0, 0
	for per, s in synth {
		for e, k in per {
			ref_sum += dot(e, refs[s])
			ref_n += 1
			p := plans[s]
			u := ds.utterances[p.test[k]]
			fmt.sbprintf(&rows, "%s\t%s\t%.3f\t%.4f\t%.4f\t%s\n", p.name, u.id, mcds[s][k], dot(e, enrols[s]), dot(real[s][k], enrols[s]), u.text)
		}
	}
	summary := fmt.tprintf(
		"model %s (step %d), %d unseen speakers, %d sentences each, %.0f-s reference clips\n" +
		"speaker similarity to the speaker's enrolment (S8 encoder cosine):\n" +
		"  synthesised: same speaker %.4f, other speakers %.4f, EER %.2f %%\n" +
		"  recordings:  same speaker %.4f, other speakers %.4f, EER %.2f %% (the ceiling)\n" +
		"synthesised to its reference clip: %.4f\n" +
		"MCD-DTW against the recordings: %.2f dB\n",
		model,
		step,
		S,
		sentences,
		ref_seconds,
		mean(syn_sc.same[:]),
		mean(syn_sc.other[:]),
		100 * syn_eer,
		mean(real_sc.same[:]),
		mean(real_sc.other[:]),
		100 * real_eer,
		ref_sum / f64(max(ref_n, 1)),
		mcd_sum / f64(max(mcd_n, 1)),
	)
	fmt.print(summary)
	_ = os.write_entire_file(train.run_file(out, "sentences.tsv", context.temp_allocator), rows.buf[:])
	_ = os.write_entire_file(train.run_file(out, "summary.txt", context.temp_allocator), transmute([]u8)summary)
	fmt.printfln("WAVs (reference clip, synthesised and real sentences), sentences.tsv and summary.txt in %s", out)
	return 0
}

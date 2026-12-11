package main

import gpu "../../wotan/wotan/gpu"
import audio "../../skald/audio"
import data "../../skald/data"
import eval "../../skald/eval"
import infer "../../skald/infer"
import speaker "../../skald/speaker"
import train "../../skald/train"
import "base:runtime"
import "core:fmt"
import "core:math"
import "core:os"
import "core:path/filepath"
import "core:strconv"
import "core:strings"

// skald eval LIST: scores voices on the test sentences of a benchmark list
// (skald/eval/benchmark.odin; benchmarks/ holds the fixed ones). Each test
// sentence is synthesised with the speaker's voice bundle (or read from a
// folder of WAVs made elsewhere) and compared with its recording: MCD-DTW,
// F0 RMSE and voicing decision error along the same alignment, and the S8
// speaker encoder's cosine to the speaker's enrolment (the list's enrol
// recordings). With two or more speakers in the list, the equal error rate
// of those trials; the recordings themselves give the ceiling of the
// similarity scores. Synthesis reports the real-time factor.
cmd_eval :: proc(args: []string) -> int {
	root := data.data_root(context.temp_allocator)
	list_path := ""
	out := ""
	wavs_dir := ""
	spk_model := ""
	limit := 0
	use_gpu, similarity := false, true
	Voice_Arg :: struct {
		speaker, path: string, // speaker "" = every speaker
	}
	voices := make([dynamic]Voice_Arg, context.temp_allocator)
	for i := 0; i < len(args); i += 1 {
		value := i + 1 < len(args) ? args[i + 1] : ""
		switch args[i] {
		case "--voice":
			if eq := strings.index_byte(value, '='); eq > 0 {
				append(&voices, Voice_Arg{value[:eq], value[eq + 1:]})
			} else {
				append(&voices, Voice_Arg{"", value})
			}
			i += 1
		case "--wavs":
			wavs_dir = value
			i += 1
		case "-o", "--out":
			out = value
			i += 1
		case "--limit":
			n, ok := strconv.parse_int(value)
			if !ok || n < 1 {
				fmt.eprintfln("skald eval: --limit takes a positive number, not %q", value)
				return 2
			}
			limit = n
			i += 1
		case "--speaker-model":
			spk_model = value
			i += 1
		case "--no-similarity":
			similarity = false
		case "--gpu":
			use_gpu = true
		case:
			if strings.has_prefix(args[i], "-") || list_path != "" {
				fmt.eprintfln("skald eval: unknown option or second list %q", args[i])
				return 2
			}
			list_path = args[i]
		}
	}
	if list_path == "" {
		fmt.eprintln("skald eval: give a benchmark list (for example benchmarks/vctk.tsv)")
		return 2
	}
	if (len(voices) == 0) == (wavs_dir == "") {
		fmt.eprintln("skald eval: give the voices to score (--voice [SPEAKER=]FILE.skald) or a folder of WAVs (--wavs DIR), not both")
		return 2
	}
	unnamed := 0
	for v in voices {if v.speaker == "" {unnamed += 1}}
	if unnamed > 0 && len(voices) > 1 {
		fmt.eprintln("skald eval: a --voice without SPEAKER= is used for every speaker, so give only one")
		return 2
	}
	b, bad_line, bok := eval.benchmark_load(list_path)
	if !bok {
		if bad_line > 0 {
			fmt.eprintfln("skald eval: %s, line %d: not a benchmark row (role, speaker, id, audio, start, end, text; see skald --help)", list_path, bad_line)
		} else {
			fmt.eprintfln("skald eval: cannot read the benchmark list %s", list_path)
		}
		return 1
	}
	defer eval.benchmark_destroy(&b)
	S := len(b.speakers)

	// which speakers are scored, and with which voice
	voice_of := make([]string, S, context.temp_allocator)
	for v in voices {
		found := false
		for s, k in b.speakers {
			if v.speaker == "" || v.speaker == s {
				voice_of[k] = v.path
				found = true
			}
		}
		if !found {
			fmt.eprintfln("skald eval: the list has no speaker %q", v.speaker)
			return 2
		}
	}
	scored := make([]bool, S, context.temp_allocator)
	n_scored := 0
	for _, k in b.speakers {
		scored[k] = wavs_dir != "" || voice_of[k] != ""
		if scored[k] {n_scored += 1}
	}
	if out == "" {
		stem := filepath.stem(filepath.base(list_path))
		out = train.run_file(root, fmt.tprintf("runs/eval/%s", stem), context.temp_allocator)
	}

	// the speaker encoder: the default one is optional
	enc: speaker.Encoder
	have_enc := false
	if similarity {
		path := spk_model != "" ? spk_model : default_speaker_model()
		if spk_model == "" && !os.exists(path) {
			fmt.printfln("note: no speaker encoder at %s, so no similarity scores (give --speaker-model FILE)", path)
		} else {
			e, _, eok := speaker.encoder_load(path)
			if !eok {
				fmt.eprintfln("skald eval: cannot load the speaker encoder %s", path)
				return 1
			}
			enc, have_enc = e, true
		}
	}
	defer if have_enc {speaker.encoder_free(&enc)}
	on_gpu := false
	if use_gpu {
		on_gpu = open_gpu(false)
	} else {
		fmt.println("device: CPU")
	}
	defer if on_gpu {gpu.shutdown()}
	if on_gpu && have_enc {speaker.encoder_to_device(&enc)}

	for d in ([]string{"", "real"}) {
		if !train.make_run_dir(train.run_file(out, d, context.temp_allocator)) {
			fmt.eprintfln("skald eval: cannot create %s", out)
			return 1
		}
	}
	source := wavs_dir != "" ? fmt.tprintf("the WAVs in %s", wavs_dir) : "synthesis with the voice bundles"
	fmt.printfln("evaluating %d of %d speakers of %s (data root %s): %s; output %s", n_scored, S, list_path, root, source, out)

	// enrolments: every speaker's, so the other speakers give non-target
	// trials; written as enrol/<speaker>.wav (the recordings joined)
	if !train.make_run_dir(train.run_file(out, "enrol", context.temp_allocator)) {
		fmt.eprintfln("skald eval: cannot create %s", out)
		return 1
	}
	enrols := make([][]f64, S, context.temp_allocator)
	for name, k in b.speakers {
		runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
		rows := eval.benchmark_rows(b, name, .Enrol, context.temp_allocator)
		clips := make([dynamic][]f64, context.temp_allocator)
		joined := make([dynamic]f64, context.temp_allocator)
		for i in rows {
			x, ok := eval.benchmark_recording(b.rows[i], root, context.temp_allocator)
			if !ok {
				fmt.eprintfln("skald eval: cannot read %s under the data root %s (set SKALD_DATA; see README)", b.rows[i].audio, root)
				return 1
			}
			append(&clips, x)
			append(&joined, ..x)
		}
		if len(clips) == 0 {continue}
		eval_write_wav(train.run_file(out, fmt.tprintf("enrol/%s.wav", name), context.temp_allocator), joined[:])
		if !have_enc {continue}
		emb, eok := eval.embed_clips(&enc, clips[:], eval.BENCHMARK_RATE, context.temp_allocator)
		if !eok {
			fmt.eprintfln("skald eval: an enrolment recording of %s is too short or silent", name)
			return 1
		}
		e := eval.enrolment(emb, context.temp_allocator)
		enrols[k] = make([]f64, len(e))
		copy(enrols[k], e)
	}
	defer for e in enrols {delete(e)}

	Sentence :: struct {
		row:            int,
		scores:         eval.Utterance_Scores,
		cos_synth:      f64, // to the speaker's enrolment (NaN without)
		cos_real:       f64,
		audio_seconds:  f64,
		synth_seconds:  f64, // wall clock (0 for --wavs)
	}
	// results outlive each sentence's temporary memory (released per sentence)
	sentences := make([dynamic]Sentence)
	defer delete(sentences)
	synth_emb := make([][][]f64, S, context.temp_allocator)
	real_emb := make([][][]f64, S, context.temp_allocator)
	emb_store := make([dynamic][]f64)
	defer {
		for e in emb_store {delete(e)}
		delete(emb_store)
	}
	failed, no_similarity := 0, 0
	for name, k in b.speakers {
		if !scored[k] {continue}
		v: infer.Voice
		have_voice := false
		if wavs_dir == "" {
			err: infer.Bundle_Error
			v, err = infer.voice_load(voice_of[k])
			if err != .None {
				fmt.eprintfln("skald eval: %s: %s", voice_of[k], infer.BUNDLE_ERROR_TEXT[err])
				return 1
			}
			have_voice = true
			if on_gpu {infer.voice_to_device(&v)}
		}
		defer if have_voice {infer.voice_free(&v)}
		if !train.make_run_dir(train.run_file(out, name, context.temp_allocator)) || !train.make_run_dir(train.run_file(out, fmt.tprintf("real/%s", name), context.temp_allocator)) {
			fmt.eprintfln("skald eval: cannot create the folders of %s in %s", name, out)
			return 1
		}
		rows := eval.benchmark_rows(b, name, .Test, context.temp_allocator)
		if limit > 0 && len(rows) > limit {rows = rows[:limit]}
		se_k := make([dynamic][]f64, context.temp_allocator)
		re_k := make([dynamic][]f64, context.temp_allocator)
		reserve(&se_k, len(rows))
		reserve(&re_k, len(rows))
		n_done := 0
		for i in rows {
			runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
			r := b.rows[i]
			rec, rok := eval.benchmark_recording(r, root, context.temp_allocator)
			if !rok {
				fmt.eprintfln("skald eval: cannot read %s under the data root %s (set SKALD_DATA; see README)", r.audio, root)
				return 1
			}
			sen := Sentence{row = i, cos_synth = math.nan_f64(), cos_real = math.nan_f64()}
			x: []f64
			if wavs_dir != "" {
				found := ""
				for p in ([]string{fmt.tprintf("%s/%s.wav", name, r.id), fmt.tprintf("%s.wav", r.id)}) {
					full := train.run_file(wavs_dir, p, context.temp_allocator)
					if os.exists(full) {
						found = full
						break
					}
				}
				ok: bool
				if found != "" {x, ok = data.load_mono(found, eval.SCORE_RATE, context.temp_allocator)}
				if !ok {
					fmt.eprintfln("skald eval: no readable %s/%s.wav or %s.wav in %s", name, r.id, r.id, wavs_dir)
					return 1
				}
			} else {
				sp, ok := infer.speak(&v, r.text, allocator = context.temp_allocator)
				if !ok || sp.rate != eval.SCORE_RATE {
					fmt.printfln("  %s: cannot synthesise %q (a word cannot be pronounced?), left out", r.id, r.text)
					failed += 1
					continue
				}
				x = sp.samples
				sen.synth_seconds = sp.seconds
			}
			s, sok := eval.score_audio(x, rec, eval.SCORE_RATE)
			if !sok {
				fmt.printfln("  %s: too short to score, left out", r.id)
				failed += 1
				continue
			}
			sen.scores = s
			sen.audio_seconds = f64(len(x)) / f64(eval.SCORE_RATE)
			if have_enc {
				// the embeddings are kept, the rest of this sentence's memory is not;
				// a clip the encoder cannot take (too short or silent) gets no
				// similarity score and adds no trial
				keep :: proc(store: ^[dynamic][]f64, enc: ^speaker.Encoder, x: []f64) -> []f64 {
					emb, ok := eval.embed_clips(enc, {x}, eval.SCORE_RATE, context.temp_allocator)
					if !ok {return nil}
					c := make([]f64, len(emb[0]))
					copy(c, emb[0])
					append(store, c)
					return c
				}
				es, er := keep(&emb_store, &enc, x), keep(&emb_store, &enc, rec)
				if es == nil || er == nil {
					fmt.printfln("  %s: the %s is too short or silent for the speaker encoder, no similarity score", r.id, es == nil ? "synthesis" : "recording")
					no_similarity += 1
				}
				if es != nil {append(&se_k, es)}
				if er != nil {append(&re_k, er)}
				if enrols[k] != nil {
					if es != nil {sen.cos_synth = eval.cosine(es, enrols[k])}
					if er != nil {sen.cos_real = eval.cosine(er, enrols[k])}
				}
			}
			eval_write_wav(train.run_file(out, fmt.tprintf("%s/%s.wav", name, r.id), context.temp_allocator), x)
			eval_write_wav(train.run_file(out, fmt.tprintf("real/%s/%s.wav", name, r.id), context.temp_allocator), rec)
			append(&sentences, sen)
			n_done += 1
		}
		synth_emb[k], real_emb[k] = se_k[:], re_k[:]
		fmt.printfln("%s: %d sentences scored", name, n_done)
	}
	if len(sentences) == 0 {
		fmt.eprintln("skald eval: no sentence was scored")
		return 1
	}

	// summary: per speaker and over all sentences
	summary := strings.builder_make(context.temp_allocator)
	fmt.sbprintf(&summary, "skald eval: %s, %s\n", list_path, source)
	fmt.sbprintf(&summary, "%d sentences of %d speakers", len(sentences), n_scored)
	if failed > 0 {fmt.sbprintf(&summary, " (%d left out)", failed)}
	if no_similarity > 0 {fmt.sbprintf(&summary, " (%d without a similarity score)", no_similarity)}
	fmt.sbprintf(&summary, "; against the recordings:\n")
	fmt.sbprintf(&summary, "  %-10s %9s %9s %10s %7s %9s %9s\n", "speaker", "MCD (dB)", "F0 (Hz)", "F0 (cents)", "VDE", "cos", "cos real")
	Agg :: struct {
		mcd, hz, cents, vde, cs, cr: [dynamic]f64,
	}
	agg_add :: proc(a: ^Agg, s: Sentence) {
		append(&a.mcd, s.scores.mcd)
		append(&a.hz, s.scores.f0_rmse_hz)
		append(&a.cents, s.scores.f0_rmse_cents)
		append(&a.vde, s.scores.vde)
		append(&a.cs, s.cos_synth)
		append(&a.cr, s.cos_real)
	}
	agg_line :: proc(sb: ^strings.Builder, label: string, a: Agg) {
		m :: proc(v: [dynamic]f64) -> f64 {x, _ := eval.mean_of(v[:]);return x}
		fmt.sbprintf(sb, "  %-10s %9.2f %9.2f %10.1f %7.4f %9.4f %9.4f\n", label, m(a.mcd), m(a.hz), m(a.cents), m(a.vde), m(a.cs), m(a.cr))
	}
	all: Agg
	for name, k in b.speakers {
		if !scored[k] {continue}
		a: Agg
		for s in sentences {
			if b.rows[s.row].speaker == name {
				agg_add(&a, s)
				agg_add(&all, s)
			}
		}
		if n_scored > 1 {agg_line(&summary, name, a)}
	}
	agg_line(&summary, "all", all)
	fmt.sbprintf(&summary, "  (means over sentences; F0 over frames voiced in both, VDE: share of frames voiced in one only;\n")
	fmt.sbprintf(&summary, "   cos: S8 speaker encoder cosine to the speaker's enrolment, of the synthesis and of the recording)\n")
	enrolled := 0
	for e in enrols {if e != nil {enrolled += 1}}
	if have_enc && enrolled >= 2 {
		st := eval.speaker_trials(synth_emb, enrols, context.temp_allocator)
		rt := eval.speaker_trials(real_emb, enrols, context.temp_allocator)
		se, _ := speaker.eer(st.same[:], st.other[:])
		re, _ := speaker.eer(rt.same[:], rt.other[:])
		ms, _ := eval.mean_of(st.same[:])
		mo, _ := eval.mean_of(st.other[:])
		rs, _ := eval.mean_of(rt.same[:])
		ro, _ := eval.mean_of(rt.other[:])
		fmt.sbprintf(&summary, "speaker verification against the %d enrolments (S8 encoder): same / other speaker cosine, EER\n", enrolled)
		fmt.sbprintf(&summary, "  %-10s %.4f / %.4f, EER %5.2f %% (%d / %d trials)\n", "synthesis", ms, mo, 100 * se, len(st.same), len(st.other))
		fmt.sbprintf(&summary, "  %-10s %.4f / %.4f, EER %5.2f %% (the ceiling)\n", "recordings", rs, ro, 100 * re)
	}
	if wavs_dir == "" {
		ts, as := 0.0, 0.0
		for s in sentences {
			ts += s.synth_seconds
			as += s.audio_seconds
		}
		fmt.sbprintf(&summary, "synthesis: %.1f s of audio in %.1f s on the %s, real-time factor %.3f\n", as, ts, on_gpu ? "GPU" : "CPU", ts / as)
	}
	rows_out := strings.builder_make(context.temp_allocator)
	strings.write_string(&rows_out, "speaker\tid\tmcd\tframes\tf0_rmse_hz\tf0_rmse_cents\tvoiced_pairs\tvde\tcos\tcos_real\tseconds\tsynth_seconds\ttext\n")
	for s in sentences {
		r := b.rows[s.row]
		c := s.scores
		fmt.sbprintf(&rows_out, "%s\t%s\t%.4f\t%d\t%.3f\t%.2f\t%d\t%.4f\t%.4f\t%.4f\t%.3f\t%.3f\t%s\n", r.speaker, r.id, c.mcd, c.frames, c.f0_rmse_hz, c.f0_rmse_cents, c.voiced_pairs, c.vde, s.cos_synth, s.cos_real, s.audio_seconds, s.synth_seconds, r.text)
	}
	text := strings.to_string(summary)
	fmt.print(text)
	ok1 := os.write_entire_file(train.run_file(out, "sentences.tsv", context.temp_allocator), rows_out.buf[:]) == nil
	ok2 := os.write_entire_file(train.run_file(out, "summary.txt", context.temp_allocator), transmute([]u8)text) == nil
	if !ok1 || !ok2 {
		fmt.eprintfln("skald eval: cannot write the results to %s", out)
		return 1
	}
	fmt.printfln("WAVs (<speaker>/<id>.wav, real/<speaker>/<id>.wav, enrol/<speaker>.wav), sentences.tsv and summary.txt in %s", out)
	return 0
}

// A 16-bit WAV of samples at SCORE_RATE, peak-normalised to -1 dBFS (the
// scores are computed on the samples as they are).
@(private = "file")
eval_write_wav :: proc(path: string, x: []f64) {
	a := audio.audio_make(len(x), 1, eval.SCORE_RATE, context.temp_allocator)
	copy(a.samples, x)
	audio.normalize_peak(&a, -1)
	_ = audio.wav_write(path, a, .PCM16)
}

package main

import dsp "../skald/dsp"
import eval "../skald/eval"
import "core:fmt"
import "core:math"

// Reference values: python tools/ref/eval_ref.py (librosa 0.10.2.post1,
// scipy 1.10.0, numpy 1.23.5).
// glide_wave(24000, 120, 220, 0.8, 0.1, 0.2, 0.3) as the recording,
// glide_wave(24000, 115, 235, 0.9, 0.15, 0.1, 0.25) as the synthesis
REF_EVAL_GLIDES := [6]f64{10.212151045534709, 123, 4.278072230624734, 36.68879141822932, 89, 0.016260162601626018} // MCD, path length, F0 RMSE Hz, cents, voiced pairs, VDE

// `lead` s of silence, a 5-harmonic glide f_start -> f_end over `seconds`,
// `tail` s of silence (eval_ref.glide).
glide_wave :: proc(sr: int, f_start, f_end, seconds, lead, tail, amp: f64) -> []f64 {
	n := int(seconds * f64(sr))
	nl, nt := int(lead * f64(sr)), int(tail * f64(sr))
	x := make([]f64, nl + n + nt, context.temp_allocator)
	phase := 0.0
	for i in 0 ..< n {
		t := f64(i) / f64(sr)
		phase += f_start * math.pow(f_end / f_start, t / seconds) // numpy.cumsum order
		p := 2 * math.PI * phase / f64(sr)
		v := 0.0
		for h in 1 ..= 5 {v += math.sin(f64(h) * p) / f64(h)}
		x[nl + i] = v * amp
	}
	return x
}

// Compares scores with a reference row of eval_ref.py: MCD and F0 RMSEs to
// `tol` relative, path length, voiced pairs and VDE exactly (with `exact`)
// or the VDE to `vde_tol`.
eval_scores_match :: proc(s: eval.Utterance_Scores, ref: [6]f64, tol: f64, exact := true, vde_tol := 0.0) -> bool {
	rel :: proc(a, b: f64) -> f64 {return abs(a - b) / max(abs(b), 1e-300)}
	ok := rel(s.mcd, ref[0]) <= tol && rel(s.f0_rmse_hz, ref[2]) <= tol && rel(s.f0_rmse_cents, ref[3]) <= tol
	if exact {
		return ok && s.frames == int(ref[1]) && s.voiced_pairs == int(ref[4]) && s.vde == ref[5]
	}
	return ok && abs(s.vde - ref[5]) <= vde_tol
}

// MCD-DTW, F0 RMSE and voicing decision error of two harmonic glides
// (different timing, pitch range and level) against librosa (log-mel, DTW,
// pYIN) and numpy; a signal scored against itself gives zeros.
eval_scores_test :: proc() {
	fmt.println("eval_scores_test: MCD-DTW, F0 RMSE and voicing error against librosa/numpy on two glides")
	rec := glide_wave(24000, 120, 220, 0.8, 0.1, 0.2, 0.3)
	syn := glide_wave(24000, 115, 235, 0.9, 0.15, 0.1, 0.25)
	s, ok := eval.score_audio(syn, rec, 24000)
	check(ok && eval_scores_match(s, REF_EVAL_GLIDES, 1e-9), "scores %v, reference %v", s, REF_EVAL_GLIDES)
	self, sok := eval.score_audio(rec, rec, 24000)
	check(sok && self.mcd == 0 && self.f0_rmse_hz == 0 && self.f0_rmse_cents == 0 && self.vde == 0 && self.voiced_pairs > 0, "the recording against itself: %v", self)
	_, short_ok := eval.score_audio(syn, nil, 24000)
	check(!short_ok, "an empty recording was scored")
	fmt.printfln("    MCD %.6f dB over %d frames, F0 RMSE %.4f Hz / %.4f cents over %d voiced pairs, VDE %.4f (reference %.6f, %.4f, %.4f, %.4f)", s.mcd, s.frames, s.f0_rmse_hz, s.f0_rmse_cents, s.voiced_pairs, s.vde, REF_EVAL_GLIDES[0], REF_EVAL_GLIDES[2], REF_EVAL_GLIDES[3], REF_EVAL_GLIDES[5])
}

// f0_errors on a hand-made path: one pair voiced in both with an error, one
// without, two pairs with different voicing, one unvoiced in both.
eval_f0_errors_test :: proc() {
	fmt.println("eval_f0_errors_test: F0 RMSE (Hz, cents) and voicing decision error by hand")
	nan := math.nan_f64()
	a := dsp.Pitch{f0 = []f64{100, 200, nan, 150, nan}, voiced = []bool{true, true, false, true, false}}
	b := dsp.Pitch{f0 = []f64{110, 200, 120, nan, nan}, voiced = []bool{true, true, true, false, false}}
	path := [][2]int{{0, 0}, {1, 1}, {2, 2}, {3, 3}, {4, 4}}
	hz, cents, vde, voiced := eval.f0_errors(a, b, path)
	want_cents := abs(1200 * math.log2(100.0 / 110.0)) / math.sqrt(f64(2))
	check(voiced == 2 && abs(hz - math.sqrt(f64(50))) < 1e-12 && abs(cents - want_cents) < 1e-12 && vde == 0.4, "Hz %v, cents %v (want %v), VDE %v, voiced %d", hz, cents, want_cents, vde, voiced)
	h2, c2, v2, n2 := eval.f0_errors(a, b, [][2]int{{2, 2}, {4, 4}})
	check(math.is_nan(h2) && math.is_nan(c2) && v2 == 0.5 && n2 == 0, "no pair voiced in both: %v %v %v %d", h2, c2, v2, n2)
	fmt.printfln("    RMSE %.4f Hz, %.4f cents over %d pairs, VDE %.2f", hz, cents, voiced, vde)
}

EVAL_TEST_LIST :: `# a comment
role	speaker	id	audio	start	end	text
enrol	a	a_1	X/a_1.wav	0	0	First.
test	a	a_2	X/a_2.wav	100	2000	Second sentence.
test	b	b_1	X/b_1.flac	0	24000	Third, here.
enrol	b	b_2	X/b_2.wav	5	0	Fourth.
`

// Benchmark lists: rows, roles, speakers in order; bad lists name the line.
eval_benchmark_test :: proc() {
	fmt.println("eval_benchmark_test: benchmark list parsing")
	b, _, ok := eval.benchmark_parse(EVAL_TEST_LIST)
	defer eval.benchmark_destroy(&b)
	check(ok && len(b.rows) == 4 && len(b.speakers) == 2 && b.speakers[0] == "a" && b.speakers[1] == "b", "rows %d, speakers %v", len(b.rows), b.speakers)
	if ok && len(b.rows) == 4 {
		r := b.rows[1]
		check(r.role == .Test && r.speaker == "a" && r.id == "a_2" && r.audio == "X/a_2.wav" && r.start == 100 && r.end == 2000 && r.text == "Second sentence.", "row 2: %v", r)
		tests := eval.benchmark_rows(b, "b", .Test, context.temp_allocator)
		enrol := eval.benchmark_rows(b, "b", .Enrol, context.temp_allocator)
		check(len(tests) == 1 && tests[0] == 2 && len(enrol) == 1 && enrol[0] == 3, "speaker b: test rows %v, enrolment rows %v", tests, enrol)
	}
	Bad :: struct {
		src:  string,
		line: int,
	}
	H :: "role\tspeaker\tid\taudio\tstart\tend\ttext\n"
	bads := []Bad {
		{"role\tspeaker\n", 1},
		{"", 0},
		{H + "trial\ta\tx\tf.wav\t0\t0\tHi.\n", 2},
		{H + "test\ta\tx\tf.wav\t0\t0\n", 2},
		{H + "test\ta\tx\tf.wav\t10\t5\tHi.\n", 2},
		{H + "test\ta\tx\tf.wav\t0\t0\tHi.\ntest\tb\tx\tg.wav\t0\t0\tHo.\n", 3},
		{H + "test\ta\tx\tf.wav\t0\t0\t \n", 2},
	}
	for c in bads {
		bb, line, bok := eval.benchmark_parse(c.src)
		check(!bok && line == c.line && len(bb.rows) == 0, "bad list accepted or wrong line (ok %v, line %d, want %d): %q", bok, line, c.line, c.src)
	}
	fmt.printfln("    %d rows, %d speakers; %d bad lists refused at the right line", len(b.rows), len(b.speakers), len(bads))
}

// Trials against enrolments: target and non-target cosines.
eval_trials_test :: proc() {
	fmt.println("eval_trials_test: speaker trials and enrolments")
	emb := [][]f64{{3, 4}, {0, 2}}
	en := eval.enrolment(emb, context.temp_allocator) // (3, 6) normalised
	n := math.sqrt(f64(45))
	check(abs(en[0] - 3 / n) < 1e-15 && abs(en[1] - 6 / n) < 1e-15, "enrolment %v", en)
	test := [][][]f64{{{1, 0}, {0, 1}}, {{1, 1}}}
	enrols := [][]f64{{1, 0}, {0, 1}}
	tr := eval.speaker_trials(test, enrols, context.temp_allocator)
	s := math.sqrt(f64(0.5))
	want_same := []f64{1, 0, s}
	want_other := []f64{0, 1, s}
	good := len(tr.same) == 3 && len(tr.other) == 3
	for i in 0 ..< 3 {
		good = good && abs(tr.same[i] - want_same[i]) < 1e-15 && abs(tr.other[i] - want_other[i]) < 1e-15
	}
	check(good, "trials: same %v, other %v", tr.same[:], tr.other[:])
	fmt.printfln("    enrolment and %d target / %d non-target trials as expected", len(tr.same), len(tr.other))
}

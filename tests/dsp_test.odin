package main

import dsp "../skald/dsp"
import "core:fmt"
import "core:math"

// Error of an array against a reference summary from tools/ref/dsp_ref.py:
// length must match; the sums and picked values are compared relative to the
// array's largest magnitude. Returns max(f64) on a length mismatch.
summary_error :: proc(re, im: []f64, ref: []f64, pick: []int) -> f64 {
	n := len(re)
	if f64(n) != ref[0] {
		return max(f64)
	}
	s2, s7, s5, mx := 0.0, 0.0, 0.0, 0.0
	for i in 0 ..< n {
		b := im != nil ? im[i] : 0
		s2 += re[i] * re[i] + b * b
		s7 += f64(i % 7) * re[i]
		s5 += f64(i % 5) * b
		mx = max(mx, math.sqrt(re[i] * re[i] + b * b))
	}
	scale := max(ref[4], 1e-300)
	e := abs(s2 - ref[1]) / max(ref[1], 1e-300)
	e = max(e, abs(s7 - ref[2]) / (scale * f64(n)), abs(s5 - ref[3]) / (scale * f64(n)), abs(mx - ref[4]) / scale)
	for idx, k in pick {
		e = max(e, abs(re[idx] - ref[5 + 2 * k]) / scale)
		b := im != nil ? im[idx] : 0
		e = max(e, abs(b - ref[6 + 2 * k]) / scale)
	}
	return e
}

complex_error :: proc(y: []complex128, ref: []f64, pick: []int) -> f64 {
	re := make([]f64, len(y), context.temp_allocator)
	im := make([]f64, len(y), context.temp_allocator)
	for v, i in y {
		re[i] = real(v)
		im[i] = imag(v)
	}
	return summary_error(re, im, ref, pick)
}

real_error :: proc(y: []f64, ref: []f64, pick: []int) -> f64 {
	return summary_error(y, nil, ref, pick)
}

fft_complex_input :: proc(n: int) -> []complex128 {
	z := make([]complex128, n, context.temp_allocator)
	for j in 0 ..< n {
		t := f64(j)
		z[j] = complex(math.sin(0.3 * t) + 0.5 * math.cos(1.7 * t + 0.2), 0.3 * math.cos(0.11 * t))
	}
	return z
}

fft_real_input :: proc(n: int) -> []f64 {
	x := make([]f64, n, context.temp_allocator)
	for j in 0 ..< n {
		t := f64(j)
		x[j] = math.sin(0.3 * t) + 0.5 * math.cos(1.7 * t + 0.2) + 0.1 * t / f64(n)
	}
	return x
}

// Tones under a 3 Hz envelope, the last fifth faded to near silence (dsp_ref.speechlike).
speechlike :: proc(n, sr: int) -> []f64 {
	x := test_signal(n, sr, context.temp_allocator)
	for i in 0 ..< n {
		x[i] *= 0.55 + 0.45 * math.sin(2 * math.PI * 3 * f64(i) / f64(sr))
	}
	for i in 4 * n / 5 ..< n {
		x[i] *= 0.001
	}
	return x
}

// 0.8 s harmonic glide 120 -> 220 Hz, then 0.2 s of silence (dsp_ref.glide).
glide_signal :: proc(sr: int) -> []f64 {
	n := int(0.8 * f64(sr))
	x := make([]f64, n + int(0.2 * f64(sr)), context.temp_allocator)
	phase := 0.0
	for i in 0 ..< n {
		t := f64(i) / f64(sr)
		f := 120 * math.pow(220.0 / 120.0, t / 0.8)
		phase += f // numpy.cumsum order
		p := 2 * math.PI * phase / f64(sr)
		v := 0.0
		for h in 1 ..= 5 {
			v += math.sin(f64(h) * p) / f64(h)
		}
		x[i] = v * 0.3
	}
	return x
}

Fft_Case :: struct {
	n:    int,
	ref:  []f64,
	pick: []int,
}

// FFT, inverse FFT, real FFT and inverse real FFT against numpy.fft on
// power-of-two, composite and prime lengths (Bluestein), relative to the
// largest output magnitude.
fft_test :: proc() {
	fmt.println("fft_test: complex and real FFTs against numpy.fft (lengths 1 to 4096, including primes)")
	worst := 0.0
	ffts := [?]Fft_Case {
		{1, REF_FFT_1[:], PICK_FFT_1[:]},
		{2, REF_FFT_2[:], PICK_FFT_2[:]},
		{3, REF_FFT_3[:], PICK_FFT_3[:]},
		{5, REF_FFT_5[:], PICK_FFT_5[:]},
		{8, REF_FFT_8[:], PICK_FFT_8[:]},
		{12, REF_FFT_12[:], PICK_FFT_12[:]},
		{64, REF_FFT_64[:], PICK_FFT_64[:]},
		{100, REF_FFT_100[:], PICK_FFT_100[:]},
		{1000, REF_FFT_1000[:], PICK_FFT_1000[:]},
		{1024, REF_FFT_1024[:], PICK_FFT_1024[:]},
		{1031, REF_FFT_1031[:], PICK_FFT_1031[:]},
		{4096, REF_FFT_4096[:], PICK_FFT_4096[:]},
	}
	for c in ffts {
		p := dsp.fft_plan_make(c.n)
		defer dsp.fft_plan_destroy(p)
		z := fft_complex_input(c.n)
		dsp.fft_forward(p, z)
		e := complex_error(z, c.ref, c.pick)
		check(e <= 1e-12, "fft %d: relative error %.2e", c.n, e)
		worst = max(worst, e)
	}
	iffts := [?]Fft_Case{{1000, REF_IFFT_1000[:], PICK_IFFT_1000[:]}, {1031, REF_IFFT_1031[:], PICK_IFFT_1031[:]}}
	for c in iffts {
		p := dsp.fft_plan_make(c.n)
		defer dsp.fft_plan_destroy(p)
		z := fft_complex_input(c.n)
		dsp.fft_inverse(p, z)
		e := complex_error(z, c.ref, c.pick)
		check(e <= 1e-12, "ifft %d: relative error %.2e", c.n, e)
		worst = max(worst, e)
	}
	rffts := [?]Fft_Case {
		{1, REF_RFFT_1[:], PICK_RFFT_1[:]},
		{2, REF_RFFT_2[:], PICK_RFFT_2[:]},
		{3, REF_RFFT_3[:], PICK_RFFT_3[:]},
		{8, REF_RFFT_8[:], PICK_RFFT_8[:]},
		{12, REF_RFFT_12[:], PICK_RFFT_12[:]},
		{100, REF_RFFT_100[:], PICK_RFFT_100[:]},
		{1000, REF_RFFT_1000[:], PICK_RFFT_1000[:]},
		{1024, REF_RFFT_1024[:], PICK_RFFT_1024[:]},
		{1031, REF_RFFT_1031[:], PICK_RFFT_1031[:]},
		{4096, REF_RFFT_4096[:], PICK_RFFT_4096[:]},
	}
	round_trip := 0.0
	for c in rffts {
		p := dsp.rfft_plan_make(c.n)
		defer dsp.rfft_plan_destroy(p)
		x := fft_real_input(c.n)
		X := make([]complex128, c.n / 2 + 1, context.temp_allocator)
		dsp.rfft(p, x, X)
		e := complex_error(X, c.ref, c.pick)
		check(e <= 1e-12, "rfft %d: relative error %.2e", c.n, e)
		worst = max(worst, e)
		back := make([]f64, c.n, context.temp_allocator)
		dsp.irfft(p, X, back)
		for v, i in back {
			round_trip = max(round_trip, abs(v - x[i]))
		}
	}
	check(round_trip <= 1e-12, "irfft(rfft(x)) differs from x by %.2e", round_trip)
	irffts := [?]Fft_Case{{12, REF_IRFFT_12[:], PICK_IRFFT_12[:]}, {1000, REF_IRFFT_1000[:], PICK_IRFFT_1000[:]}, {1031, REF_IRFFT_1031[:], PICK_IRFFT_1031[:]}}
	for c in irffts {
		p := dsp.rfft_plan_make(c.n)
		defer dsp.rfft_plan_destroy(p)
		x := fft_real_input(c.n)
		X := make([]complex128, c.n / 2 + 1, context.temp_allocator)
		dsp.rfft(p, x, X)
		for &v in X {
			v *= complex(1, 0.5)
		}
		y := make([]f64, c.n, context.temp_allocator)
		dsp.irfft(p, X, y)
		e := real_error(y, c.ref, c.pick)
		check(e <= 1e-12, "irfft %d (complex DC/Nyquist): relative error %.2e", c.n, e)
		worst = max(worst, e)
	}
	fmt.printfln("    27 transforms, max error relative to the largest output %.1e; irfft(rfft(x)) round trip %.1e", worst, round_trip)
}

// STFT (three settings: reflect/constant padding, win_length < n_fft,
// uncentred with a Bluestein-sized FFT), iSTFT of an inconsistent
// spectrogram at three lengths, and frame energy against librosa.
stft_test :: proc() {
	fmt.println("stft_test: STFT, iSTFT and frame energy against librosa")
	x := speechlike(24000, 24000)
	cfgs := [3]dsp.Stft_Config{{1024, 256, 1024, true, .Reflect}, {1024, 256, 800, true, .Constant}, {1000, 240, 1000, false, .Constant}}
	refs := [3][]f64{REF_STFT_A[:], REF_STFT_B[:], REF_STFT_C[:]}
	picks := [3][]int{PICK_STFT_A[:], PICK_STFT_B[:], PICK_STFT_C[:]}
	names := [3]string{"A (reflect)", "B (constant, win 800)", "C (uncentred, n_fft 1000)"}
	worst := 0.0
	for k in 0 ..< 3 {
		s := dsp.stft(x, cfgs[k])
		defer dsp.spectrogram_destroy(&s)
		e := complex_error(s.data, refs[k], picks[k])
		check(e <= 1e-10, "stft %s: relative error %.2e (%d frames)", names[k], e, s.frames)
		worst = max(worst, e)
	}

	s := dsp.stft(x, dsp.STFT_24K)
	defer dsp.spectrogram_destroy(&s)
	energy := dsp.frame_energy(s)
	defer delete(energy)
	e_energy := real_error(energy, REF_ENERGY_A[:], PICK_ENERGY_A[:])
	check(e_energy <= 1e-10, "frame energy: relative error %.2e", e_energy)
	for t in 0 ..< s.frames {
		for k in 0 ..< s.bins {
			s.data[t * s.bins + k] *= complex(1 + 0.5 * math.cos(f64(k) / 50.0), 0)
		}
	}
	lengths := [3]int{-1, 23000, 25000}
	irefs := [3][]f64{REF_ISTFT_NATURAL[:], REF_ISTFT_23000[:], REF_ISTFT_25000[:]}
	ipicks := [3][]int{PICK_ISTFT_NATURAL[:], PICK_ISTFT_23000[:], PICK_ISTFT_25000[:]}
	for k in 0 ..< 3 {
		y := dsp.istft(s, dsp.STFT_24K, lengths[k])
		defer delete(y)
		e := real_error(y, irefs[k], ipicks[k])
		check(e <= 1e-10, "istft length %d: relative error %.2e (%d samples)", lengths[k], e, len(y))
		worst = max(worst, e)
	}

	// round trip of a consistent STFT
	s2 := dsp.stft(x, dsp.STFT_24K)
	defer dsp.spectrogram_destroy(&s2)
	back := dsp.istft(s2, dsp.STFT_24K, len(x))
	defer delete(back)
	rt := 0.0
	for v, i in back {
		rt = max(rt, abs(v - x[i]))
	}
	check(rt <= 1e-12, "istft(stft(x)) differs from x by %.2e", rt)
	fmt.printfln("    3 STFT settings and 3 iSTFT lengths within %.1e of librosa (relative); energy %.1e; round trip %.1e", worst, e_energy, rt)
}

// Mel filterbanks (Slaney scale and norm; HTK scale without norm) and the
// log-mel features against librosa in float64.
mel_test :: proc() {
	fmt.println("mel_test: mel filterbanks and log-mel spectrogram against librosa")
	fb := dsp.mel_filterbank(24000, 1024, 100)
	defer dsp.mel_filterbank_destroy(&fb)
	e1 := real_error(fb.weights, REF_MELFB_SLANEY[:], PICK_MELFB_SLANEY[:])
	check(e1 <= 1e-12, "Slaney filterbank: relative error %.2e", e1)
	fb2 := dsp.mel_filterbank(22050, 1024, 80, 50, 8000, .Htk, .None)
	defer dsp.mel_filterbank_destroy(&fb2)
	e2 := real_error(fb2.weights, REF_MELFB_HTK[:], PICK_MELFB_HTK[:])
	check(e2 <= 1e-12, "HTK filterbank: relative error %.2e", e2)
	x := speechlike(24000, 24000)
	m := dsp.log_mel_spectrogram(x)
	defer dsp.mel_spectrogram_destroy(&m)
	e3 := real_error(m.data, REF_LOGMEL[:], PICK_LOGMEL[:])
	check(e3 <= 1e-10 && m.frames == 94 && m.n_mels == 100, "log-mel: relative error %.2e, %d x %d", e3, m.frames, m.n_mels)
	fmt.printfln("    filterbanks %.1e / %.1e, log-mel (94 x 100) %.1e relative to librosa", e1, e2, e3)
}

// YIN and pYIN on a harmonic glide followed by silence against librosa:
// every frame's F0, voicing decision and voicing probability.
f0_test :: proc() {
	fmt.println("f0_test: YIN and pYIN against librosa on a 120-220 Hz harmonic glide")
	x := glide_signal(24000)
	y, ok := dsp.yin(x, dsp.F0_24K)
	defer delete(y)
	check(ok && len(y) == len(REF_YIN), "yin: %d frames, librosa %d", len(y), len(REF_YIN))
	ey := 0.0
	if ok && len(y) == len(REF_YIN) {
		for v, i in y {
			ey = max(ey, abs(v - REF_YIN[i]) / REF_YIN[i])
		}
	}
	check(ey <= 1e-9, "yin: relative F0 error %.2e", ey)

	p, pok := dsp.pyin(x, dsp.F0_24K)
	defer dsp.pitch_destroy(&p)
	n := len(REF_PYIN_F0)
	check(pok && len(p.f0) == n, "pyin: %d frames, librosa %d", len(p.f0), n)
	voicing_same, f0_err, prob_err := 0, 0.0, 0.0
	if pok && len(p.f0) == n {
		for i in 0 ..< n {
			if p.voiced[i] == REF_PYIN_VOICED[i] {
				voicing_same += 1
			}
			if p.voiced[i] && REF_PYIN_VOICED[i] {
				f0_err = max(f0_err, abs(p.f0[i] - REF_PYIN_F0[i]) / REF_PYIN_F0[i])
			}
			if !p.voiced[i] {
				check(math.is_nan(p.f0[i]), "pyin frame %d: unvoiced but F0 %v", i, p.f0[i])
			}
			prob_err = max(prob_err, abs(p.voiced_prob[i] - REF_PYIN_VPROB[i]))
		}
	}
	check(voicing_same == n && f0_err <= 1e-9 && prob_err <= 1e-9, "pyin: voicing agrees on %d/%d frames, F0 error %.2e, probability error %.2e", voicing_same, n, f0_err, prob_err)
	_, bad := dsp.pyin(x, dsp.F0_Config{sample_rate = 24000, fmin = 500, fmax = 100, frame_length = 1024, win_length = 512, hop_length = 256})
	check(!bad, "pyin accepted fmin > fmax")
	fmt.printfln("    yin %d frames, F0 within %.1e; pyin voicing %d/%d, F0 within %.1e, voicing probability within %.1e", len(y), ey, voicing_same, n, f0_err, prob_err)
}

// Griffin-Lim (zero-phase start, momentum 0.99) after 8 and 32 iterations
// against librosa: the waveform and its spectral convergence.
griffin_lim_test :: proc() {
	fmt.println("griffin_lim_test: Griffin-Lim against librosa.griffinlim (8 and 32 iterations)")
	x := speechlike(12000, 24000)
	s := dsp.stft(x, dsp.STFT_24K)
	defer dsp.spectrogram_destroy(&s)
	mag := dsp.magnitude(s)
	defer delete(mag)
	iters := [2]int{8, 32}
	refs := [2][]f64{REF_GL_8[:], REF_GL_32[:]}
	picks := [2][]int{PICK_GL_8[:], PICK_GL_32[:]}
	scs := [2]f64{REF_GL_SC_8, REF_GL_SC_32}
	for k in 0 ..< 2 {
		y := dsp.griffin_lim(mag, s.frames, dsp.STFT_24K, iters[k])
		defer delete(y)
		e := real_error(y, refs[k], picks[k])
		sc := dsp.spectral_convergence(mag, s.frames, y, dsp.STFT_24K)
		check(e <= 1e-8 && abs(sc - scs[k]) <= 1e-9, "%d iterations: waveform error %.2e, spectral convergence %v (librosa %v)", iters[k], e, sc, scs[k])
		fmt.printfln("    %d iterations: spectral convergence %.6f (librosa %.6f), waveform within %.1e", iters[k], sc, scs[k], e)
	}
}

dtw_test_sequence :: proc(n, dim: int, a: f64) -> []f64 {
	out := make([]f64, n * dim, context.temp_allocator)
	for i in 0 ..< n {
		for d in 0 ..< dim {
			out[i * dim + d] = math.sin(a * f64(i) + f64(d)) + 0.3 * math.cos(0.7 * a * f64(i) * f64(d + 1))
		}
	}
	return out
}

// DTW path and cost against librosa.sequence.dtw; MCD-DTW against a numpy
// computation over scipy's DCT and librosa's DTW.
dtw_mcd_test :: proc() {
	fmt.println("dtw_mcd_test: DTW against librosa.sequence.dtw, mel cepstrum and MCD-DTW against scipy/numpy")
	X := dtw_test_sequence(40, 3, 0.2)
	Y := dtw_test_sequence(55, 3, 0.15)
	cost, path := dsp.dtw(X, 40, Y, 55, 3)
	defer delete(path)
	same := len(path) * 2 == len(REF_DTW_PATH)
	for p, i in path {
		if same {
			same = p[0] == REF_DTW_PATH[2 * i] && p[1] == REF_DTW_PATH[2 * i + 1]
		}
	}
	check(same && abs(cost - REF_DTW_COST) <= 1e-12, "dtw: cost %v (librosa %v), path of %d steps equal: %v", cost, REF_DTW_COST, len(path), same)

	sr := 24000
	a := speechlike(12000, sr)
	// numpy.interp of a onto 13200 points: a slowed copy at 0.8 gain
	b := make([]f64, 13200, context.temp_allocator)
	for i in 0 ..< 13200 {
		t := f64(i) * (12000.0 / 13200.0)
		if t >= 11999 {
			b[i] = a[11999] * 0.8 // numpy.interp clamps past the last point
			continue
		}
		j := int(t)
		f := t - f64(j)
		b[i] = (a[j] * (1 - f) + a[j + 1] * f) * 0.8
	}
	la := dsp.log_mel_spectrogram(a)
	defer dsp.mel_spectrogram_destroy(&la)
	lb := dsp.log_mel_spectrogram(b)
	defer dsp.mel_spectrogram_destroy(&lb)
	mcep := dsp.mel_cepstrum(la, 25)
	defer delete(mcep)
	e_mcep := real_error(mcep, REF_MCEP[:], PICK_MCEP[:])
	check(e_mcep <= 1e-10, "mel cepstrum: relative error %.2e", e_mcep)
	mcd, plen := dsp.mcd_dtw(la, lb)
	check(abs(mcd - REF_MCD) <= 1e-9 * REF_MCD && plen == REF_MCD_PATH_LEN, "mcd: %v dB over %d frames, reference %v over %d", mcd, plen, REF_MCD, REF_MCD_PATH_LEN)
	fmt.printfln("    dtw path (%d steps) and cost equal librosa's; mel cepstrum %.1e; MCD %.6f dB (reference %.6f)", len(path), e_mcep, mcd, REF_MCD)
}

// Reference values: python tools/ref/dsp_ref.py (numpy 1.23.5, scipy 1.10.0,
// librosa 0.10.2.post1).
// ---- FFT (numpy.fft)
// FFT_1: picks at [0]
REF_FFT_1 := [?]f64{1.0, 0.3301326242503606, 0.0, 0.0, 0.5745716876512108, 0.4900332889206208, 0.3}
PICK_FFT_1 := [?]int{0}
// FFT_2: picks at [0, 1]
REF_FFT_2 := [?]f64{2.0, 0.8739412768302781, 0.3561578656910329, 0.0018131706129909664, 0.8643434294011927, 0.6239087121502087, 0.598186829387009, 0.3561578656910329, 0.0018131706129909664}
PICK_FFT_2 := [?]int{0, 1}
// FFT_3: picks at [0, 1, 2]
REF_FFT_3 := [?]f64{3.0, 1.6086048303045146, 1.0902000595350743, 0.028818479965587517, 1.1582992982843676, 0.7401719773781705, 0.8909560641861907, 0.36965571923230955, -0.010730608337968805, 0.36027217015138235, 0.01977454415177816}
PICK_FFT_3 := [?]int{0, 1, 2}
// FFT_5: picks at [0, 1, 2, 4]
REF_FFT_5 := [?]f64{5.0, 17.642842745686316, -1.748134471406833, -4.676016761704398, 3.429513719004362, 3.1096762682341126, 1.4461942662106957, 0.014586477070670421, 1.6821725836743626, -0.3064135864578461, -0.18997318137069405, -0.04684563283031253, -1.6630619770942792}
PICK_FFT_5 := [?]int{0, 1, 2, 4}
// FFT_8: picks at [0, 1, 2, 4, 7]
REF_FFT_8 := [?]f64{8.0, 50.249817939351445, -0.47248537007460345, 0.8381129883401135, 6.127232924558461, 5.736015856607583, 2.15432249316104, -0.85449329451573, 1.1095401095853261, 1.044163016730019, 1.6549380078032536, -0.5187313177035002, 0.04806231326772048, -1.122828833228434, -1.0891748438610995}
PICK_FFT_8 := [?]int{0, 1, 2, 4, 7}
// FFT_12: picks at [0, 1, 4, 6, 11]
REF_FFT_12 := [?]f64{12.0, 86.55052282954566, -3.249421546934478, -0.5116018554548307, 7.482893966043822, 6.958438825130096, 2.7520594513885626, -1.9906933837959588, -1.1050302495556517, -0.1407620636812249, -0.7055028434094798, 0.14414877421323133, 0.10477371441469219, -2.872215077880529, 1.0811990774053073}
PICK_FFT_12 := [?]int{0, 1, 4, 6, 11}
// FFT_64: picks at [0, 1, 21, 32, 63]
REF_FFT_64 := [?]f64{64.0, 2728.5500620766243, 99.9214021124995, -45.3457450045488, 31.854246195854223, 0.554427704178147, 1.911627781580251, -2.6872681151222313, 8.854960471177005, -0.21136137403531158, -0.8628530104235541, 0.03712349444276841, 0.03527574259388544, 3.8458829653781716, 9.631543702000704}
PICK_FFT_64 := [?]int{0, 1, 21, 32, 63}
// FFT_100: picks at [0, 1, 33, 50, 99]
REF_FFT_100 := [?]f64{100.0, 6689.3707396474765, 161.99365308893948, 106.69564170999311, 46.800918480600515, 3.3963196395793323, -2.575159344758026, 1.2222285623238724, -3.1674567213775866, 0.29813422602507345, -0.2212214236334269, 0.36933557779224774, 0.15759439325229352, 5.8293252828361375, -4.6243051231382974}
PICK_FFT_100 := [?]int{0, 1, 33, 50, 99}
// FFT_1000: picks at [0, 1, 333, 500, 999]
REF_FFT_1000 := [?]f64{1000.0, 669226.4117174549, 1911.2290125418447, 569.7760184296794, 449.97467433190235, 4.165512271966968, 0.1793129645823295, 3.8542605009021838, 0.25178411955702523, 1.5332612587140964, -1.0579880907377561, 1.0910639408190819, 0.3002184925810685, 4.479748345597006, 0.1060518709727872}
PICK_FFT_1000 := [?]int{0, 1, 333, 500, 999}
// FFT_1024: picks at [0, 1, 341, 512, 1023]
REF_FFT_1024 := [?]f64{1024.0, 703095.9290469674, 2976.5836779131014, -1031.5617729531114, 502.8045828772068, 1.1460779859533892, -1.1876221931959177, 1.1306873742097148, -1.1482018606786941, 0.11051366436071355, -0.24354956069100137, 0.23507512555404592, 0.019061709327831022, 1.1620847149777889, -1.2345600519294355}
PICK_FFT_1024 := [?]int{0, 1, 341, 512, 1023}
// FFT_1031: picks at [0, 1, 343, 515, 1030]
REF_FFT_1031 := [?]f64{1031.0, 710892.1729112475, 1612.9526850761558, 178.45807531207544, 472.64667451203525, 2.2585486331074227, 0.8453218343974958, 2.2523666675625895, 0.7803684786868601, -0.3736369734746172, 0.30789131545733384, -0.47520984111450165, 0.005515232097087319, 2.2670777607950683, 0.9154408964588133}
PICK_FFT_1031 := [?]int{0, 1, 343, 515, 1030}
// FFT_4096: picks at [0, 1, 1365, 2048, 4095]
REF_FFT_4096 := [?]f64{4096.0, 11237558.694838203, 15707.416564577654, 2858.9753193448905, 1478.007718167703, 6.952621913595899, -2.4456154564787966, 6.904974166175976, -2.4385027303143305, -0.147298693265901, -0.5345798092661015, 0.1001534017521104, 0.19633508715239634, 7.000602231207661, -2.453753875118905}
PICK_FFT_4096 := [?]int{0, 1, 1365, 2048, 4095}
// IFFT_1000: picks at [0, 1, 333, 999]
REF_IFFT_1000 := [?]f64{1000.0, 0.669226411717455, 1.00397764735008, 0.6303414885757721, 0.4499746743319023, 0.004165512271966968, 0.0001793129645823295, 0.004479748345597005, 0.00010605187097278191, 0.0011847770051298726, 0.0016586708279783637, 0.003854260500902182, 0.0002517841195570281}
PICK_IFFT_1000 := [?]int{0, 1, 333, 999}
// IFFT_1031: picks at [0, 1, 343, 1030]
REF_IFFT_1031 := [?]f64{1031.0, 0.6687848123414193, 1.509042839951217, 1.612284341668201, 0.4584351838138073, 0.002190638829396143, 0.0008199047860305499, 0.002198911504165912, 0.000887915515478968, -0.0003706188803500354, -0.0002911186480751744, 0.0021846427425437458, 0.0007569044410153634}
PICK_IFFT_1031 := [?]int{0, 1, 343, 1030}
// RFFT_1: picks at [0]
REF_RFFT_1 := [?]f64{1.0, 0.24013262425036064, 0.0, 0.0, 0.4900332889206208, 0.4900332889206208, 0.0}
PICK_RFFT_1 := [?]int{0}
// RFFT_2: picks at [0, 1]
REF_RFFT_2 := [?]f64{2.0, 0.5478855910364415, 0.3061578656910329, 0.0, 0.6739087121502088, 0.6739087121502088, 0.0, 0.3061578656910329, 0.0}
PICK_RFFT_2 := [?]int{0, 1}
// RFFT_3: picks at [0, 1]
REF_RFFT_3 := [?]f64{2.0, 0.805276604542751, 0.31496394469184597, 0.013614937214607797, 0.8401719773781705, 0.8401719773781705, 0.0, 0.31496394469184597, 0.013614937214607797}
PICK_RFFT_3 := [?]int{0, 1}
// RFFT_8: picks at [0, 1, 4]
REF_RFFT_8 := [?]f64{5.0, 44.069525468133435, -3.532535219045468, 4.444278023919071, 6.086015856607583, 6.086015856607583, 0.0, -1.0386610638720821, 1.2200681548418673, -0.5687313177035, 0.0}
PICK_RFFT_8 := [?]int{0, 1, 4}
// RFFT_12: picks at [0, 1, 2, 6]
REF_RFFT_12 := [?]f64{7.0, 71.21521832766484, 2.6193618578933444, 2.308247482861929, 7.508438825130097, 7.508438825130097, 0.0, -2.481454230838244, -0.9065121231020354, 0.15500795970900777, 0.0647261729303672, 0.09414877421323187, 0.0}
PICK_RFFT_12 := [?]int{0, 1, 2, 6}
// RFFT_100: picks at [0, 1, 17, 50]
REF_RFFT_100 := [?]f64{51.0, 3166.5820207854676, 75.00517347213656, 7.846178216500317, 45.49487564397191, 8.346319639579333, 0.0, 3.4757769225800033, 2.319449998569052, 0.3454877754561661, -0.7830572322348982, 0.3193355777922502, 0.0}
PICK_RFFT_100 := [?]int{0, 1, 17, 50}
// RFFT_1000: picks at [0, 1, 167, 500]
REF_RFFT_1000 := [?]f64{501.0, 315297.5352145456, 283.6057767888341, -1397.9164032669748, 447.9307283270421, 54.11551227196697, 0.0, 4.117004423249595, 15.988308073569645, 0.26982744859863494, -0.2372611868285307, 1.041063940819079, 0.0}
PICK_RFFT_1000 := [?]int{0, 1, 167, 500}
// RFFT_1024: picks at [0, 1, 171, 512]
REF_RFFT_1024 := [?]f64{513.0, 330902.94742780784, 1473.5537084485622, -1734.0913349227437, 502.27933994387865, 52.29607798595339, 0.0, 1.0963860445937472, 16.340594135510436, 0.3553406357175255, -0.46157290417291064, 0.1850751255540395, 0.0}
PICK_RFFT_1024 := [?]int{0, 1, 171, 512}
// RFFT_1031: picks at [0, 1, 172, 515]
REF_RFFT_1031 := [?]f64{516.0, 334551.9274313941, 850.6418413927951, -715.5167194729419, 472.23125930222216, 53.758548633107424, 0.0, 2.2097222141788246, 16.34128763833075, -0.9458694307680265, 1.021130238853569, -0.5252209546791278, 0.0008592427233720112}
PICK_RFFT_1031 := [?]int{0, 1, 172, 515}
// RFFT_4096: picks at [0, 1, 683, 2048]
REF_RFFT_4096 := [?]f64{2049.0, 5292770.118838625, 10884.915060974872, 1430.9462779376536, 1476.4519545763028, 211.7026219135959, 0.0, 6.9027881986918285, 65.19747747966888, 0.1192652702853296, 0.042507919177909304, 0.05015340175211236, 0.0}
PICK_RFFT_4096 := [?]int{0, 1, 683, 2048}
// IRFFT_12: picks at [0, 1, 4, 11]
REF_IRFFT_12 := [?]f64{12.0, 7.788314120462646, 21.24946860871131, 0.0, 1.49888185271195, 0.4731665477995489, 0.0, 0.12391617773195288, 0.0, 1.30427185967698, 0.0, 0.47693987424549317, 0.0}
PICK_IRFFT_12 := [?]int{0, 1, 4, 11}
// IRFFT_1000: picks at [0, 1, 333, 999]
REF_IRFFT_1000 := [?]f64{1000.0, 783.8494793124846, 159.76721750778046, 0.0, 1.7593465445106011, 0.9612242836583548, 0.0, 0.12993202505649182, 0.0, 0.016272638267892034, 0.0, -0.8117569208013101, 0.0}
PICK_IRFFT_1000 := [?]int{0, 1, 333, 999}
// IRFFT_1031: picks at [0, 1, 343, 1030]
REF_IRFFT_1031 := [?]f64{1031.0, 807.0270089735961, 155.90710414316374, 0.0, 1.7556346735093094, 0.36659482280636013, 0.0, 0.13374062917212823, 0.0, 0.8514040742703208, 0.0, 1.0122715282066186, 0.0}
PICK_IRFFT_1031 := [?]int{0, 1, 343, 1030}

// ---- STFT / iSTFT (librosa) on speechlike(24000, 24000); frames-major
// case A: {'n_fft': 1024, 'hop_length': 256, 'win_length': 1024, 'center': True, 'pad_mode': 'reflect'}, frames 94
// STFT_A: picks at [0, 1, 513, 5000, 20000, 47000, 48221]
REF_STFT_A := [?]f64{48222.0, 1114377.9942223732, -66.09416438273479, -154.06519923378218, 123.25115450565737, 5.094097051030537, 0.0, -5.121643582795656, -3.122502256758253e-16, 2.5500888006322775, 0.0, 9.398804182658704e-06, -4.837205889896001e-06, -2.3022508445318113e-07, 1.5963563305271267e-07, -2.713508573317598e-07, -2.8617051658394747e-07, -8.358252985020452e-05, 0.0}
PICK_STFT_A := [?]int{0, 1, 513, 5000, 20000, 47000, 48221}
// case B: {'n_fft': 1024, 'hop_length': 256, 'win_length': 800, 'center': True, 'pad_mode': 'constant'}, frames 94
// STFT_B: picks at [0, 1, 513, 5000, 20000, 47000, 48221]
REF_STFT_B := [?]f64{48222.0, 866197.5255825922, -219.12862065123264, -87.43568365124455, 97.71385112456343, 2.593910118011986, 0.0, -2.607804304380023, -0.00352514181578132, 0.7483544726658604, 0.0, -5.8666372352300655e-06, 2.2323391304368556e-06, -3.4581891347664623e-07, -1.35802115611049e-06, -4.3794592475232573e-07, -4.3153860600385324e-07, 3.864767115706476e-06, 0.0}
PICK_STFT_B := [?]int{0, 1, 513, 5000, 20000, 47000, 48221}
// case C: {'n_fft': 1000, 'hop_length': 240, 'win_length': 1000, 'center': False}, frames 96
// STFT_C: picks at [0, 1, 513, 5000, 20000, 47000, 48095]
REF_STFT_C := [?]f64{48096.0, 1109225.0484282668, -1297.056296187069, 5452.382029755338, 115.81831773623847, -0.006413235279706317, 0.0, -0.006529498408292983, 0.0007887425038682953, 0.03625439296473602, -0.10116351060003251, 1.3182491866159385e-07, 1.5716162571691172e-07, -8.259278871936004e-09, 8.093445830161992e-07, -2.794466896432294e-10, 8.707370585536941e-10, -1.0023649750121825e-10, 0.0}
PICK_STFT_C := [?]int{0, 1, 513, 5000, 20000, 47000, 48095}
// ISTFT_NATURAL: picks at [0, 1, 1000, 12345, 23807]
REF_ISTFT_NATURAL := [?]f64{23808.0, 2588.0508638236397, -6.39060625786837, 0.0, 1.013444375714443, 0.17669453841212587, 0.0, 0.21689494649740088, 0.0, 0.5619133529931882, 0.0, 0.181756855251662, 0.0, 8.247402383115243e-05, 0.0}
PICK_ISTFT_NATURAL := [?]int{0, 1, 1000, 12345, 23807}
// ISTFT_23000: picks at [0, 1, 1000, 12345, 22999]
REF_ISTFT_23000 := [?]f64{23000.0, 2588.0508338163067, -6.398083833636051, 0.0, 1.013444375714443, 0.17669453841212587, 0.0, 0.21689494649740088, 0.0, 0.5619133529931882, 0.0, 0.181756855251662, 0.0, -0.00013522463715184415, 0.0}
PICK_ISTFT_23000 := [?]int{0, 1, 1000, 12345, 22999}
// ISTFT_25000: picks at [0, 1, 1000, 24100, 24999]
REF_ISTFT_25000 := [?]f64{25000.0, 2588.0509037210886, -6.414756452995185, 0.0, 1.013444375714443, 0.17669453841212587, 0.0, 0.21689494649740088, 0.0, 0.5619133529931882, 0.0, 0.00025893158361138606, 0.0, 0.0, 0.0}
PICK_ISTFT_25000 := [?]int{0, 1, 1000, 24100, 24999}
// ENERGY_A: picks at [0, 1, 40, 93]
REF_ENERGY_A := [?]f64{94.0, 1114377.9942223728, 24312.74619110578, 0.0, 177.53145119108456, 105.46776721921373, 0.0, 114.36852475881163, 0.0, 176.13579304906492, 0.0, 0.08573834193217077, 0.0}
PICK_ENERGY_A := [?]int{0, 1, 40, 93}

// ---- mel filterbanks and log-mel (librosa, float64)
// MELFB_SLANEY: picks at [0, 5, 1000, 25000, 51299]
REF_MELFB_SLANEY := [?]f64{51300.0, 0.0459087136233801, 12.081329918575827, 0.0, 0.029450234617158143, -0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}
PICK_MELFB_SLANEY := [?]int{0, 5, 1000, 25000, 51299}
// MELFB_HTK: picks at [0, 5, 1000, 25000, 41039]
REF_MELFB_HTK := [?]f64{41040.0, 241.45805768410455, 1082.4876750412914, 0.0, 0.9993640292799684, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}
PICK_MELFB_HTK := [?]int{0, 5, 1000, 25000, 41039}
// LOGMEL: picks at [0, 1, 2000, 5000, 9399]
REF_LOGMEL := [?]f64{9400.0, 918895.2040582737, -264498.7321722357, 0.0, 11.512925464970229, -1.616489505278739, 0.0, -1.4412350254917707, 0.0, -9.377850790993836, 0.0, -9.683027500379316, 0.0, -11.512925464970229, 0.0}
PICK_LOGMEL := [?]int{0, 1, 2000, 5000, 9399}

// ---- YIN / pYIN (librosa) on glide(24000)
REF_YIN := [?]f64{185.62676646124, 121.09438032184067, 121.30806135561933, 122.30519670653169, 123.39850256384942, 124.20570664571115, 125.32727689950667, 126.42914646471029, 127.23061872533347, 128.4083666192993, 129.46986022358416, 130.29369562990445, 131.713698142871, 132.52331986575803, 133.77058549244938, 134.775546538799, 135.6582574805694, 137.03664397811605, 137.8505770991569, 139.29879889300872, 140.1137487289324, 141.56518198394085, 142.3877158354704, 143.84718073335867, 144.68982675125167, 146.13202522264424, 147.2694102866117, 148.41486222022525, 149.82624322825933, 150.71659286804405, 152.18001044742581, 153.32087887793878, 154.48881881365003, 155.9389925190715, 157.10806673562215, 158.27640571364645, 159.7322626252377, 160.91773457041748, 162.11737093514867, 163.564174333586, 164.74022681097838, 166.21534670575838, 167.6476259699477, 168.8747356314578, 170.23298507013044, 171.5397710348277, 173.037019259259, 174.53333858447928, 176.02221309354735, 177.29385735768255, 178.71224635602297, 179.93302024093006, 181.42017149316885, 182.9232132485936, 184.43356079542312, 185.9428285031687, 187.45474459433566, 188.97293835431734, 190.49319254341302, 192.0119082814882, 193.54037404897662, 195.08235597870976, 196.87293140597816, 198.44612602638347, 200.1983695890226, 201.80510504335675, 203.33972138742155, 204.87987874867062, 206.69198719188694, 208.27677224153084, 210.02625670225063, 211.68332531972695, 213.5245501011319, 215.10094138531684, 216.90061757608188, 218.57489977535482, 219.6736445891092, 800.0, 800.0, 800.0, 800.0, 800.0, 800.0, 800.0, 800.0, 800.0, 800.0, 800.0, 800.0, 800.0, 800.0, 800.0, 800.0, 800.0}
// unvoiced frames (NaN in librosa) as -1
REF_PYIN_F0 := [?]f64{-1, 121.29428889978496, 121.29428889978496, 121.9969395672486, 123.4144757235675, 124.12940850835416, 125.57172276022992, 126.29915234996876, 127.03079589645196, 128.5068226458765, 129.25125509628117, 130.0, 131.51052723924994, 132.2723599733492, 133.80929076365396, 134.5844400993791, 135.36407982952485, 136.93693467412865, 137.7302022667084, 139.33055012971812, 140.13768379557115, 141.7660052464835, 142.58724736030138, 144.24403136881983, 145.07962854192903, 145.9200662802185, 147.61557577921405, 148.4707041104003, 150.19585059339548, 151.06592630451914, 151.9410423129619, 153.70651218352927, 154.59692495035372, 155.49249582586248, 157.29923159850804, 158.21045677717683, 160.04877373483913, 160.97592684906726, 161.90845090664698, 163.7897364863335, 164.73856077731807, 166.65273064969477, 167.61814009714527, 168.58914210463126, 170.54805357686834, 171.53602840047625, 173.52918104210445, 174.53442536143424, 175.5454930018647, 177.5852333780714, 178.6139741695516, 179.64867439581087, 181.73609144327253, 182.78887791090543, 184.9127823656466, 185.98397121658357, 187.0613654014066, 189.23491376948436, 190.3311404729313, 192.54268179725335, 193.6580702059513, 194.7799199939686, 197.04315364635175, 198.18461302324906, 200.48740730303228, 201.6488190383855, 202.8169587634771, 205.1735783080468, 206.36213675586595, 208.75994928447787, 209.96928336801093, 211.18562305262122, 213.63948179230545, 214.87708272009507, 217.37383415501247, 218.63306796596578, 219.8995964441766, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1}
REF_PYIN_VOICED := [?]bool{false, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false}
REF_PYIN_VPROB := [?]f64{0.01, 0.020317628556360583, 1.0, 1.0, 1.0, 0.9999999999999999, 1.0, 0.9999999999999999, 1.0, 0.9999999999999999, 1.0, 0.9999999999999999, 1.0, 1.0, 1.0, 1.0, 0.9999999999999999, 1.0, 0.9999999999999999, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.9999999999999999, 1.0, 1.0, 1.0, 1.0, 0.9999999999999998, 0.9999999999999998, 1.0, 0.9999999999999998, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.9999999999999998, 1.0, 0.9999999999999998, 0.9999999999999998, 1.0, 0.9999999999999998, 0.9999999999999999, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.3721358982975087, 0.05607139544589262, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}

// ---- Griffin-Lim (librosa, init=None, momentum 0.99, reflect) on speechlike(12000, 24000)
// n_iter 8: spectral convergence 0.2628835957373835
REF_GL_SC_8 :: 0.2628835957373835
// GL_8: picks at [0, 1, 3000, 6000, 11775]
REF_GL_8 := [?]f64{11776.0, 639.9654133614187, 2.8707990747835037, 0.0, 0.9169158121249898, 0.33210042387113126, 0.0, 0.28645461292565744, 0.0, 0.20296271735831903, 0.0, -0.027747562677328586, 0.0, 0.0007315721425141629, 0.0}
PICK_GL_8 := [?]int{0, 1, 3000, 6000, 11775}
// n_iter 32: spectral convergence 0.09687721310607632
REF_GL_SC_32 :: 0.09687721310607632
// GL_32: picks at [0, 1, 3000, 6000, 11775]
REF_GL_32 := [?]f64{11776.0, 684.186288616096, 5.206487802637815, 0.0, 0.8336214937715299, 0.5713436524582771, 0.0, 0.5517115530154229, 0.0, -0.1063543411156281, 0.0, -0.029338241265618157, 0.0, 0.000702140011426388, 0.0}
PICK_GL_32 := [?]int{0, 1, 3000, 6000, 11775}

// ---- DTW (librosa.sequence.dtw, Euclidean) and MCD
REF_DTW_COST :: 3.7954456546449697
REF_DTW_PATH := [?]int{0, 0, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 4, 6, 5, 7, 6, 8, 7, 9, 8, 10, 8, 11, 9, 12, 10, 13, 10, 14, 11, 15, 12, 16, 13, 17, 14, 18, 14, 19, 15, 20, 16, 21, 17, 22, 17, 23, 18, 24, 19, 25, 20, 26, 20, 27, 21, 28, 22, 29, 22, 30, 23, 31, 24, 32, 25, 33, 26, 34, 26, 35, 27, 36, 28, 37, 29, 38, 29, 39, 30, 40, 31, 41, 31, 42, 32, 43, 33, 44, 34, 45, 35, 46, 35, 47, 36, 48, 37, 49, 38, 50, 38, 51, 39, 52, 39, 53, 39, 54}
REF_MCD :: 118.14774736008862
REF_MCD_PATH_LEN :: 52
// MCEP: picks at [0, 1, 24, 500, 1174]
REF_MCEP := [?]f64{1175.0, 425101.1143626203, -12041.049836682823, 0.0, 111.99730555444525, -35.0092155832346, 0.0, 10.8478643296726, 0.0, -1.379664170076099, 0.0, -97.01657547392662, 0.0, -1.0334539298653573, 0.0}
PICK_MCEP := [?]int{0, 1, 24, 500, 1174}

// Reference values: python tools/ref/mel_inverse_ref.py (librosa 0.10.2.post1, numpy).
REF_PINV_SUM :: 11872.188721160686
REF_PINV_SQ :: 477822.76764929376
REF_PINV_ROW_100 := [?]f64{-4.4305415641535423e-16, 6.237353154862977e-16, 9.59188417005602e-16, -6.035877506674886e-16, 2.8930652308193357e-16, -6.308328758054562e-18, -1.64144547265034e-15, 2.222656910593707e-15, -1.4030469058209914e-15, 2.1753059841742427e-15, -4.723180025512592e-16, 5.878402219128054e-16, -1.2956089508274844e-16, -7.017333976728067e-16, 9.557617650540917e-16, 2.3751248266960173e-16, 2.405837951688925e-16, -1.9365108491745823e-16, 2.3554832602298053e-16, -1.0021078864399832e-17, 7.889710816834802e-16, -5.912987414820978e-17, -3.890988623962937e-16, 6.8300095806535825e-16, -1.3997909449584343e-16, 1.295886470657804e-15, -6.872732051249939e-15, 3.212495410530934e-14, -1.1323129979964212e-13, 3.903130907784845e-13, -1.4609508225584977e-12, 4.831486067558399e-12, -1.8838917144128927e-11, 9.85011444348843e-11, -3.187743168504893e-10, 9.644884198383789e-10, -3.438262104931861e-09, 1.4496895108889072e-08, -6.387539059382628e-08, 2.609487275303191e-07, -9.429971606004653e-07, 3.1722810791511104e-06, -1.1925499756120056e-05, 5.0569884716355856e-05, -0.0001875457714334827, 0.0007204485134372675, -0.0025851617249882564, 0.010616623476017923, -0.0430460971132054, 0.1613510969839807, -0.6015881195312559, 2.396185879141527, -9.868928709843082, 36.787309363495815, -6.896969310669633, 1.8248780078001006, -0.5058188013079343, 0.14435462430584123, -0.04079148294918435, 0.011082053116257517, -0.0030073454421776064, 0.0008299685340807555, -0.00023255978294018384, 6.392105536866836e-05, -1.7439835156649166e-05, 4.8345268910126634e-06, -1.3338336246158288e-06, 3.6730356153641306e-07, -9.796737970958976e-08, 2.5672091646024874e-08, -6.8929241401927455e-09, 1.8979843751439615e-09, -5.169953852290371e-10, 1.374187325503457e-10, -3.673460716993311e-11, 1.005179301133725e-11, -2.7103278605360804e-12, 7.212765327425817e-13, -1.9452343406589618e-13, 5.4295352853994244e-14, -1.826506409206941e-14, 3.126685060796544e-15, -4.362344249405729e-15, -3.0366570693912665e-15, 1.4718425022911242e-15, 2.7647091222583293e-17, 3.4578851235035608e-15, 1.1568747415421512e-15, 1.8685832081990364e-15, -1.8235656131254414e-15, 1.2235044529962726e-15, 2.0800990106994934e-15, 7.874327136107572e-16, 2.548289828094298e-16, 1.113335312266565e-15, -2.077919916028649e-15, 4.487961041711923e-15, -4.197795496231707e-16, -7.182480981098466e-16, 1.2750208984872813e-15}
REF_MEL_INV_MAG_SUM :: 195.25784602440552
REF_MEL_INV_MAG_ZEROS :: 2

// The pseudo-inverse of the 100-band filterbank against numpy.linalg.pinv,
// and the magnitude it gives for a log-mel frame.
mel_inverse_test :: proc() {
	fmt.println("mel_inverse_test: mel filterbank pseudo-inverse against numpy.linalg.pinv")
	cfg := dsp.MEL_24K
	fb := dsp.mel_filterbank(cfg.sample_rate, cfg.stft.n_fft, cfg.n_mels, cfg.fmin, cfg.fmax, cfg.scale, cfg.norm, context.temp_allocator)
	pinv, ok := dsp.mel_pseudo_inverse(fb, context.temp_allocator)
	check(ok, "pseudo-inverse failed")
	if !ok {return}
	sum, sq := 0.0, 0.0
	for v in pinv {
		sum += v
		sq += v * v
	}
	big := 0.0
	for v in REF_PINV_ROW_100 {big = max(big, abs(v))}
	row := 0.0
	for v, m in REF_PINV_ROW_100 {row = max(row, abs(pinv[100 * cfg.n_mels + m] - v) / big)}
	d_sum, d_sq := abs(sum - REF_PINV_SUM) / REF_PINV_SUM, abs(sq - REF_PINV_SQ) / REF_PINV_SQ
	check(d_sum < 1e-10 && d_sq < 1e-10 && row < 1e-10, "pinv: sum %.2e, squares %.2e, row 100 %.2e (relative)", d_sum, d_sq, row)
	lm := dsp.Mel_Spectrogram{data = make([]f64, cfg.n_mels, context.temp_allocator), frames = 1, n_mels = cfg.n_mels}
	for &v, m in lm.data {v = math.sin(0.13 * f64(m)) - 3 - 0.02 * f64(m)}
	mag := dsp.mel_to_magnitude(lm, pinv, fb.bins, context.temp_allocator)
	msum, zeros := 0.0, 0
	for v in mag {
		msum += v
		zeros += v == 0 ? 1 : 0
	}
	d_mag := abs(msum - REF_MEL_INV_MAG_SUM) / REF_MEL_INV_MAG_SUM
	check(d_mag < 1e-10 && zeros == REF_MEL_INV_MAG_ZEROS, "magnitude sum %.2e (relative), %d zeros (numpy %d)", d_mag, zeros, REF_MEL_INV_MAG_ZEROS)
	fmt.printfln("    pinv within %.1e (sum), %.1e (squares), %.1e (row 100); magnitude within %.1e", d_sum, d_sq, row, d_mag)
}

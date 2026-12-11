package main

import data "../skald/data"
import dsp "../skald/dsp"
import speaker "../skald/speaker"
import "core:fmt"
import "core:math"
import "core:path/filepath"

// A dev-clean utterance (6.8 s) for the augmentation references.
AUGMENT_TEST_UTTERANCE :: "1272/128104/1272_128104_000003_000002.wav"

// The S9 mel-domain augmentation against the same done on audio, with a real
// dev-clean utterance (scaled to -30 dBFS): channel EQ (the band gains
// interpolated over frequency and applied as a aug_filter), white noise mixed at
// 10 dB SNR, reverberation through a synthetic room response (direct sound
// plus an exponentially decaying Gaussian tail of the same RT60 and DRR). Each
// approximation must be much closer to the log-mel of the processed audio
// than the clean log-mel is. augment_window keeps the energy and the floor.
speaker_augment_data_test :: proc() {
	fmt.println("speaker_augment_data_test: mel-domain reverberation, noise and channel EQ against the same done on audio")
	cfg := speaker.ENCODER_BASE
	mc := speaker.mel_config(cfg)
	sr := f64(cfg.sample_rate)
	F := cfg.n_mels
	r := data.Split_Mix{42}

	root, rok := data.libritts_r_dir("dev-clean", context.temp_allocator)
	if !rok {
		check(false, "LibriTTS-R dev-clean not found under the data root (set SKALD_DATA; see README, Data)")
		return
	}
	path := filepath.join({root, AUGMENT_TEST_UTTERANCE}, context.temp_allocator) or_else ""
	speech, ok := data.load_mono(path, cfg.sample_rate, context.temp_allocator)
	check(ok, "cannot read %s", path)
	if !ok {return}
	sq := 0.0
	for v in speech {sq += v * v}
	gain := math.pow(10, cfg.level_db / 20) / math.sqrt(sq / f64(len(speech)))
	for &v in speech {v *= gain}
	clean := dsp.log_mel_spectrogram(speech, mc, context.temp_allocator).data

	// channel EQ
	{
		g := make([]f64, F, context.temp_allocator)
		// a 12 dB tilt and a 3 dB ripple
		for &v, m in g {
			x := f64(m) / f64(F - 1)
			v = 12 * (x - 0.5) + 3 * math.cos(3 * math.PI * x)
		}
		centres := make([]f64, F, context.temp_allocator)
		lo, hi := dsp.hz_to_mel(0, mc.scale), dsp.hz_to_mel(sr / 2, mc.scale)
		for &c, m in centres {c = dsp.mel_to_hz(lo + f64(m + 1) * (hi - lo) / f64(F + 1), mc.scale)}
		n := aug_fft_size(len(speech))
		gains := make([]f64, n / 2 + 1, context.temp_allocator)
		for &v, k in gains {v = math.pow(10, aug_interpolate(centres, g, f64(k) * sr / f64(n)) / 20)}
		want := dsp.log_mel_spectrogram(aug_filter(speech, n, gains), mc, context.temp_allocator).data
		got := aug_clone(clean)
		speaker.augment_eq(got, g)
		aug_compare("channel EQ (12 dB tilt, 3 dB ripple)", got, want, clean, 0.25)
	}

	// white noise at 10 dB SNR, with the noise's own log-mel
	{
		noise := make([]f64, len(speech), context.temp_allocator)
		ns := 0.0
		for &v in noise {
			v = aug_gauss(&r)
			ns += v * v
		}
		k := math.sqrt(sq * gain * gain / ns / 10)
		mixed := make([]f64, len(speech), context.temp_allocator)
		for &v, i in noise {
			v *= k
			mixed[i] = speech[i] + v
		}
		N := dsp.mel_spectrogram(noise, mc, context.temp_allocator).data
		pc, pn := 0.0, 0.0
		for v in clean {pc += math.exp(2 * v)}
		for v in N {pn += v * v}
		want := dsp.log_mel_spectrogram(mixed, mc, context.temp_allocator).data
		got := aug_clone(clean)
		speaker.augment_add_noise(got, N, 10 * math.log10(pc / pn))
		aug_compare("noise at 10 dB SNR", got, want, clean, 0.35)
	}

	// reverberation: RT60 0.5 s, DRR 3 dB
	{
		rt60, drr := 0.5, 3.0
		h := make([]f64, int(1.2 * rt60 * sr), context.temp_allocator)
		tail := 0.0
		for &v, i in h[1:] {
			v = math.exp(-6.9 * f64(i + 1) / (rt60 * sr)) * aug_gauss(&r)
			tail += v * v
		}
		s := math.sqrt(math.pow(10, -drr / 10) / tail)
		for &v in h[1:] {v *= s}
		h[0] = 1
		want := dsp.log_mel_spectrogram(aug_convolve(speech, h), mc, context.temp_allocator).data
		got := aug_clone(clean)
		speaker.augment_reverb(got, F, rt60, drr, f64(cfg.hop) / sr)
		aug_compare("reverberation (RT60 0.5 s, DRR 3 dB)", got, want, clean, 0.35)
	}

	// augment_window: energy and floor kept, context frames read, untouched
	// windows exact
	{
		T, ctx := cfg.frames, speaker.AUGMENT_CONTEXT
		pa := speaker.augmenter_make(cfg, {})
		defer speaker.augmenter_destroy(&pa)
		pa.cfg = speaker.AUGMENT_DEFAULT
		pa.cfg.p = 1
		seen: speaker.Augment_Kinds
		worst := 0.0
		floor_ok := true
		for trial in 0 ..< 40 {
			L := aug_clone(clean[:(ctx + T) * F])
			before := 0.0
			for v in L[ctx * F:] {before += math.exp(2 * v)}
			kinds := speaker.augment_window(&pa, L, ctx, &r)
			check(kinds != {}, "trial %d: nothing applied at p = 1", trial)
			seen += kinds
			after := 0.0
			for v in L[ctx * F:] {
				after += math.exp(2 * v)
				floor_ok &&= v >= math.ln(cfg.mel_floor)
			}
			worst = max(worst, abs(after / before - 1))
		}
		check(seen == {.Reverb, .Noise, .EQ}, "40 windows used %v", seen)
		check(worst < 1e-6 && floor_ok, "energy changed by %.2e, floor kept %v", worst, floor_ok)
		pa.cfg.p = 0
		L := aug_clone(clean[:(ctx + T) * F])
		kinds := speaker.augment_window(&pa, L, ctx, &r)
		same := kinds == {}
		for v, i in L {same &&= v == clean[i]}
		check(same, "p = 0 changed the window")
		fmt.printfln("    augment_window: all of %v used in 40 windows, energy kept within %.1e, floor kept; p = 0 leaves the window untouched", seen, worst)
	}
}

@(private = "file")
AUG_DB :: 20 / math.LN10

// Mean absolute difference (dB) of got and of clean from want; got must be
// within `ratio` of clean's difference.
@(private = "file")
aug_compare :: proc(what: string, got, want, clean: []f64, ratio: f64) {
	n := min(len(got), len(want))
	e_got, e_clean := 0.0, 0.0
	for i in 0 ..< n {
		e_got += abs(got[i] - want[i])
		e_clean += abs(clean[i] - want[i])
	}
	e_got *= AUG_DB / f64(n)
	e_clean *= AUG_DB / f64(n)
	check(len(got) == len(want) && e_got < ratio * e_clean, "%s: %d / %d values, %.2f dB from the audio version (clean: %.2f dB)", what, len(got), len(want), e_got, e_clean)
	fmt.printfln("    %s: mel approximation %.2f dB from the audio version (clean log-mel %.2f dB)", what, e_got, e_clean)
}

@(private = "file")
aug_gauss :: proc(r: ^data.Split_Mix) -> f64 {
	u := (f64(data.split_mix_next(r) >> 11) + 0.5) / (1 << 53)
	v := (f64(data.split_mix_next(r) >> 11) + 0.5) / (1 << 53)
	return math.sqrt(-2 * math.ln(u)) * math.cos(2 * math.PI * v)
}

@(private = "file")
aug_clone :: proc(x: []f64) -> []f64 {
	y := make([]f64, len(x), context.temp_allocator)
	copy(y, x)
	return y
}

@(private = "file")
aug_fft_size :: proc(n: int) -> int {
	m := 1
	for m < n {m *= 2}
	return m
}

// x filtered with the zero-phase gains of the n/2 + 1 bins of an n-point
// FFT (n >= len(x)).
@(private = "file")
aug_filter :: proc(x: []f64, n: int, gains: []f64) -> []f64 {
	p := dsp.rfft_plan_make(n, context.temp_allocator)
	buf := make([]f64, n, context.temp_allocator)
	copy(buf, x)
	X := make([]complex128, n / 2 + 1, context.temp_allocator)
	dsp.rfft(p, buf, X)
	for &v, k in X {v *= complex(gains[k], 0)}
	dsp.irfft(p, X, buf)
	return buf[:len(x)]
}

// The first len(x) samples of x * h.
@(private = "file")
aug_convolve :: proc(x, h: []f64) -> []f64 {
	n := aug_fft_size(len(x) + len(h))
	p := dsp.rfft_plan_make(n, context.temp_allocator)
	a := make([]f64, n, context.temp_allocator)
	b := make([]f64, n, context.temp_allocator)
	copy(a, x)
	copy(b, h)
	A := make([]complex128, n / 2 + 1, context.temp_allocator)
	B := make([]complex128, n / 2 + 1, context.temp_allocator)
	dsp.rfft(p, a, A)
	dsp.rfft(p, b, B)
	for &v, k in A {v *= B[k]}
	dsp.irfft(p, A, a)
	return a[:len(x)]
}

// Piecewise-linear y(x) through (xs, ys), constant beyond the ends.
@(private = "file")
aug_interpolate :: proc(xs, ys: []f64, x: f64) -> f64 {
	if x <= xs[0] {return ys[0]}
	for i in 1 ..< len(xs) {
		if x <= xs[i] {
			w := (x - xs[i - 1]) / (xs[i] - xs[i - 1])
			return ys[i - 1] + w * (ys[i] - ys[i - 1])
		}
	}
	return ys[len(ys) - 1]
}

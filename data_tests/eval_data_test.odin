package main

import audio "../skald/audio"
import data "../skald/data"
import eval "../skald/eval"
import "core:fmt"

// Reference values: python tools/ref/eval_ref.py <data root> (librosa
// 0.10.2.post1, scipy 1.10.0, numpy 1.23.5) on the utterances of
// UTTERANCES (in audio_data_test.odin).
// utterance 0 slowed to 1.1x (numpy.interp, gain 0.8) against utterance 0
REF_EVAL_SLOWED := [6]f64{28.330433208918738, 520, 13.502813830992398, 169.79696832676865, 287, 0.06153846153846154} // MCD, path length, F0 RMSE Hz, cents, voiced pairs, VDE
// utterance 1 against utterance 2 (different speakers)
REF_EVAL_OTHER := [6]f64{68.22808595220333, 1074, 24.893295608259496, 211.12757158918993, 505, 0.31564245810055863}

// x stretched to round(factor * len) samples by linear interpolation
// (numpy.interp), times `gain`.
eval_stretched :: proc(x: []f64, factor, gain: f64) -> []f64 {
	n := int(f64(len(x)) * factor + 0.5)
	y := make([]f64, n, context.temp_allocator)
	for i in 0 ..< n {
		t := f64(i) * (f64(len(x)) / f64(n))
		j := int(t)
		if j >= len(x) - 1 {
			y[i] = x[len(x) - 1] * gain // numpy.interp clamps past the last point
			continue
		}
		f := t - f64(j)
		y[i] = (x[j] * (1 - f) + x[j + 1] * f) * gain
	}
	return y
}

// The per-utterance scores on real speech against librosa/numpy: the MCD
// and the DTW path exactly (they do not depend on pYIN); F0 RMSE within 1 %
// and the voicing decision error within 0.01, since pYIN's voicing on real
// speech agrees with librosa's on >= 98 % of frames, not all (see
// dsp_speech_test). The slowed copy's F0 RMSE is near 1200 log2 1.1 = 165
// cents.
eval_speech_test :: proc() {
	fmt.println("eval_speech_test: MCD-DTW, F0 RMSE and voicing error on LibriTTS-R speech against librosa/numpy")
	if _, ok := data.libritts_r_dir("dev-clean", context.temp_allocator); !ok {
		check(false, "LibriTTS-R dev-clean not found under the data root (set SKALD_DATA; see README, Data)")
		return
	}
	xs: [3][]f64
	for u, k in UTTERANCES {
		a, err := audio.wav_read(utterance_path(u.path), context.temp_allocator)
		if err != .None || a.sample_rate != 24000 {
			check(false, "%s: cannot read a 24 kHz WAV (%v)", u.stem, err)
			return
		}
		xs[k] = a.samples
	}
	Case :: struct {
		name:      string,
		synth, rec: []f64,
		ref:       [6]f64,
	}
	cases := []Case {
		{"slowed copy", eval_stretched(xs[0], 1.1, 0.8), xs[0], REF_EVAL_SLOWED},
		{"other speaker", xs[1], xs[2], REF_EVAL_OTHER},
	}
	for c in cases {
		s, ok := eval.score_audio(c.synth, c.rec, 24000)
		if !ok {
			check(false, "%s: score_audio failed", c.name)
			continue
		}
		mcd_ok := abs(s.mcd - c.ref[0]) <= 1e-9 * c.ref[0] && s.frames == int(c.ref[1])
		f0_ok := abs(s.f0_rmse_hz - c.ref[2]) <= 0.01 * c.ref[2] && abs(s.f0_rmse_cents - c.ref[3]) <= 0.01 * c.ref[3]
		vde_ok := abs(s.vde - c.ref[5]) <= 0.01
		check(mcd_ok && f0_ok && vde_ok, "%s: %v, reference %v", c.name, s, c.ref)
		fmt.printfln("    %s: MCD %.4f dB (%d frames), F0 RMSE %.3f Hz / %.2f cents, VDE %.4f; reference %.4f (%d), %.3f / %.2f, %.4f", c.name, s.mcd, s.frames, s.f0_rmse_hz, s.f0_rmse_cents, s.vde, c.ref[0], int(c.ref[1]), c.ref[2], c.ref[3], c.ref[5])
	}
}

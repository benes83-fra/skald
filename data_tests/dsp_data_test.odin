package main

import audio "../skald/audio"
import data "../skald/data"
import dsp "../skald/dsp"
import "core:encoding/endian"
import "core:fmt"
import "core:os"
import "core:path/filepath"

// Reference values: python tools/ref/dsp_data_ref.py <data root> (librosa
// 0.10.2.post1, scipy 1.10.0), on the utterances of UTTERANCES (in
// audio_data_test.odin). The script writes librosa.pyin's frames to
// <root>/derived/s2/<stem>.pyin.f64.

// log-mel summaries (see summary_error) and Griffin-Lim results:
// spectral convergence after 32 iterations, MCD-DTW (dB) against the
// original, DTW path length
REF_GL := [3][3]f64 {
	{0.06047554028766869, 3.8932030433244322, 473},
	{0.057107560803109816, 3.805241252896127, 908},
	{0.051566999855493255, 3.7014330557681405, 878},
}

// The S2 acceptance checks on real speech: pYIN against librosa.pyin
// (voicing agreement >= 98 %, F0 within 1 % on frames both call voiced),
// log-mel against librosa (1e-10 relative), and Griffin-Lim reaching
// librosa's spectral convergence after 32 iterations.
dsp_speech_test :: proc() {
	fmt.println("dsp_speech_test: pYIN, log-mel and Griffin-Lim on LibriTTS-R speech against librosa")
	if _, ok := data.libritts_r_dir("dev-clean", context.temp_allocator); !ok {
		check(false, "LibriTTS-R dev-clean not found under the data root (set SKALD_DATA; see README, Data)")
		return
	}
	logmel_refs := [3][]f64{REF_LOGMEL_0[:], REF_LOGMEL_1[:], REF_LOGMEL_2[:]}
	logmel_picks := [3][]int{PICK_LOGMEL_0[:], PICK_LOGMEL_1[:], PICK_LOGMEL_2[:]}
	total_frames, agree, both_voiced := 0, 0, 0
	worst_f0, worst_prob, worst_mel, worst_sc, worst_mcd := 0.0, 0.0, 0.0, 0.0, 0.0
	for u, k in UTTERANCES {
		a, err := audio.wav_read(utterance_path(u.path))
		if err != .None {
			check(false, "%s: wav_read failed: %v", u.stem, err)
			continue
		}
		defer audio.audio_destroy(&a)
		x := a.samples

		// pYIN
		ref, ok := read_pyin_reference(u.stem)
		if !ok {
			check(false, "%s: no pyin reference (run tools/ref/dsp_data_ref.py)", u.stem)
		} else {
			defer delete(ref)
			p, pok := dsp.pyin(x, dsp.F0_24K)
			defer dsp.pitch_destroy(&p)
			n := len(ref) / 3
			if !pok || len(p.f0) != n {
				check(false, "%s: pyin gives %d frames, librosa %d", u.stem, len(p.f0), n)
			} else {
				for t in 0 ..< n {
					rv := ref[3 * t + 1] != 0
					if p.voiced[t] == rv {
						agree += 1
					}
					if p.voiced[t] && rv {
						both_voiced += 1
						worst_f0 = max(worst_f0, abs(p.f0[t] - ref[3 * t]) / ref[3 * t])
					}
					worst_prob = max(worst_prob, abs(p.voiced_prob[t] - ref[3 * t + 2]))
				}
				total_frames += n
			}
		}

		// log-mel
		lm := dsp.log_mel_spectrogram(x)
		defer dsp.mel_spectrogram_destroy(&lm)
		e := real_error(lm.data, logmel_refs[k], logmel_picks[k])
		check(e <= 1e-10, "%s: log-mel differs from librosa by %.2e (relative)", u.stem, e)
		worst_mel = max(worst_mel, e)

		// Griffin-Lim, 32 iterations
		s := dsp.stft(x, dsp.STFT_24K)
		defer dsp.spectrogram_destroy(&s)
		mag := dsp.magnitude(s)
		defer delete(mag)
		y := dsp.griffin_lim(mag, s.frames, dsp.STFT_24K, 32)
		defer delete(y)
		sc := dsp.spectral_convergence(mag, s.frames, y, dsp.STFT_24K)
		ly := dsp.log_mel_spectrogram(y)
		defer dsp.mel_spectrogram_destroy(&ly)
		mcd, plen := dsp.mcd_dtw(lm, ly)
		check(abs(sc - REF_GL[k][0]) <= 1e-6, "%s: Griffin-Lim spectral convergence %v, librosa %v", u.stem, sc, REF_GL[k][0])
		check(abs(mcd - REF_GL[k][1]) <= 1e-4 && f64(plen) == REF_GL[k][2], "%s: MCD-DTW %v dB over %d frames, reference %v over %v", u.stem, mcd, plen, REF_GL[k][1], REF_GL[k][2])
		worst_sc = max(worst_sc, abs(sc - REF_GL[k][0]))
		worst_mcd = max(worst_mcd, abs(mcd - REF_GL[k][1]))
	}
	if total_frames > 0 {
		rate := f64(agree) / f64(total_frames)
		check(rate >= 0.98 && worst_f0 <= 0.01, "pyin: voicing agrees on %.2f %% of frames (>= 98 %%), F0 error %.2e on voiced frames (<= 1 %%)", 100 * rate, worst_f0)
		fmt.printfln("    pyin: voicing agrees on %d/%d frames, F0 within %.1e on %d frames voiced in both, voicing probability within %.1e", agree, total_frames, worst_f0, both_voiced, worst_prob)
	}
	fmt.printfln("    log-mel within %.1e of librosa; Griffin-Lim (32 iterations): spectral convergence within %.1e, MCD-DTW within %.1e dB", worst_mel, worst_sc, worst_mcd)
}

// librosa.pyin's frames for an utterance: (F0 or -1, voiced 0/1, probability) triples.
read_pyin_reference :: proc(stem: string) -> (values: []f64, ok: bool) {
	root := data.data_root(context.temp_allocator)
	path, _ := filepath.join({root, "derived", "s2", fmt.tprintf("%s.pyin.f64", stem)}, context.temp_allocator)
	bytes, err := os.read_entire_file(path, context.temp_allocator)
	if err != nil || len(bytes) % 24 != 0 {
		return nil, false
	}
	values = make([]f64, len(bytes) / 8)
	for i in 0 ..< len(values) {
		v, _ := endian.get_f64(bytes[8 * i:], .Little)
		values[i] = v
	}
	return values, true
}

// summary_error as in tests/dsp_test.odin (tools/ref/dsp_ref.summary).
real_error :: proc(y: []f64, ref: []f64, pick: []int) -> f64 {
	n := len(y)
	if f64(n) != ref[0] {
		return max(f64)
	}
	s2, s7, mx := 0.0, 0.0, 0.0
	for i in 0 ..< n {
		s2 += y[i] * y[i]
		s7 += f64(i % 7) * y[i]
		mx = max(mx, abs(y[i]))
	}
	scale := max(ref[4], 1e-300)
	e := abs(s2 - ref[1]) / max(ref[1], 1e-300)
	e = max(e, abs(s7 - ref[2]) / (scale * f64(n)), abs(mx - ref[4]) / scale)
	for idx, k in pick {
		e = max(e, abs(y[idx] - ref[5 + 2 * k]) / scale)
	}
	return e
}

// LOGMEL_0: picks at [0, 1, 2000, 30000, 47299]
REF_LOGMEL_0 := [?]f64{47300.0, 1669055.240297433, -781304.3259207696, 0.0, 11.167068248595694, -4.004676479543643, 0.0, -3.8192515219036034, 0.0, -2.679280197060812, 0.0, -2.7288241411760463, 0.0, -10.296744721525195, 0.0}
PICK_LOGMEL_0 := [?]int{0, 1, 2000, 30000, 47299}
// LOGMEL_1: picks at [0, 1, 2000, 30000, 90799]
REF_LOGMEL_1 := [?]f64{90800.0, 3421961.5162412426, -1556939.537726381, 0.0, 11.476817556055472, -4.332593974964273, 0.0, -4.126925804829386, 0.0, -2.240455668425025, 0.0, -1.0177585342214988, 0.0, -10.921814588581082, 0.0}
PICK_LOGMEL_1 := [?]int{0, 1, 2000, 30000, 90799}
// LOGMEL_2: picks at [0, 1, 2000, 30000, 87799]
REF_LOGMEL_2 := [?]f64{87800.0, 2917633.3159166286, -1403789.5511640627, 0.0, 11.512925464970229, -7.9296673836921565, 0.0, -10.384246322125689, 0.0, -2.112782879299207, 0.0, -3.6147845109568206, 0.0, -11.039527503249952, 0.0}
PICK_LOGMEL_2 := [?]int{0, 1, 2000, 30000, 87799}

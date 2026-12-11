// Package eval scores synthesised speech against recordings of the same
// sentences: spectral distance (MCD-DTW), pitch (F0 RMSE and voicing
// decision error along the same alignment), speaker similarity and the
// equal error rate with the speaker encoder, and the real-time factor. It
// also reads the benchmark lists (benchmark.odin) that fix which sentences
// are scored, so results stay comparable over time.
package eval

import audio "../audio"
import dsp "../dsp"
import "core:math"

// The rate all scores are computed at: skald's features (dsp.MEL_24K) and
// F0 frames (dsp.F0_24K) are defined at 24 kHz with the same hop of 256.
SCORE_RATE :: 24000

// Scores of one synthesised utterance against its recording.
Utterance_Scores :: struct {
	mcd:           f64, // MCD-DTW in dB (dsp.mcd_dtw: 24 cepstra of the log-mel, c0 left out)
	frames:        int, // length of the DTW path
	f0_rmse_hz:    f64, // over path pairs voiced in both (NaN if there are none)
	f0_rmse_cents: f64, // the same in cents: 1200 log2(F0 synth / F0 recording)
	voiced_pairs:  int, // path pairs voiced in both
	vde:           f64, // voicing decision error: share of path pairs voiced in one only
}

// F0 errors of `a` against `b` along an alignment path (pairs of frame
// indices of a and b): the RMSE of the F0 in Hz and in cents over the pairs
// voiced in both, and the voicing decision error, the share of pairs whose
// voicing decisions differ (Nakatani et al. 2008). The RMSEs are NaN when no
// pair is voiced in both.
f0_errors :: proc(a, b: dsp.Pitch, path: [][2]int) -> (rmse_hz, rmse_cents, vde: f64, voiced: int) {
	if len(path) == 0 {
		return math.nan_f64(), math.nan_f64(), math.nan_f64(), 0
	}
	se_hz, se_cents := 0.0, 0.0
	differ := 0
	for p in path {
		va, vb := a.voiced[p[0]], b.voiced[p[1]]
		if va != vb {
			differ += 1
			continue
		}
		if !va {continue}
		fa, fb := a.f0[p[0]], b.f0[p[1]]
		d := fa - fb
		c := 1200 * math.log2(fa / fb)
		se_hz += d * d
		se_cents += c * c
		voiced += 1
	}
	vde = f64(differ) / f64(len(path))
	if voiced == 0 {
		return math.nan_f64(), math.nan_f64(), vde, 0
	}
	return math.sqrt(se_hz / f64(voiced)), math.sqrt(se_cents / f64(voiced)), vde, voiced
}

// Scores synthesised samples against a recording, both mono at `rate`
// (resampled to SCORE_RATE when it differs): the log-mel spectrograms
// (dsp.MEL_24K) are aligned by DTW on their mel cepstra, which gives the
// MCD; pYIN (dsp.F0_24K, whose frames are the spectrogram's frames) gives
// the F0 of both, compared along the same path. False if either signal is
// too short for a frame or the rate is not usable.
score_audio :: proc(synth, recording: []f64, rate: int) -> (s: Utterance_Scores, ok: bool) {
	x, y := synth, recording
	if rate != SCORE_RATE {
		ax := audio.resample(audio.Audio{samples = synth, channels = 1, sample_rate = rate}, SCORE_RATE, context.temp_allocator) or_return
		ay := audio.resample(audio.Audio{samples = recording, channels = 1, sample_rate = rate}, SCORE_RATE, context.temp_allocator) or_return
		x, y = ax.samples, ay.samples
	}
	if len(x) == 0 || len(y) == 0 {return {}, false}
	mx := dsp.log_mel_spectrogram(x, dsp.MEL_24K, context.temp_allocator)
	defer dsp.mel_spectrogram_destroy(&mx)
	my := dsp.log_mel_spectrogram(y, dsp.MEL_24K, context.temp_allocator)
	defer dsp.mel_spectrogram_destroy(&my)
	if mx.frames == 0 || my.frames == 0 {return {}, false}
	px := dsp.pyin(x, dsp.F0_24K, allocator = context.temp_allocator) or_return
	defer dsp.pitch_destroy(&px)
	py := dsp.pyin(y, dsp.F0_24K, allocator = context.temp_allocator) or_return
	defer dsp.pitch_destroy(&py)
	if len(px.f0) != mx.frames || len(py.f0) != my.frames {return {}, false}
	path: [][2]int
	s.mcd, path = dsp.mcd_dtw_path(mx, my, allocator = context.temp_allocator)
	defer delete(path, context.temp_allocator)
	s.frames = len(path)
	s.f0_rmse_hz, s.f0_rmse_cents, s.vde, s.voiced_pairs = f0_errors(px, py, path)
	return s, true
}

// The mean of the values that are not NaN, and how many there were (NaN if
// none).
mean_of :: proc(v: []f64) -> (mean: f64, n: int) {
	sum := 0.0
	for x in v {
		if math.is_nan(x) {continue}
		sum += x
		n += 1
	}
	return n > 0 ? sum / f64(n) : math.nan_f64(), n
}

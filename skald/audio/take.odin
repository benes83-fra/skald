package audio

import "core:math"
import "core:slice"

// Checks of one recorded take (recording mode, `skald record`): is it
// clipped, loud enough above the noise, does it hold speech, and does the
// speech start and end inside the take rather than being cut off.
//
// Levels are measured on non-overlapping frames of `frame_ms`: the noise
// level is the 10th percentile of the frame RMS levels (dBFS), the speech
// level the 95th percentile, the signal-to-noise ratio their difference
// (frame levels are floored at -200 dB, so digital silence stays finite).
// Percentiles interpolate linearly between ranks (numpy's default). The
// speech span is trim_range at `trim_db` (the 40 dB of the data preparation).
Take_Limits :: struct {
	clip_level:   f64, // |sample| at or above this counts as clipped
	max_clipped:  int, // clipped samples allowed
	min_speech_db: f64, // speech level below this: too quiet
	min_snr_db:   f64, // signal-to-noise ratio below this: too noisy
	min_speech_s: f64, // shorter speech span: no speech
	edge_s:       f64, // speech this close to the start or end: probably cut off
	frame_ms:     f64,
	trim_db:      f64,
}

TAKE_LIMITS_DEFAULT :: Take_Limits {
	clip_level    = 0.999,
	max_clipped   = 0,
	min_speech_db = -35,
	min_snr_db    = 25,
	min_speech_s  = 0.5,
	edge_s        = 0.05,
	frame_ms      = 20,
	trim_db       = 40,
}

Take_Problem :: enum u8 {
	Empty, // no samples, or digital silence
	Clipped, // samples at full scale
	Too_Quiet, // speech level below min_speech_db
	Noisy, // signal-to-noise ratio below min_snr_db
	No_Speech, // speech span shorter than min_speech_s
	Cut_Start, // speech starts at the very beginning
	Cut_End, // speech runs to the very end
}

TAKE_PROBLEM_TEXT := [Take_Problem]string {
	.Empty     = "the take is empty or silent",
	.Clipped   = "the take is clipped: lower the input gain",
	.Too_Quiet = "the take is too quiet: raise the input gain or move closer",
	.Noisy     = "too much background noise",
	.No_Speech = "no speech found",
	.Cut_Start = "speech starts right at the beginning: wait a moment before speaking",
	.Cut_End   = "speech runs to the end: wait a moment before stopping",
}

Take_Report :: struct {
	seconds:                  f64,
	peak_db:                  f64, // dBFS
	speech_db, noise_db:      f64, // frame RMS percentiles, dBFS
	snr_db:                   f64,
	clipped:                  int, // samples at or above clip_level
	speech_start, speech_end: f64, // seconds
	problems:                 bit_set[Take_Problem],
}

// Checks a mono take of `rate` samples per second.
take_check :: proc(samples: []f64, rate: int, limits := TAKE_LIMITS_DEFAULT) -> (r: Take_Report) {
	n := len(samples)
	r.seconds = f64(n) / f64(rate)
	peak := 0.0
	for x in samples {
		peak = max(peak, abs(x))
		if abs(x) >= limits.clip_level {r.clipped += 1}
	}
	r.peak_db = amplitude_db(peak)
	frame := max(int(math.round(limits.frame_ms * f64(rate) / 1000)), 1)
	if n < frame || peak == 0 {
		r.problems += {.Empty}
		r.speech_db, r.noise_db, r.snr_db = r.peak_db, r.peak_db, 0
		return
	}
	levels := make([]f64, n / frame, context.temp_allocator)
	for &lv, f in levels {
		s := 0.0
		for x in samples[f * frame:][:frame] {s += x * x}
		lv = amplitude_db(max(math.sqrt(s / f64(frame)), 1e-10)) // digital silence: -200 dB
	}
	slice.sort(levels)
	r.noise_db = percentile_sorted(levels, 10)
	r.speech_db = percentile_sorted(levels, 95)
	r.snr_db = r.speech_db - r.noise_db
	a := Audio {
		samples     = samples,
		channels    = 1,
		sample_rate = rate,
	}
	params := DEFAULT_SILENCE
	params.top_db = limits.trim_db
	start, end := trim_range(a, params)
	r.speech_start, r.speech_end = f64(start) / f64(rate), f64(end) / f64(rate)

	if r.clipped > limits.max_clipped {r.problems += {.Clipped}}
	if r.speech_db < limits.min_speech_db {r.problems += {.Too_Quiet}}
	if r.snr_db < limits.min_snr_db {r.problems += {.Noisy}}
	if r.speech_end - r.speech_start < limits.min_speech_s {r.problems += {.No_Speech}}
	if r.speech_start < limits.edge_s {r.problems += {.Cut_Start}}
	if r.speech_end > r.seconds - limits.edge_s {r.problems += {.Cut_End}}
	return
}

// The p-th percentile (0..100) of sorted values, interpolating linearly
// between ranks as numpy.percentile does by default.
percentile_sorted :: proc(sorted: []f64, p: f64) -> f64 {
	if len(sorted) == 0 {return 0}
	pos := p / 100 * f64(len(sorted) - 1)
	lo := int(math.floor(pos))
	hi := min(lo + 1, len(sorted) - 1)
	return sorted[lo] + (pos - f64(lo)) * (sorted[hi] - sorted[lo])
}

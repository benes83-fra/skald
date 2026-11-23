package audio

import "core:math"

// Settings for silence detection. A frame is silent when its RMS level is more
// than `top_db` below the loudest frame of the clip. The defaults are
// librosa's (trim and split).
Silence_Params :: struct {
	top_db:       f64,
	frame_length: int,
	hop_length:   int,
}

DEFAULT_SILENCE :: Silence_Params {
	top_db       = 60,
	frame_length = 2048,
	hop_length   = 512,
}

// Which analysis frames are not silent. Frame f covers samples
// [f * hop - frame_length / 2, f * hop + frame_length / 2) of each channel,
// zero-padded at the edges; its level is the RMS of that window. With several
// channels a frame counts as non-silent if any channel is, measured against
// the loudest frame of any channel. This is librosa.effects's
// _signal_to_frame_nonsilent with ref = max, except that the RMS is computed
// in float64 (librosa uses float32); the two agree unless a frame lies within
// float32 rounding of the threshold.
nonsilent_frames :: proc(a: Audio, params := DEFAULT_SILENCE, allocator := context.allocator) -> []bool {
	n := frame_count(a)
	fl := params.frame_length
	hop := params.hop_length
	if n == 0 || fl <= 0 || hop <= 0 {
		return make([]bool, 0, allocator)
	}
	half := fl / 2
	padded := n + 2 * half
	if padded < fl {
		return make([]bool, 0, allocator)
	}
	num_frames := 1 + (padded - fl) / hop
	power := make([]f64, num_frames * a.channels, context.temp_allocator)
	defer delete(power, context.temp_allocator)

	ref := 0.0
	for c in 0 ..< a.channels {
		for f in 0 ..< num_frames {
			lo := f * hop - half
			hi := lo + fl
			s := 0.0
			for i in max(lo, 0) ..< min(hi, n) {
				x := a.samples[i * a.channels + c]
				s += x * x
			}
			p := s / f64(fl)
			power[c * num_frames + f] = p
			ref = max(ref, math.sqrt(p))
		}
	}

	AMIN_POWER :: 1e-10 // librosa amplitude_to_db: amin 1e-5, squared
	ref_db := 10 * math.log10(max(AMIN_POWER, ref * ref))
	out := make([]bool, num_frames, allocator)
	for f in 0 ..< num_frames {
		db := math.inf_f64(-1)
		for c in 0 ..< a.channels {
			// sqrt then square, as librosa goes through the RMS amplitude
			r := math.sqrt(power[c * num_frames + f])
			db = max(db, 10 * math.log10(max(AMIN_POWER, r * r)) - ref_db)
		}
		out[f] = db > -params.top_db
	}
	return out
}

// The frame range [start, end) that remains after cutting leading and trailing
// silence, as librosa.effects.trim. Silence is relative to the loudest frame,
// so a clip that is all zeros is kept whole (as librosa does); check peak()
// to reject such clips. (0, 0) for an empty clip.
trim_range :: proc(a: Audio, params := DEFAULT_SILENCE) -> (start, end: int) {
	ns := nonsilent_frames(a, params, context.temp_allocator)
	defer delete(ns, context.temp_allocator)
	first, last := -1, -1
	for v, f in ns {
		if v {
			if first < 0 {
				first = f
			}
			last = f
		}
	}
	if first < 0 {
		return 0, 0
	}
	return first * params.hop_length, min(frame_count(a), (last + 1) * params.hop_length)
}

// A copy of `a` without leading and trailing silence (see trim_range).
trim :: proc(a: Audio, params := DEFAULT_SILENCE, allocator := context.allocator) -> Audio {
	s, e := trim_range(a, params)
	return audio_slice(a, s, e, allocator)
}

// The non-silent intervals [start, end) in frames, in order, as
// librosa.effects.split.
split_on_silence :: proc(a: Audio, params := DEFAULT_SILENCE, allocator := context.allocator) -> [][2]int {
	ns := nonsilent_frames(a, params, context.temp_allocator)
	defer delete(ns, context.temp_allocator)
	n := frame_count(a)
	out := make([dynamic][2]int, allocator)
	start := -1
	for v, f in ns {
		if v && start < 0 {
			start = f
		} else if !v && start >= 0 {
			append(&out, [2]int{min(start * params.hop_length, n), min(f * params.hop_length, n)})
			start = -1
		}
	}
	if start >= 0 {
		append(&out, [2]int{min(start * params.hop_length, n), min(len(ns) * params.hop_length, n)})
	}
	return out[:]
}

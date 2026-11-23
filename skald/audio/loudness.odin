package audio

import "core:math"

// Largest absolute sample value (1.0 = full scale).
peak :: proc(a: Audio) -> f64 {
	p := 0.0
	for x in a.samples {
		p = max(p, abs(x))
	}
	return p
}

// Peak level in dBFS; -inf for silence.
peak_db :: proc(a: Audio) -> f64 {
	return amplitude_db(peak(a))
}

// Root-mean-square level over all samples of all channels, in dBFS (a full
// scale square wave is 0 dB, a full scale sine -3.01 dB); -inf for silence.
rms_db :: proc(a: Audio) -> f64 {
	if len(a.samples) == 0 {
		return math.inf_f64(-1)
	}
	s := 0.0
	for x in a.samples {
		s += x * x
	}
	return amplitude_db(math.sqrt(s / f64(len(a.samples))))
}

// Integrated loudness in LUFS after ITU-R BS.1770-4: K-weighting, mean square
// in 400 ms blocks with 75 % overlap, an absolute gate at -70 LUFS and a
// relative gate 10 LU below the gated mean. The filters and block boundaries
// follow pyloudnorm's Meter, so the values agree with it. Channels are
// weighted 1, 1, 1, 1.41, 1.41 (L, R, C, Ls, Rs).
//
// Returns -inf when every block is gated out, and false for audio shorter
// than one block or with more than five channels.
integrated_loudness :: proc(a: Audio) -> (lufs: f64, ok: bool) {
	BLOCK :: 0.4
	OVERLAP :: 0.75
	ABS_GATE :: -70.0
	CHANNEL_GAIN := [5]f64{1, 1, 1, 1.41, 1.41}

	n := frame_count(a)
	rate := f64(a.sample_rate)
	if a.channels < 1 || a.channels > 5 || a.sample_rate <= 0 || f64(n) < BLOCK * rate {
		return 0, false
	}
	step := 1.0 - OVERLAP
	length := f64(n) / rate
	num_blocks := int(round_half_even((length - BLOCK) / (BLOCK * step))) + 1

	// z[c * num_blocks + j]: mean square of K-weighted channel c in block j
	z := make([]f64, a.channels * num_blocks, context.temp_allocator)
	defer delete(z, context.temp_allocator)
	weighted := make([]f64, n, context.temp_allocator)
	defer delete(weighted, context.temp_allocator)
	shelf_b, shelf_a := rbj_biquad(.High_Shelf, 4.0, 1 / math.sqrt(f64(2)), 1500.0, rate)
	hp_b, hp_a := rbj_biquad(.High_Pass, 0.0, 0.5, 38.0, rate)
	for c in 0 ..< a.channels {
		for i in 0 ..< n {
			weighted[i] = a.samples[i * a.channels + c]
		}
		biquad_filter(weighted, shelf_b, shelf_a)
		biquad_filter(weighted, hp_b, hp_a)
		for j in 0 ..< num_blocks {
			lo := int(BLOCK * (f64(j) * step) * rate)
			hi := min(int(BLOCK * (f64(j) * step + 1) * rate), n)
			s := 0.0
			for i in lo ..< hi {
				s += weighted[i] * weighted[i]
			}
			z[c * num_blocks + j] = (1.0 / (BLOCK * rate)) * s
		}
	}

	block_loudness := make([]f64, num_blocks, context.temp_allocator)
	defer delete(block_loudness, context.temp_allocator)
	for j in 0 ..< num_blocks {
		s := 0.0
		for c in 0 ..< a.channels {
			s += CHANNEL_GAIN[c] * z[c * num_blocks + j]
		}
		block_loudness[j] = -0.691 + 10 * math.log10(s)
	}

	// gated mean over blocks passing both gates; relative gate first needs the
	// mean over blocks passing the absolute gate
	gated_loudness :: proc(z, block_loudness: []f64, channels: int, gain: [5]f64, gate: f64, strict: bool) -> f64 {
		num_blocks := len(block_loudness)
		total := 0.0
		for c in 0 ..< channels {
			s := 0.0
			count := 0
			for j in 0 ..< num_blocks {
				l := block_loudness[j]
				pass := strict ? (l > gate && l > -70.0) : l >= gate
				if pass {
					s += z[c * num_blocks + j]
					count += 1
				}
			}
			if count == 0 {
				return math.nan_f64()
			}
			total += gain[c] * (s / f64(count))
		}
		return -0.691 + 10 * math.log10(total)
	}
	relative_gate := gated_loudness(z, block_loudness, a.channels, CHANNEL_GAIN, ABS_GATE, false) - 10
	if math.is_nan(relative_gate) {
		return math.inf_f64(-1), true
	}
	lufs = gated_loudness(z, block_loudness, a.channels, CHANNEL_GAIN, relative_gate, true)
	if math.is_nan(lufs) {
		return math.inf_f64(-1), true
	}
	return lufs, true
}

// Multiplies every sample by 10^(db / 20).
apply_gain_db :: proc(a: ^Audio, db: f64) {
	g := math.pow(10, db / 20)
	for &x in a.samples {
		x *= g
	}
}

// Scales `a` so that its peak is `target_db` dBFS. False (and unchanged) for silence.
normalize_peak :: proc(a: ^Audio, target_db: f64) -> bool {
	p := peak(a^)
	if p == 0 {
		return false
	}
	apply_gain_db(a, target_db - amplitude_db(p))
	return true
}

// Scales `a` so that its integrated loudness is `target_lufs`. False (and
// unchanged) when the loudness is undefined: silence, audio shorter than
// 400 ms, more than five channels. The result may clip; follow with
// normalize_peak or check peak() if that matters.
normalize_loudness :: proc(a: ^Audio, target_lufs: f64) -> bool {
	l, ok := integrated_loudness(a^)
	if !ok || math.is_inf(l) {
		return false
	}
	apply_gain_db(a, target_lufs - l)
	return true
}

amplitude_db :: proc(x: f64) -> f64 {
	if x <= 0 {
		return math.inf_f64(-1)
	}
	return 20 * math.log10(x)
}

@(private)
Biquad_Kind :: enum {
	High_Shelf,
	High_Pass,
}

// Audio EQ Cookbook (R. Bristow-Johnson) biquads, normalised so a0 = 1,
// as pyloudnorm designs its K-weighting stages.
@(private)
rbj_biquad :: proc(kind: Biquad_Kind, gain_db, q, fc, rate: f64) -> (b, a: [3]f64) {
	A := math.pow(10, gain_db / 40.0)
	w0 := 2.0 * math.PI * (fc / rate)
	alpha := math.sin(w0) / (2.0 * q)
	cw := math.cos(w0)
	b0, b1, b2, a0, a1, a2: f64
	switch kind {
	case .High_Shelf:
		sa := 2 * math.sqrt(A) * alpha
		b0 = A * ((A + 1) + (A - 1) * cw + sa)
		b1 = -2 * A * ((A - 1) + (A + 1) * cw)
		b2 = A * ((A + 1) + (A - 1) * cw - sa)
		a0 = (A + 1) - (A - 1) * cw + sa
		a1 = 2 * ((A - 1) - (A + 1) * cw)
		a2 = (A + 1) - (A - 1) * cw - sa
	case .High_Pass:
		b0 = (1 + cw) / 2
		b1 = -(1 + cw)
		b2 = (1 + cw) / 2
		a0 = 1 + alpha
		a1 = -2 * cw
		a2 = 1 - alpha
	}
	return {b0 / a0, b1 / a0, b2 / a0}, {1, a1 / a0, a2 / a0}
}

// In-place IIR filter, transposed direct form II (as scipy.signal.lfilter),
// starting from rest.
@(private)
biquad_filter :: proc(x: []f64, b, a: [3]f64) {
	z0, z1 := 0.0, 0.0
	for &v in x {
		xin := v
		y := b[0] * xin + z0
		z0 = b[1] * xin - a[1] * y + z1
		z1 = b[2] * xin - a[2] * y
		v = y
	}
}

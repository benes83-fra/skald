package dsp

import "base:runtime"
import "core:math"

// Settings for F0 estimation (YIN and pYIN). Frame t is centred on sample
// t * hop_length (with `center`), so with frame_length = n_fft and the same
// hop the frames line up with the STFT frames.
F0_Config :: struct {
	sample_rate:  f64,
	fmin, fmax:   f64, // search range in Hz
	frame_length: int,
	win_length:   int, // integration window of the difference function; < frame_length
	hop_length:   int,
	center:       bool, // zero-pad frame_length/2 on both sides
}

// Speech at 24 kHz: 65-800 Hz, frames aligned with STFT_24K.
F0_24K :: F0_Config {
	sample_rate  = 24000,
	fmin         = 65,
	fmax         = 800,
	frame_length = 1024,
	win_length   = 512,
	hop_length   = 256,
	center       = true,
}

// Settings of pYIN's probabilistic stage (librosa.pyin's defaults).
Pyin_Params :: struct {
	n_thresholds:        int,
	beta_a, beta_b:      int, // Beta prior over the YIN thresholds (integer parameters)
	boltzmann_parameter: f64,
	resolution:          f64, // pitch bin width in semitones
	max_transition_rate: f64, // octaves per second
	switch_prob:         f64, // voiced <-> unvoiced per frame
	no_trough_prob:      f64,
}

PYIN_DEFAULTS :: Pyin_Params {
	n_thresholds        = 100,
	beta_a              = 2,
	beta_b              = 18,
	boltzmann_parameter = 2,
	resolution          = 0.1,
	max_transition_rate = 35.92,
	switch_prob         = 0.01,
	no_trough_prob      = 0.01,
}

// pYIN output per frame: F0 in Hz (NaN where unvoiced), the voicing decision
// and the probability of voicing.
Pitch :: struct {
	f0:          []f64,
	voiced:      []bool,
	voiced_prob: []f64,
	allocator:   runtime.Allocator,
}

pitch_destroy :: proc(p: ^Pitch) {
	context.allocator = p.allocator
	delete(p.f0)
	delete(p.voiced)
	delete(p.voiced_prob)
	p^ = {}
}

f0_frame_count :: proc(n: int, cfg: F0_Config) -> int {
	padded := cfg.center ? n + 2 * (cfg.frame_length / 2) : n
	if padded < cfg.frame_length {
		return 0
	}
	return 1 + (padded - cfg.frame_length) / cfg.hop_length
}

// Checks the settings as librosa does: 0 < fmin < fmax <= Nyquist,
// win_length < frame_length, and room for the shortest period.
f0_config_valid :: proc(cfg: F0_Config) -> bool {
	if cfg.fmax > cfg.sample_rate / 2 || cfg.fmin >= cfg.fmax || cfg.fmin <= 0 {
		return false
	}
	if cfg.win_length >= cfg.frame_length || cfg.hop_length <= 0 {
		return false
	}
	return f64(cfg.frame_length - cfg.win_length - 1) > math.floor(cfg.sample_rate / cfg.fmax)
}

// YIN (de Cheveigné and Kawahara 2002) as librosa.yin: per frame the first
// trough of the cumulative mean normalised difference below
// `trough_threshold`, else the global minimum, refined by parabolic
// interpolation. Returns one F0 per frame; false if the settings are invalid.
yin :: proc(x: []f64, cfg: F0_Config, trough_threshold := 0.1, allocator := context.allocator) -> (f0: []f64, ok: bool) {
	if !f0_config_valid(cfg) {
		return nil, false
	}
	d := yin_frames(x, cfg, context.temp_allocator)
	defer yin_frames_destroy(&d)
	f0 = make([]f64, d.frames, allocator)
	for t in 0 ..< d.frames {
		row := d.values[t * d.periods:(t + 1) * d.periods]
		shifts := d.shifts[t * d.periods:(t + 1) * d.periods]
		best := -1
		for p in 0 ..< d.periods {
			is_trough := p == 0 ? row[0] < row[1] : p == d.periods - 1 ? row[p] < row[p - 1] : row[p] < row[p - 1] && row[p] <= row[p + 1]
			if is_trough && row[p] < trough_threshold {
				best = p
				break
			}
		}
		if best < 0 {
			best = 0
			for p in 1 ..< d.periods {
				if row[p] < row[best] {
					best = p
				}
			}
		}
		f0[t] = cfg.sample_rate / (f64(d.min_period + best) + shifts[best])
	}
	return f0, true
}

// Probabilistic YIN (Mauch and Dixon 2014) as librosa.pyin: YIN troughs
// weighted over a Beta-distributed set of thresholds give per-frame pitch
// candidates; a hidden Markov model over pitch bins (width
// `params.resolution` semitones) and a voiced/unvoiced state, decoded with
// Viterbi, picks the track. False if the settings are invalid.
pyin :: proc(x: []f64, cfg: F0_Config, params := PYIN_DEFAULTS, allocator := context.allocator) -> (result: Pitch, ok: bool) {
	if !f0_config_valid(cfg) || params.n_thresholds < 1 {
		return {}, false
	}
	d := yin_frames(x, cfg, context.temp_allocator)
	defer yin_frames_destroy(&d)
	n_frames := d.frames
	result = Pitch {
		f0          = make([]f64, n_frames, allocator),
		voiced      = make([]bool, n_frames, allocator),
		voiced_prob = make([]f64, n_frames, allocator),
		allocator   = allocator,
	}
	if n_frames == 0 {
		return result, true
	}

	// prior over thresholds: differences of the Beta CDF on linspace(0, 1, n + 1)
	nt := params.n_thresholds
	thresholds := make([]f64, nt + 1, context.temp_allocator)
	defer delete(thresholds, context.temp_allocator)
	beta_probs := make([]f64, nt, context.temp_allocator)
	defer delete(beta_probs, context.temp_allocator)
	step := 1.0 / f64(nt)
	prev_cdf := 0.0
	for i in 0 ..= nt {
		thresholds[i] = i == nt ? 1 : f64(i) * step
		c := beta_cdf_int(thresholds[i], params.beta_a, params.beta_b)
		if i > 0 {
			beta_probs[i - 1] = c - prev_cdf
		}
		prev_cdf = c
	}

	bins_per_semitone := int(math.ceil(1.0 / params.resolution))
	n_bins := int(math.floor(12 * f64(bins_per_semitone) * math.log2(cfg.fmax / cfg.fmin))) + 1
	n_states := 2 * n_bins

	// observation probabilities, state-major per frame: obs[t * n_states + s]
	obs := make([]f64, n_frames * n_states, context.temp_allocator)
	defer delete(obs, context.temp_allocator)
	probs := make([]f64, d.periods, context.temp_allocator)
	defer delete(probs, context.temp_allocator)
	troughs := make([dynamic]int, context.temp_allocator)
	defer delete(troughs)
	for t in 0 ..< n_frames {
		row := d.values[t * d.periods:(t + 1) * d.periods]
		pyin_frame_probs(row, thresholds, beta_probs, params, probs, &troughs)
		o := obs[t * n_states:(t + 1) * n_states]
		for p in 0 ..< d.periods {
			if probs[p] == 0 {
				continue
			}
			period := f64(d.min_period + p) + d.shifts[t * d.periods + p]
			f := cfg.sample_rate / period
			b := round_half_even(12 * f64(bins_per_semitone) * math.log2(f / cfg.fmin))
			bin := int(clamp(b, 0, f64(n_bins))) // librosa clips to n_bins, one past the voiced range
			o[bin] = probs[p] // a later candidate in the same bin wins, as in librosa
		}
		v := 0.0
		for s in 0 ..< n_bins {
			v += o[s]
		}
		v = clamp(v, 0, 1)
		result.voiced_prob[t] = v
		for s in n_bins ..< n_states {
			o[s] = (1 - v) / f64(n_bins)
		}
	}

	// transitions: a triangular local pitch window, times a voicing switch
	max_semitones := round_half_even(params.max_transition_rate * 12 * f64(cfg.hop_length) / cfg.sample_rate)
	width := int(max_semitones) * bins_per_semitone + 1
	local := transition_local_triangle(n_bins, width, context.temp_allocator)
	defer delete(local, context.temp_allocator)
	TINY :: 2.2250738585072014e-308
	// log_trans_t[j * n_states + i] = log(T[i, j] + tiny), transposed for the inner loop
	log_trans_t := make([]f64, n_states * n_states, context.temp_allocator)
	defer delete(log_trans_t, context.temp_allocator)
	stay := 1 - params.switch_prob
	for a in 0 ..< 2 {
		for b in 0 ..< 2 {
			sw := a == b ? stay : params.switch_prob
			for i in 0 ..< n_bins {
				for j in 0 ..< n_bins {
					log_trans_t[(b * n_bins + j) * n_states + a * n_bins + i] = math.ln(sw * local[i * n_bins + j] + TINY)
				}
			}
		}
	}

	states := viterbi_dense(obs, log_trans_t, n_frames, n_states, n_bins, context.temp_allocator)
	defer delete(states, context.temp_allocator)
	for t in 0 ..< n_frames {
		s := states[t]
		result.voiced[t] = s < n_bins
		if result.voiced[t] {
			result.f0[t] = cfg.fmin * math.pow(2, f64(s % n_bins) / (12 * f64(bins_per_semitone)))
		} else {
			result.f0[t] = math.nan_f64()
		}
	}
	return result, true
}

// Viterbi decoding as librosa.sequence.viterbi with p_init uniform over the
// unvoiced states; ties go to the lowest state index.
@(private)
viterbi_dense :: proc(obs, log_trans_t: []f64, n_frames, n_states, n_bins: int, allocator := context.allocator) -> []int {
	TINY :: 2.2250738585072014e-308
	value := make([]f64, n_states, context.temp_allocator)
	defer delete(value, context.temp_allocator)
	next := make([]f64, n_states, context.temp_allocator)
	defer delete(next, context.temp_allocator)
	ptr := make([]u16, n_frames * n_states, context.temp_allocator)
	defer delete(ptr, context.temp_allocator)
	for s in 0 ..< n_states {
		p_init := s < n_bins ? 0.0 : 1.0 / f64(n_bins)
		value[s] = math.ln(obs[s] + TINY) + math.ln(p_init + TINY)
	}
	for t in 1 ..< n_frames {
		for j in 0 ..< n_states {
			col := log_trans_t[j * n_states:(j + 1) * n_states]
			best := 0
			best_v := value[0] + col[0]
			for i in 1 ..< n_states {
				v := value[i] + col[i]
				if v > best_v {
					best_v = v
					best = i
				}
			}
			ptr[t * n_states + j] = u16(best)
			next[j] = math.ln(obs[t * n_states + j] + TINY) + best_v
		}
		value, next = next, value
	}
	states := make([]int, n_frames, allocator)
	best := 0
	for s in 1 ..< n_states {
		if value[s] > value[best] {
			best = s
		}
	}
	states[n_frames - 1] = best
	for t := n_frames - 2; t >= 0; t -= 1 {
		states[t] = int(ptr[(t + 1) * n_states + states[t + 1]])
	}
	return states
}

// Per-period probabilities of one frame (librosa's __pyin_helper).
@(private)
pyin_frame_probs :: proc(row, thresholds, beta_probs: []f64, params: Pyin_Params, probs: []f64, troughs: ^[dynamic]int) {
	n := len(row)
	for &p in probs {
		p = 0
	}
	clear(troughs)
	for p in 0 ..< n {
		is_trough: bool
		if p == 0 {
			is_trough = n > 1 && row[0] < row[1]
		} else if p == n - 1 {
			is_trough = row[p] < row[p - 1]
		} else {
			is_trough = row[p] < row[p - 1] && row[p] <= row[p + 1]
		}
		if is_trough {
			append(troughs, p)
		}
	}
	if len(troughs) == 0 {
		return
	}
	nt := len(beta_probs)
	lambda := params.boltzmann_parameter
	// for each threshold k: troughs below thresholds[k + 1], ranked by position
	for k in 0 ..< nt {
		thr := thresholds[k + 1]
		count := 0
		for p in troughs {
			if row[p] < thr {
				count += 1
			}
		}
		if count == 0 {
			continue
		}
		fact := (1 - math.exp(-lambda)) / (1 - math.exp(-lambda * f64(count)))
		rank := 0
		for p in troughs {
			if row[p] < thr {
				probs[p] += fact * math.exp(-lambda * f64(rank)) * beta_probs[k]
				rank += 1
			}
		}
	}
	// the global minimum also takes the prior mass of thresholds it does not pass
	gmin := troughs[0]
	for p in troughs {
		if row[p] < row[gmin] {
			gmin = p
		}
	}
	below := 0
	for k in 0 ..< nt {
		if !(row[gmin] < thresholds[k + 1]) {
			below += 1
		}
	}
	mass := 0.0
	for k in 0 ..< below {
		mass += beta_probs[k]
	}
	probs[gmin] += params.no_trough_prob * mass
}

// librosa.sequence.transition_local(n, width, window = 'triangle', wrap = False),
// row-major [from * n + to].
@(private)
transition_local_triangle :: proc(n, width: int, allocator := context.allocator) -> []f64 {
	out := make([]f64, n * n, allocator)
	win := triangle_window(width, context.temp_allocator)
	defer delete(win, context.temp_allocator)
	padded := pad_center(win, n, context.temp_allocator)
	defer delete(padded, context.temp_allocator)
	for i in 0 ..< n {
		row := out[i * n:(i + 1) * n]
		shift := n / 2 + i + 1
		for k in 0 ..< n {
			row[(k + shift) % n] = padded[k]
		}
		for k in min(n, i + width / 2 + 1) ..< n {
			row[k] = 0
		}
		for k in 0 ..< max(0, i - width / 2) {
			row[k] = 0
		}
		s := 0.0
		for v in row {
			s += v
		}
		for &v in row {
			v /= s
		}
	}
	return out
}

// The cumulative mean normalised difference function of every frame, for
// periods min_period ..= max_period, with parabolic-interpolation shifts.
@(private)
Yin_Frames :: struct {
	values:     []f64, // values[t * periods + p], period = min_period + p
	shifts:     []f64,
	frames:     int,
	periods:    int,
	min_period: int,
	allocator:  runtime.Allocator,
}

@(private)
yin_frames_destroy :: proc(d: ^Yin_Frames) {
	delete(d.values, d.allocator)
	delete(d.shifts, d.allocator)
}

// librosa's _cumulative_mean_normalized_difference and _parabolic_interpolation.
@(private)
yin_frames :: proc(x: []f64, cfg: F0_Config, allocator := context.allocator) -> Yin_Frames {
	fl := cfg.frame_length
	W := cfg.win_length
	min_period := int(math.floor(cfg.sample_rate / cfg.fmax))
	max_period := min(int(math.ceil(cfg.sample_rate / cfg.fmin)), fl - W - 1)
	periods := max_period - min_period + 1
	frames := f0_frame_count(len(x), cfg)
	d := Yin_Frames {
		values     = make([]f64, frames * periods, allocator),
		shifts     = make([]f64, frames * periods, allocator),
		frames     = frames,
		periods    = periods,
		min_period = min_period,
		allocator  = allocator,
	}
	if frames == 0 {
		return d
	}
	y := cfg.center ? pad_signal(x, fl / 2, fl / 2, .Constant, context.temp_allocator) : x
	defer if cfg.center {
		delete(y, context.temp_allocator)
	}
	plan := rfft_plan_make(fl, context.temp_allocator)
	defer rfft_plan_destroy(plan)
	bins := fl / 2 + 1
	A := make([]complex128, bins, context.temp_allocator)
	defer delete(A, context.temp_allocator)
	B := make([]complex128, bins, context.temp_allocator)
	defer delete(B, context.temp_allocator)
	rev := make([]f64, fl, context.temp_allocator)
	defer delete(rev, context.temp_allocator)
	acf := make([]f64, fl, context.temp_allocator)
	defer delete(acf, context.temp_allocator)
	cum := make([]f64, fl, context.temp_allocator)
	defer delete(cum, context.temp_allocator)
	lags := fl - W
	diff := make([]f64, lags, context.temp_allocator)
	defer delete(diff, context.temp_allocator)

	for t in 0 ..< frames {
		frame := y[t * cfg.hop_length:t * cfg.hop_length + fl]
		// autocorrelation acf[tau] = sum_{j=1..W} y[j] y[j + tau], by FFT
		rfft(plan, frame, A)
		for i in 0 ..< fl {
			rev[i] = i < W ? frame[W - i] : 0
		}
		rfft(plan, rev, B)
		for k in 0 ..< bins {
			A[k] *= B[k]
		}
		irfft(plan, A, acf)
		// energy e[tau] = sum_{j = tau+1 .. tau+W} y[j]^2, from the running sum
		s := 0.0
		for i in 0 ..< fl {
			s += frame[i] * frame[i]
			cum[i] = s
		}
		e0 := 0.0
		for tau in 0 ..< lags {
			a := acf[W + tau]
			if abs(a) < 1e-6 {
				a = 0
			}
			e := cum[W + tau] - cum[tau]
			if abs(e) < 1e-6 {
				e = 0
			}
			if tau == 0 {
				e0 = e
			}
			diff[tau] = e0 + e - 2 * a
		}
		// normalise by the cumulative mean over periods 1 ..= tau
		vals := d.values[t * periods:(t + 1) * periods]
		running := 0.0
		TINY :: 2.2250738585072014e-308
		for tau in 1 ..= max_period {
			running += diff[tau]
			if tau >= min_period {
				vals[tau - min_period] = diff[tau] / (running / f64(tau) + TINY)
			}
		}
		sh := d.shifts[t * periods:(t + 1) * periods]
		for p in 1 ..< periods - 1 {
			a := vals[p + 1] + vals[p - 1] - 2 * vals[p]
			b := (vals[p + 1] - vals[p - 1]) / 2
			sh[p] = abs(b) >= abs(a) ? 0 : -b / a
		}
	}
	return d
}

// Regularised incomplete beta function I_x(a, b) for integer a, b >= 1: the
// Beta(a, b) CDF, as a binomial tail sum.
beta_cdf_int :: proc(x: f64, a, b: int) -> f64 {
	if x <= 0 {
		return 0
	}
	if x >= 1 {
		return 1
	}
	n := a + b - 1
	s := 0.0
	for j in a ..= n {
		s += binomial(n, j) * math.pow(x, f64(j)) * math.pow(1 - x, f64(n - j))
	}
	return s
}

@(private)
binomial :: proc(n, k: int) -> f64 {
	r := 1.0
	for i in 1 ..= k {
		r = r * f64(n - k + i) / f64(i)
	}
	return r
}

// Rounds to the nearest integer, ties to even (numpy.round).
round_half_even :: proc(x: f64) -> f64 {
	r := math.floor(x + 0.5)
	if r - x == 0.5 && math.mod(r, 2) != 0 {
		r -= 1
	}
	return r
}

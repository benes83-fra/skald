package audio

import "core:math"

// Kaiser window parameter of the anti-aliasing filter (scipy's default).
RESAMPLE_KAISER_BETA :: 5.0

// Resamples every channel to `target_rate` with a polyphase windowed-sinc
// filter. The result equals scipy.signal.resample_poly(x, up, down) with its
// default window ('kaiser', 5.0), where up/down = target_rate/sample_rate in
// lowest terms. Returns false for non-positive rates.
resample :: proc(a: Audio, target_rate: int, allocator := context.allocator) -> (out: Audio, ok: bool) {
	if a.sample_rate <= 0 || target_rate <= 0 || a.channels <= 0 {
		return {}, false
	}
	g := gcd(a.sample_rate, target_rate)
	up := target_rate / g
	down := a.sample_rate / g
	n_in := frame_count(a)
	n_out := resampled_length(n_in, up, down)

	out = audio_make(n_out, a.channels, target_rate, allocator)
	out.format = a.format
	copy_info(&out, a)
	if up == down {
		copy(out.samples, a.samples)
		return out, true
	}
	h := resample_filter(up, down, context.temp_allocator)
	defer delete(h, context.temp_allocator)
	x := make([]f64, n_in, context.temp_allocator)
	defer delete(x, context.temp_allocator)
	y := make([]f64, n_out, context.temp_allocator)
	defer delete(y, context.temp_allocator)
	for c in 0 ..< a.channels {
		for i in 0 ..< n_in {
			x[i] = a.samples[i * a.channels + c]
		}
		resample_poly_filtered(x, y, h, up, down)
		for i in 0 ..< n_out {
			out.samples[i * a.channels + c] = y[i]
		}
	}
	return out, true
}

// resample_poly on a single channel: x upsampled by `up`, low-pass filtered
// and downsampled by `down` (both > 0). The result has
// ceil(len(x) * up / down) samples, as in scipy (up and down are reduced
// by their gcd first).
resample_poly :: proc(x: []f64, up, down: int, allocator := context.allocator) -> []f64 {
	g := gcd(up, down)
	u := up / g
	d := down / g
	y := make([]f64, resampled_length(len(x), u, d), allocator)
	if u == d {
		copy(y, x)
		return y
	}
	h := resample_filter(u, d, context.temp_allocator)
	defer delete(h, context.temp_allocator)
	resample_poly_filtered(x, y, h, u, d)
	return y
}

resampled_length :: proc(n_in, up, down: int) -> int {
	n := n_in * up
	return n / down + (n % down != 0 ? 1 : 0)
}

// The anti-aliasing filter of resample_poly: firwin(2 * half_len + 1,
// 1 / max(up, down), window = ('kaiser', beta)) scaled by `up`, with
// half_len = 10 * max(up, down).
resample_filter :: proc(up, down: int, allocator := context.allocator) -> []f64 {
	max_rate := max(up, down)
	half_len := 10 * max_rate
	h := firwin_lowpass(2 * half_len + 1, 1.0 / f64(max_rate), RESAMPLE_KAISER_BETA, allocator)
	for &v in h {
		v *= f64(up)
	}
	return h
}

// scipy.signal.firwin(numtaps, cutoff, window = ('kaiser', beta)): a
// windowed-sinc low-pass with `cutoff` relative to Nyquist, scaled to unit
// gain at DC.
firwin_lowpass :: proc(numtaps: int, cutoff, beta: f64, allocator := context.allocator) -> []f64 {
	h := make([]f64, numtaps, allocator)
	alpha := 0.5 * f64(numtaps - 1)
	i0_beta := bessel_i0(beta)
	s := 0.0
	for i in 0 ..< numtaps {
		m := f64(i) - alpha
		v := cutoff * sinc(cutoff * m)
		// symmetric Kaiser window (numpy.kaiser)
		r := m / alpha
		w := bessel_i0(beta * math.sqrt(max(0, 1 - r * r))) / i0_beta
		h[i] = v * w
		s += h[i]
	}
	for &v in h {
		v /= s
	}
	return h
}

// upfirdn(h, x, up, down) with scipy's alignment: the filter is shifted so
// that output sample 0 sits at input sample 0, and len(y) samples are kept.
@(private)
resample_poly_filtered :: proc(x, y, h: []f64, up, down: int) {
	half_len := (len(h) - 1) / 2
	n_pre_pad := down - half_len % down
	n_pre_remove := (half_len + n_pre_pad) / down
	n_in := len(x)
	for i in 0 ..< len(y) {
		// position in the upsampled, filtered signal, relative to the unpadded filter
		k := (i + n_pre_remove) * down - n_pre_pad
		// taps j = k - n * up with 0 <= j < len(h) and 0 <= n < n_in
		n_hi := min(n_in - 1, floor_div(k, up))
		n_lo := max(0, floor_div(k - len(h) + up, up))
		acc := 0.0
		for n := n_hi; n >= n_lo; n -= 1 {
			acc += x[n] * h[k - n * up]
		}
		y[i] = acc
	}
}

@(private)
floor_div :: proc(a, b: int) -> int {
	q := a / b
	if (a % b != 0) && ((a < 0) != (b < 0)) {
		q -= 1
	}
	return q
}

@(private)
gcd :: proc(a, b: int) -> int {
	x, y := a, b
	for y != 0 {
		x, y = y, x % y
	}
	return x
}

@(private)
sinc :: proc(x: f64) -> f64 {
	if x == 0 {
		return 1
	}
	px := math.PI * x
	return math.sin(px) / px
}

// Modified Bessel function of the first kind, order 0, by its power series
// (converges to full precision for the arguments a Kaiser window uses).
bessel_i0 :: proc(x: f64) -> f64 {
	q := 0.25 * x * x
	term := 1.0
	sum := 1.0
	for k in 1 ..< 500 {
		term *= q / f64(k * k)
		sum += term
		if term < sum * 1e-17 {
			break
		}
	}
	return sum
}

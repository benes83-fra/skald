package dsp

import "core:math"

// Periodic Hann window of length n (scipy.signal.get_window('hann', n),
// fftbins = True): 0.5 - 0.5 cos(2 pi k / n), computed the way scipy does so
// the values agree to the last bit.
hann_window :: proc(n: int, allocator := context.allocator) -> []f64 {
	w := make([]f64, n, allocator)
	if n == 1 {
		w[0] = 1
		return w
	}
	// scipy: general_cosine(n + 1, [0.5, 0.5]) truncated to n, with
	// fac = linspace(-pi, pi, n + 1)
	step := (math.PI - -math.PI) / f64(n)
	for k in 0 ..< n {
		fac := f64(k) * step + -math.PI
		w[k] = 0.5 + 0.5 * math.cos(fac)
	}
	return w
}

// Symmetric triangular window (scipy.signal.windows.triang, sym = True).
triangle_window :: proc(n: int, allocator := context.allocator) -> []f64 {
	w := make([]f64, n, allocator)
	if n == 1 {
		w[0] = 1
		return w
	}
	half := (n + 1) / 2
	for i in 0 ..< half {
		k := f64(i + 1)
		v := n % 2 == 0 ? (2 * k - 1) / f64(n) : 2 * k / f64(n + 1)
		w[i] = v
		w[n - 1 - i] = v
	}
	return w
}

// `w` centred in a zero buffer of length `size` (librosa.util.pad_center).
pad_center :: proc(w: []f64, size: int, allocator := context.allocator) -> []f64 {
	assert(size >= len(w))
	out := make([]f64, size, allocator)
	copy(out[(size - len(w)) / 2:], w)
	return out
}

Pad_Mode :: enum u8 {
	Reflect,  // mirror without repeating the edge sample (numpy "reflect")
	Constant, // zeros
}

// `x` padded by `left` and `right` samples (numpy.pad). Reflection repeats
// as numpy does when the padding is longer than the signal.
pad_signal :: proc(x: []f64, left, right: int, mode: Pad_Mode, allocator := context.allocator) -> []f64 {
	n := len(x)
	out := make([]f64, n + left + right, allocator)
	copy(out[left:], x)
	if mode == .Constant || n == 0 {
		return out
	}
	if n == 1 {
		for i in 0 ..< left {
			out[i] = x[0]
		}
		for i in 0 ..< right {
			out[left + 1 + i] = x[0]
		}
		return out
	}
	period := 2 * (n - 1)
	reflect_index :: proc(i, n, period: int) -> int {
		j := i % period
		if j < 0 {
			j += period
		}
		return j < n ? j : period - j
	}
	for i in 0 ..< left {
		out[i] = x[reflect_index(i - left, n, period)]
	}
	for i in 0 ..< right {
		out[left + n + i] = x[reflect_index(n + i, n, period)]
	}
	return out
}

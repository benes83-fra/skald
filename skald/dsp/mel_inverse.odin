package dsp

import "core:math"

// The pseudo-inverse of a mel filterbank, [bins, n_mels] row-major:
// Wᵀ (W Wᵀ)⁻¹ for the weights W [n_mels, bins] (full row rank: every band
// covers at least one bin, as skald's 100-band filterbank does; W Wᵀ has a
// condition number of about 31 there). Solved by Gauss-Jordan elimination
// with partial pivoting; false if W Wᵀ is singular.
mel_pseudo_inverse :: proc(fb: Mel_Filterbank, allocator := context.allocator) -> (pinv: []f64, ok: bool) {
	M, K := fb.n_mels, fb.bins
	W := fb.weights
	// augmented [G | W] with G = W Wᵀ, reduced to [I | G⁻¹ W]
	cols := M + K
	a := make([]f64, M * cols, context.temp_allocator)
	defer delete(a, context.temp_allocator)
	for i in 0 ..< M {
		for j in 0 ..< M {
			s := 0.0
			for k in 0 ..< K {s += W[i * K + k] * W[j * K + k]}
			a[i * cols + j] = s
		}
		copy(a[i * cols + M:(i + 1) * cols], W[i * K:(i + 1) * K])
	}
	for c in 0 ..< M {
		piv := c
		for r in c + 1 ..< M {
			if abs(a[r * cols + c]) > abs(a[piv * cols + c]) {piv = r}
		}
		if abs(a[piv * cols + c]) < 1e-300 {
			return nil, false
		}
		if piv != c {
			for j in 0 ..< cols {a[c * cols + j], a[piv * cols + j] = a[piv * cols + j], a[c * cols + j]}
		}
		inv := 1 / a[c * cols + c]
		for j in 0 ..< cols {a[c * cols + j] *= inv}
		for r in 0 ..< M {
			if r == c {continue}
			f := a[r * cols + c]
			if f == 0 {continue}
			for j in 0 ..< cols {a[r * cols + j] -= f * a[c * cols + j]}
		}
	}
	// pinv = (G⁻¹ W)ᵀ
	pinv = make([]f64, K * M, allocator)
	for i in 0 ..< M {
		for k in 0 ..< K {pinv[k * M + i] = a[i * cols + M + k]}
	}
	return pinv, true
}

// A magnitude spectrogram [frames, bins] from a log-mel spectrogram (natural
// log, as log_mel_spectrogram): exp, the pseudo-inverse of the filterbank,
// negative values set to 0. The input for griffin_lim.
mel_to_magnitude :: proc(log_mel: Mel_Spectrogram, pinv: []f64, bins: int, allocator := context.allocator) -> []f64 {
	M := log_mel.n_mels
	assert(len(pinv) == bins * M)
	out := make([]f64, log_mel.frames * bins, allocator)
	mel := make([]f64, M, context.temp_allocator)
	defer delete(mel, context.temp_allocator)
	for t in 0 ..< log_mel.frames {
		for m in 0 ..< M {mel[m] = math.exp(log_mel.data[t * M + m])}
		for k in 0 ..< bins {
			s := 0.0
			row := pinv[k * M:(k + 1) * M]
			for m in 0 ..< M {s += row[m] * mel[m]}
			out[t * bins + k] = max(s, 0)
		}
	}
	return out
}

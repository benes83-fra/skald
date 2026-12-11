package dsp

import "core:math"

// Orthonormal DCT-II of x, first `n_out` coefficients (scipy.fft.dct(x,
// type = 2, norm = 'ortho')[:n_out]).
dct2_ortho :: proc(x: []f64, n_out: int, out: []f64) {
	M := len(x)
	assert(len(out) >= n_out && n_out <= M)
	s0 := math.sqrt(1.0 / f64(M))
	sk := math.sqrt(2.0 / f64(M))
	for k in 0 ..< n_out {
		acc := 0.0
		for m in 0 ..< M {
			acc += x[m] * math.cos(math.PI * f64(k) * f64(2 * m + 1) / f64(2 * M))
		}
		out[k] = acc * (k == 0 ? s0 : sk)
	}
}

// Mel cepstrum of a log-mel spectrogram: the orthonormal DCT-II of each
// frame's natural-log mel energies, first n_coeffs coefficients, row-major
// [frame * n_coeffs + k]. This is the filterbank cepstrum (as MFCCs, without
// liftering), not the SPTK all-pass mel-cepstrum of a WORLD envelope.
mel_cepstrum :: proc(log_mel: Mel_Spectrogram, n_coeffs: int, allocator := context.allocator) -> []f64 {
	out := make([]f64, log_mel.frames * n_coeffs, allocator)
	for t in 0 ..< log_mel.frames {
		dct2_ortho(log_mel.data[t * log_mel.n_mels:(t + 1) * log_mel.n_mels], n_coeffs, out[t * n_coeffs:(t + 1) * n_coeffs])
	}
	return out
}

// Mel-cepstral distortion in dB between two log-mel spectrograms after
// aligning them with DTW: cepstra c1 .. c_{n_coeffs-1} (c0, the level, is
// left out), DTW with Euclidean distances, then the mean over the path of
// (10 / ln 10) sqrt(2 sum_k (a_k - b_k)^2). Values depend on the cepstrum
// definition (see mel_cepstrum), so compare them only with each other.
mcd_dtw :: proc(a, b: Mel_Spectrogram, n_coeffs := 25) -> (mcd_db: f64, path_length: int) {
	mcd, path := mcd_dtw_path(a, b, n_coeffs, context.temp_allocator)
	defer delete(path, context.temp_allocator)
	return mcd, len(path)
}

// mcd_dtw, also returning the DTW path: pairs (frame of a, frame of b) from
// (0, 0) to the last frames, allocated with `allocator` (empty, with a NaN
// MCD, if either spectrogram has no frames).
mcd_dtw_path :: proc(a, b: Mel_Spectrogram, n_coeffs := 25, allocator := context.allocator) -> (mcd_db: f64, path: [][2]int) {
	assert(a.n_mels == b.n_mels && n_coeffs >= 2 && n_coeffs <= a.n_mels)
	ca := mel_cepstrum(a, n_coeffs, context.temp_allocator)
	defer delete(ca, context.temp_allocator)
	cb := mel_cepstrum(b, n_coeffs, context.temp_allocator)
	defer delete(cb, context.temp_allocator)
	dim := n_coeffs - 1
	xa := make([]f64, a.frames * dim, context.temp_allocator)
	defer delete(xa, context.temp_allocator)
	xb := make([]f64, b.frames * dim, context.temp_allocator)
	defer delete(xb, context.temp_allocator)
	for t in 0 ..< a.frames {
		copy(xa[t * dim:(t + 1) * dim], ca[t * n_coeffs + 1:(t + 1) * n_coeffs])
	}
	for t in 0 ..< b.frames {
		copy(xb[t * dim:(t + 1) * dim], cb[t * n_coeffs + 1:(t + 1) * n_coeffs])
	}
	_, path = dtw(xa, a.frames, xb, b.frames, dim, allocator)
	if len(path) == 0 {
		return math.nan_f64(), path
	}
	K := 10.0 / math.ln(f64(10))
	s := 0.0
	for p in path {
		s += K * math.sqrt(f64(2)) * frame_distance(xa, xb, p[0], p[1], dim)
	}
	return s / f64(len(path)), path
}

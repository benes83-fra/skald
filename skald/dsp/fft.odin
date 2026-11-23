/*
Signal processing for speech: FFT, STFT and iSTFT, mel filterbanks and
log-mel spectrograms, frame energy, F0 (YIN and pYIN), Griffin-Lim, dynamic
time warping and mel-cepstral distortion.

Everything works in float64 and is validated against numpy and librosa (see
the tests). Spectrograms are stored frames-major (`data[frame * bins + bin]`),
the `[time, channel]` layout wotan's sequence layers use.
*/
package dsp

import "base:runtime"
import "core:math"

// A plan for complex FFTs of one length. Powers of two use an iterative
// radix-2 transform; other lengths use Bluestein's algorithm (a chirp
// convolution through a power-of-two FFT). Twiddle factors are computed
// directly from sin/cos, so the error stays near log2(n) rounding steps.
Fft_Plan :: struct {
	n:          int,
	twiddles:   []complex128, // exp(-2 pi i k / n), k < n/2 (radix-2)
	bitrev:     []int,
	// Bluestein
	chirp:      []complex128, // exp(-pi i k^2 / n), k < n
	chirp_fft:  []complex128, // FFT of the conjugate chirp, length m
	sub:        ^Fft_Plan, // power-of-two plan of length m >= 2n - 1
	scratch:    []complex128,
	allocator:  runtime.Allocator,
}

fft_plan_make :: proc(n: int, allocator := context.allocator) -> ^Fft_Plan {
	assert(n >= 1, "FFT length must be positive")
	context.allocator = allocator
	p := new(Fft_Plan)
	p.n = n
	p.allocator = allocator
	if is_power_of_two(n) {
		p.twiddles = make([]complex128, max(n / 2, 1))
		for k in 0 ..< n / 2 {
			p.twiddles[k] = unit_phasor(-2 * math.PI * f64(k) / f64(n))
		}
		p.bitrev = make([]int, n)
		bits := 0
		for (1 << uint(bits)) < n {
			bits += 1
		}
		for i in 0 ..< n {
			r := 0
			for b in 0 ..< bits {
				if i & (1 << uint(b)) != 0 {
					r |= 1 << uint(bits - 1 - b)
				}
			}
			p.bitrev[i] = r
		}
		return p
	}
	m := 1
	for m < 2 * n - 1 {
		m <<= 1
	}
	p.sub = fft_plan_make(m, allocator)
	p.chirp = make([]complex128, n)
	two_n := 2 * n
	for k in 0 ..< n {
		// k^2 mod 2n keeps the angle small and exact
		q := (k * k) % two_n
		p.chirp[k] = unit_phasor(-math.PI * f64(q) / f64(n))
	}
	p.chirp_fft = make([]complex128, m)
	p.chirp_fft[0] = conj(p.chirp[0])
	for k in 1 ..< n {
		p.chirp_fft[k] = conj(p.chirp[k])
		p.chirp_fft[m - k] = conj(p.chirp[k])
	}
	fft_forward(p.sub, p.chirp_fft)
	p.scratch = make([]complex128, m)
	return p
}

fft_plan_destroy :: proc(p: ^Fft_Plan) {
	if p == nil {
		return
	}
	context.allocator = p.allocator
	delete(p.twiddles)
	delete(p.bitrev)
	delete(p.chirp)
	delete(p.chirp_fft)
	delete(p.scratch)
	fft_plan_destroy(p.sub)
	free(p)
}

// In-place forward DFT: X[k] = sum_j x[j] exp(-2 pi i j k / n), as numpy.fft.fft.
fft_forward :: proc(p: ^Fft_Plan, x: []complex128) {
	assert(len(x) == p.n)
	if p.sub == nil {
		radix2(p, x)
		return
	}
	// Bluestein: X[k] = w[k] * sum_j (x[j] w[j]) conj(w[k - j]), w[k] = exp(-pi i k^2 / n)
	n := p.n
	a := p.scratch
	for k in 0 ..< n {
		a[k] = x[k] * p.chirp[k]
	}
	for k in n ..< len(a) {
		a[k] = 0
	}
	radix2(p.sub, a)
	for k in 0 ..< len(a) {
		a[k] *= p.chirp_fft[k]
	}
	inverse_unscaled(p.sub, a)
	inv_m := 1.0 / f64(len(a))
	for k in 0 ..< n {
		x[k] = a[k] * p.chirp[k] * complex(inv_m, 0)
	}
}

// In-place inverse DFT with 1/n scaling, as numpy.fft.ifft.
fft_inverse :: proc(p: ^Fft_Plan, x: []complex128) {
	for &v in x {
		v = conj(v)
	}
	fft_forward(p, x)
	inv := 1.0 / f64(p.n)
	for &v in x {
		v = conj(v) * complex(inv, 0)
	}
}

// A plan for real-input FFTs of length n. Even lengths run a complex FFT of
// length n/2 on the packed signal; odd lengths a complex FFT of length n.
Rfft_Plan :: struct {
	n:         int,
	half:      ^Fft_Plan, // even n: length n/2
	full:      ^Fft_Plan, // odd n: length n
	post:      []complex128, // even n: exp(-2 pi i k / n), k <= n/2
	work:      []complex128,
	allocator: runtime.Allocator,
}

rfft_plan_make :: proc(n: int, allocator := context.allocator) -> ^Rfft_Plan {
	assert(n >= 1, "FFT length must be positive")
	context.allocator = allocator
	p := new(Rfft_Plan)
	p.n = n
	p.allocator = allocator
	if n % 2 == 0 {
		h := n / 2
		p.half = fft_plan_make(h, allocator)
		p.post = make([]complex128, h + 1)
		for k in 0 ..= h {
			p.post[k] = unit_phasor(-2 * math.PI * f64(k) / f64(n))
		}
		p.work = make([]complex128, h)
	} else {
		p.full = fft_plan_make(n, allocator)
		p.work = make([]complex128, n)
	}
	return p
}

rfft_plan_destroy :: proc(p: ^Rfft_Plan) {
	if p == nil {
		return
	}
	context.allocator = p.allocator
	fft_plan_destroy(p.half)
	fft_plan_destroy(p.full)
	delete(p.post)
	delete(p.work)
	free(p)
}

// The n/2 + 1 non-negative-frequency bins of the DFT of real x, as numpy.fft.rfft.
rfft :: proc(p: ^Rfft_Plan, x: []f64, out: []complex128) {
	n := p.n
	assert(len(x) == n && len(out) == n / 2 + 1)
	if p.full != nil {
		for v, i in x {
			p.work[i] = complex(v, 0)
		}
		fft_forward(p.full, p.work)
		copy(out, p.work[:n / 2 + 1])
		return
	}
	h := n / 2
	z := p.work
	for k in 0 ..< h {
		z[k] = complex(x[2 * k], x[2 * k + 1])
	}
	fft_forward(p.half, z)
	// split the packed transform into the even and odd parts
	for k in 0 ..= h {
		zk := z[k % h]
		zc := conj(z[(h - k) % h])
		e := (zk + zc) * 0.5
		o := (zk - zc) * complex(0, -0.5)
		out[k] = e + p.post[k] * o
	}
}

// The real signal of length n whose rfft is X (n/2 + 1 bins), as
// numpy.fft.irfft: the imaginary parts of the DC bin (and of the Nyquist bin
// for even n) are ignored.
irfft :: proc(p: ^Rfft_Plan, X: []complex128, out: []f64) {
	n := p.n
	assert(len(X) == n / 2 + 1 && len(out) == n)
	if p.full != nil {
		w := p.work
		w[0] = complex(real(X[0]), 0)
		for k in 1 ..= n / 2 {
			w[k] = X[k]
			w[n - k] = conj(X[k])
		}
		fft_inverse(p.full, w)
		for i in 0 ..< n {
			out[i] = real(w[i])
		}
		return
	}
	h := n / 2
	z := p.work
	x0 := real(X[0])
	xh := real(X[h])
	for k in 0 ..< h {
		a := k == 0 ? complex(x0, 0) : X[k]
		b := conj(k == 0 ? complex(xh, 0) : X[h - k])
		e := (a + b) * 0.5
		o := (a - b) * 0.5 * conj(p.post[k])
		z[k] = e + o * complex(0, 1)
	}
	fft_inverse(p.half, z)
	for k in 0 ..< h {
		out[2 * k] = real(z[k])
		out[2 * k + 1] = imag(z[k])
	}
}

@(private)
radix2 :: proc(p: ^Fft_Plan, x: []complex128) {
	n := p.n
	for i in 0 ..< n {
		j := p.bitrev[i]
		if i < j {
			x[i], x[j] = x[j], x[i]
		}
	}
	size := 2
	for size <= n {
		half := size / 2
		step := n / size
		for start := 0; start < n; start += size {
			for k in 0 ..< half {
				t := p.twiddles[k * step] * x[start + k + half]
				u := x[start + k]
				x[start + k] = u + t
				x[start + k + half] = u - t
			}
		}
		size *= 2
	}
}

// Unscaled inverse of a power-of-two plan (conjugate trick).
@(private)
inverse_unscaled :: proc(p: ^Fft_Plan, x: []complex128) {
	for &v in x {
		v = conj(v)
	}
	radix2(p, x)
	for &v in x {
		v = conj(v)
	}
}

@(private)
unit_phasor :: proc(angle: f64) -> complex128 {
	return complex(math.cos(angle), math.sin(angle))
}

@(private)
is_power_of_two :: proc(n: int) -> bool {
	return n > 0 && n & (n - 1) == 0
}

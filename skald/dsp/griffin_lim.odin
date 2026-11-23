package dsp

import "core:math"
import "core:math/rand"

Griffin_Lim_Init :: enum u8 {
	Zero_Phase, // start from the magnitudes with phase 0 (librosa init = None)
	Random,     // uniformly random phases from `seed`
}

// Recovers a waveform from STFT magnitudes `mag` (frames-major, frames x
// (n_fft/2 + 1)) with the fast Griffin-Lim algorithm (Perraudin et al. 2013),
// as librosa.griffinlim: each iteration takes the iSTFT, re-analyses it,
// applies momentum to the new phases and restores the target magnitudes.
// `length` < 0 gives the iSTFT's natural length.
griffin_lim :: proc(
	mag: []f64,
	frames: int,
	cfg: Stft_Config,
	n_iter := 32,
	momentum := 0.99,
	init := Griffin_Lim_Init.Zero_Phase,
	seed: u64 = 0,
	length := -1,
	allocator := context.allocator,
) -> []f64 {
	bins := cfg.n_fft / 2 + 1
	assert(len(mag) == frames * bins, "griffin_lim: magnitude size does not match frames and n_fft")
	angles := Spectrogram {
		data      = make([]complex128, frames * bins, context.temp_allocator),
		frames    = frames,
		bins      = bins,
		allocator = context.temp_allocator,
	}
	defer spectrogram_destroy(&angles)
	if init == .Random {
		state := rand.create(seed)
		gen := rand.default_random_generator(&state)
		for &a in angles.data {
			a = unit_phasor(2 * math.PI * rand.float64(gen))
		}
	} else {
		for &a in angles.data {
			a = 1
		}
	}
	for &a, i in angles.data {
		a *= complex(mag[i], 0)
	}

	TINY :: 2.2250738585072014e-308
	tprev: Spectrogram
	defer spectrogram_destroy(&tprev)
	c := momentum / (1 + momentum)
	for _ in 0 ..< n_iter {
		inverse := istft(angles, cfg, length, context.temp_allocator)
		rebuilt := stft(inverse, cfg, context.temp_allocator)
		delete(inverse, context.temp_allocator)
		for i in 0 ..< len(angles.data) {
			a := rebuilt.data[i]
			if tprev.data != nil {
				a -= complex(c, 0) * tprev.data[i]
			}
			a /= complex(abs(a) + TINY, 0)
			angles.data[i] = a * complex(mag[i], 0)
		}
		spectrogram_destroy(&tprev)
		tprev = rebuilt
	}
	return istft(angles, cfg, length, allocator)
}

// Spectral convergence of a waveform against target magnitudes:
// ||mag - |STFT(y)| ||_F / ||mag||_F over the frames both have.
spectral_convergence :: proc(mag: []f64, frames: int, y: []f64, cfg: Stft_Config) -> f64 {
	s := stft(y, cfg, context.temp_allocator)
	defer spectrogram_destroy(&s)
	bins := cfg.n_fft / 2 + 1
	n := min(frames, s.frames) * bins
	num, den := 0.0, 0.0
	for i in 0 ..< n {
		d := mag[i] - abs(s.data[i])
		num += d * d
		den += mag[i] * mag[i]
	}
	return math.sqrt(num) / math.sqrt(den)
}

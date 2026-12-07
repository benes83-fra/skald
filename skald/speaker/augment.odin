package speaker

import data "../data"
import dsp "../dsp"
import "core:math"

/*
Training augmentation of the cached log-mel windows. The cache holds log-mels,
not audio, so reverberation, noise and a channel's colouring are imitated on
the mel magnitudes M = exp(log-mel) of each band:

    reverberation  power P = M² smeared by an exponential decay: the room adds
                   R(t) = a·R(t-1) + (1-a)·r·P(t), a = exp(-13.8·hop/RT60),
                   r the reverberant-to-direct energy ratio (1/DRR); the
                   window's first frames take their tail from up to
                   AUGMENT_CONTEXT frames before it
    noise          coloured Gaussian noise (power ∝ 1/f^beta): complex
                   Gaussian bins smoothed by the analysis window's spectrum
                   (as the STFT of windowed white noise), their magnitudes
                   through the mel filterbank, scaled to an SNR over the
                   window and added in power, M² + N²; the noise of a window
                   is a random stretch of a bank made once per colour
                   (NOISE_COLOURS betas over the range)
    channel EQ     a smooth gain curve over the bands (a tilt and 3 cosines),
                   added to the log-mel

Phases are ignored (powers add), so noise and reverberation are
approximations; speaker_augment_test compares each with the real thing done
on audio. Afterwards the window is scaled back to its energy before (the
features are level-normalised utterances) and floored at log(mel_floor).
*/

Augment_Config :: struct {
	p:            f64, // probability that a window is augmented (0: off)
	snr_db:       [2]f64, // noise: signal-to-noise ratio over the window
	noise_beta:   [2]f64, // noise power spectrum ∝ 1/f^beta (0 white, 1 pink, 2 brown)
	rt60:         [2]f64, // reverberation time in seconds
	drr_db:       [2]f64, // direct-to-reverberant energy ratio
	eq_tilt_db:   f64, // channel EQ: tilt across the bands, up to ± this
	eq_ripple_db: f64, // channel EQ: amplitude of each of 3 cosines, up to ± this
}

// Half of the windows augmented, each with a random non-empty combination of
// reverberation, noise and channel EQ (parameters uniform in the ranges).
AUGMENT_DEFAULT :: Augment_Config {
	p            = 0.5,
	snr_db       = {5, 30},
	noise_beta   = {0, 2},
	rt60         = {0.2, 0.8},
	drr_db       = {-3, 10},
	eq_tilt_db   = 6,
	eq_ripple_db = 2,
}

// Frames read before a window for its reverberation tail (at RT60 0.8 s and
// a 10 ms hop, the 50th frame back weighs 1e-4).
AUGMENT_CONTEXT :: 50

Augment_Kind :: enum u8 {
	Reverb,
	Noise,
	EQ,
}
Augment_Kinds :: bit_set[Augment_Kind]

Augmenter :: struct {
	cfg:    Augment_Config,
	enc:    Encoder_Config,
	fb:     dsp.Mel_Filterbank,
	lo, hi: []int, // the non-zero bins [lo, hi) of each band
	freqs:  []f64, // bin centre frequencies (Hz)
	kernel: []complex128, // the analysis window's DFT at bins -KERNEL_TAPS ..= KERNEL_TAPS
	noise:  [NOISE_COLOURS][]f64, // NOISE_BANK_FRAMES noise mel frames per beta
}

// Noise colours (betas evenly over cfg.noise_beta) and frames per colour in
// the noise bank.
NOISE_COLOURS :: 5
NOISE_BANK_FRAMES :: 8192

// Bins of the window's spectrum on each side (its main lobe and first side
// lobe: Hann of 400 samples in a 512-point FFT is zero at ±2.56 bins).
@(private)
KERNEL_TAPS :: 4

augmenter_make :: proc(enc: Encoder_Config, cfg := AUGMENT_DEFAULT, allocator := context.allocator) -> (a: Augmenter) {
	a.cfg = cfg
	a.enc = enc
	mc := mel_config(enc)
	a.fb = dsp.mel_filterbank(mc.sample_rate, enc.n_fft, enc.n_mels, scale = mc.scale, norm = mc.norm, allocator = allocator)
	a.lo = make([]int, enc.n_mels, allocator)
	a.hi = make([]int, enc.n_mels, allocator)
	for m in 0 ..< enc.n_mels {
		row := a.fb.weights[m * a.fb.bins:][:a.fb.bins]
		a.lo[m], a.hi[m] = a.fb.bins, 0
		for w, k in row {
			if w != 0 {
				a.lo[m] = min(a.lo[m], k)
				a.hi[m] = k + 1
			}
		}
		a.lo[m] = min(a.lo[m], a.hi[m])
	}
	a.freqs = make([]f64, a.fb.bins, allocator)
	for &f, k in a.freqs {f = f64(k) * f64(enc.sample_rate) / f64(enc.n_fft)}
	w := dsp.stft_window(mc.stft, context.temp_allocator)
	a.kernel = make([]complex128, 2 * KERNEL_TAPS + 1, allocator)
	for &c, i in a.kernel {
		j := f64(i - KERNEL_TAPS)
		for v, n in w {
			angle := -2 * math.PI * j * f64(n) / f64(enc.n_fft)
			c += complex(v * math.cos(angle), v * math.sin(angle))
		}
	}
	r := data.Split_Mix{0x6e6f697365}
	for &bank, i in a.noise {
		bank = make([]f64, NOISE_BANK_FRAMES * enc.n_mels, allocator)
		augment_noise_mel(&a, noise_colour(cfg, i), NOISE_BANK_FRAMES, &r, bank)
	}
	return
}

// The beta of noise colour i.
@(private)
noise_colour :: proc(cfg: Augment_Config, i: int) -> f64 {
	return cfg.noise_beta[0] + (cfg.noise_beta[1] - cfg.noise_beta[0]) * f64(i) / (NOISE_COLOURS - 1)
}

augmenter_destroy :: proc(a: ^Augmenter) {
	allocator := a.fb.allocator
	delete(a.lo, allocator)
	delete(a.hi, allocator)
	delete(a.freqs, allocator)
	delete(a.kernel, allocator)
	for b in a.noise {delete(b, allocator)}
	dsp.mel_filterbank_destroy(&a.fb)
	a^ = {}
}

// A uniform draw from (0, 1).
@(private)
unit :: proc(r: ^data.Split_Mix) -> f64 {
	return (f64(data.split_mix_next(r) >> 11) + 0.5) / (1 << 53)
}

@(private)
uniform :: proc(r: ^data.Split_Mix, range: [2]f64) -> f64 {
	return range[0] + (range[1] - range[0]) * unit(r)
}

// Reverberation of the log-mel frames L ([frames, n_mels]) in place.
augment_reverb :: proc(L: []f64, n_mels: int, rt60, drr_db, hop_seconds: f64) {
	a := math.exp(-13.8 * hop_seconds / rt60)
	ratio := math.pow(10, -drr_db / 10)
	for m in 0 ..< n_mels {
		tail := 0.0
		for i := m; i < len(L); i += n_mels {
			p := math.exp(2 * L[i])
			tail = a * tail + (1 - a) * ratio * p
			L[i] = 0.5 * math.ln(p + tail)
		}
	}
}

// The mel magnitudes of `frames` frames of coloured Gaussian noise (power ∝
// 1/f^beta, flat below 100 Hz) into out ([frames, n_mels]), in arbitrary
// units: per frame, white complex Gaussian bins (real at 0 and n_fft/2,
// mirrored beyond) convolved with the window's spectrum, shaped by the
// colour, their magnitudes through the filterbank.
augment_noise_mel :: proc(a: ^Augmenter, beta: f64, frames: int, r: ^data.Split_Mix, out: []f64) {
	F, K := a.enc.n_mels, a.fb.bins
	env := make([]f64, K, context.temp_allocator)
	for &e, k in env {e = math.pow(max(a.freqs[k], 100) / 1000, -beta / 2)}
	mag := make([]f64, K, context.temp_allocator)
	z := make([]complex128, K, context.temp_allocator)
	for t in 0 ..< frames {
		for &v, k in z {
			rad := math.sqrt(-2 * math.ln(unit(r)))
			phi := 2 * math.PI * unit(r)
			v = k == 0 || k == K - 1 ? complex(math.SQRT_TWO * rad * math.cos(phi), 0) : complex(rad * math.cos(phi), rad * math.sin(phi))
		}
		for &v, k in mag {
			x: complex128
			for c, i in a.kernel {
				m := k - (i - KERNEL_TAPS)
				zm: complex128
				switch {
				case m < 0:
					zm = conj(z[-m])
				case m >= K:
					zm = conj(z[2 * (K - 1) - m])
				case:
					zm = z[m]
				}
				x += c * zm
			}
			v = env[k] * abs(x)
		}
		for m in 0 ..< F {
			s := 0.0
			for k in a.lo[m] ..< a.hi[m] {s += a.fb.weights[m * K + k] * mag[k]}
			out[t * F + m] = s
		}
	}
}

// Adds the noise mel magnitudes N to the log-mel L in power, scaled so that
// sum(exp(2L)) / sum(N²) is snr_db.
augment_add_noise :: proc(L, N: []f64, snr_db: f64) {
	ps, pn := 0.0, 0.0
	for v in L {ps += math.exp(2 * v)}
	for v in N {pn += v * v}
	if pn <= 0 {return}
	g2 := ps / pn / math.pow(10, snr_db / 10)
	for &v, i in L {v = 0.5 * math.ln(math.exp(2 * v) + g2 * N[i] * N[i])}
}

// Adds gains_db[m] (in dB of magnitude) to band m of the log-mel L.
augment_eq :: proc(L: []f64, gains_db: []f64) {
	F := len(gains_db)
	for &v, i in L {v += gains_db[i % F] * math.LN10 / 20}
}

// A random channel EQ curve over n_mels bands into gains_db.
augment_eq_curve :: proc(a: ^Augmenter, r: ^data.Split_Mix, gains_db: []f64) {
	F := len(gains_db)
	tilt := a.cfg.eq_tilt_db * (2 * unit(r) - 1)
	amp, phase: [3]f64
	for k in 0 ..< 3 {
		amp[k] = a.cfg.eq_ripple_db * (2 * unit(r) - 1)
		phase[k] = 2 * math.PI * unit(r)
	}
	for &g, m in gains_db {
		x := F > 1 ? f64(m) / f64(F - 1) : 0.5
		g = tilt * (x - 0.5)
		for k in 0 ..< 3 {g += amp[k] * math.cos(math.PI * f64(k + 1) * x + phase[k])}
	}
}

// Augments one window in place: L holds `ctx` frames before the window and
// then the window's frames ([ctx + frames, n_mels], at most
// NOISE_BANK_FRAMES); the window's frames become the augmented ones (the
// context frames may change too). With probability cfg.p, a random non-empty combination of
// reverberation, noise and channel EQ is applied (in that order), then the
// window is scaled back to its energy before and floored. Returns what was
// applied (empty: the window is untouched).
augment_window :: proc(a: ^Augmenter, L: []f64, ctx: int, r: ^data.Split_Mix) -> (kinds: Augment_Kinds) {
	if a.cfg.p <= 0 || unit(r) >= a.cfg.p {return {}}
	kinds = transmute(Augment_Kinds)u8(1 + data.split_mix_next(r) % 7)
	F := a.enc.n_mels
	win := L[ctx * F:]
	frames := len(win) / F
	before := 0.0
	for v in win {before += math.exp(2 * v)}
	if .Reverb in kinds {
		augment_reverb(L, F, uniform(r, a.cfg.rt60), uniform(r, a.cfg.drr_db), f64(a.enc.hop) / f64(a.enc.sample_rate))
	}
	if .Noise in kinds {
		bank := a.noise[data.split_mix_next(r) % NOISE_COLOURS]
		start := int(data.split_mix_next(r) % u64(NOISE_BANK_FRAMES - frames + 1))
		augment_add_noise(win, bank[start * F:][:len(win)], uniform(r, a.cfg.snr_db))
	}
	if .EQ in kinds {
		g := make([]f64, F, context.temp_allocator)
		augment_eq_curve(a, r, g)
		augment_eq(win, g)
	}
	after := 0.0
	for v in win {after += math.exp(2 * v)}
	shift := before > 0 && after > 0 ? 0.5 * math.ln(before / after) : 0
	floor := math.ln(a.enc.mel_floor)
	for &v in win {v = max(v + shift, floor)}
	return
}

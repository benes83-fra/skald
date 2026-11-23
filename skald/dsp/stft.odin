package dsp

import "base:runtime"
import "core:math"

// Short-time Fourier transform settings. The window is a periodic Hann of
// `win_length` samples, centred in `n_fft` (librosa's convention).
Stft_Config :: struct {
	n_fft:      int,
	hop_length: int,
	win_length: int,
	center:     bool, // pad n_fft/2 on both sides, so frame t is centred on sample t * hop
	pad_mode:   Pad_Mode, // padding used when centring
}

// skald's analysis settings: 24 kHz audio, n_fft 1024, hop 256 (about 94
// frames per second), reflect padding.
STFT_24K :: Stft_Config {
	n_fft      = 1024,
	hop_length = 256,
	win_length = 1024,
	center     = true,
	pad_mode   = .Reflect,
}

// A complex spectrogram, frames-major: data[t * bins + k], bins = n_fft/2 + 1.
Spectrogram :: struct {
	data:      []complex128,
	frames:    int,
	bins:      int,
	allocator: runtime.Allocator,
}

spectrogram_destroy :: proc(s: ^Spectrogram) {
	delete(s.data, s.allocator)
	s^ = {}
}

// Number of STFT frames for a signal of n samples.
stft_frame_count :: proc(n: int, cfg: Stft_Config) -> int {
	padded := cfg.center ? n + 2 * (cfg.n_fft / 2) : n
	if padded < cfg.n_fft {
		return 0
	}
	return 1 + (padded - cfg.n_fft) / cfg.hop_length
}

// The STFT of x, as librosa.stft with the same settings (window "hann").
// Frame t covers padded samples [t * hop, t * hop + n_fft). An uncentred
// signal shorter than n_fft gives zero frames.
stft :: proc(x: []f64, cfg: Stft_Config, allocator := context.allocator) -> Spectrogram {
	n_fft := cfg.n_fft
	bins := n_fft / 2 + 1
	frames := stft_frame_count(len(x), cfg)
	s := Spectrogram {
		data      = make([]complex128, frames * bins, allocator),
		frames    = frames,
		bins      = bins,
		allocator = allocator,
	}
	if frames == 0 {
		return s
	}
	window := stft_window(cfg, context.temp_allocator)
	defer delete(window, context.temp_allocator)
	padded := cfg.center ? pad_signal(x, n_fft / 2, n_fft / 2, cfg.pad_mode, context.temp_allocator) : x
	defer if cfg.center {
		delete(padded, context.temp_allocator)
	}
	plan := rfft_plan_make(n_fft, context.temp_allocator)
	defer rfft_plan_destroy(plan)
	frame := make([]f64, n_fft, context.temp_allocator)
	defer delete(frame, context.temp_allocator)
	for t in 0 ..< frames {
		start := t * cfg.hop_length
		for i in 0 ..< n_fft {
			frame[i] = window[i] * padded[start + i]
		}
		rfft(plan, frame, s.data[t * bins:(t + 1) * bins])
	}
	return s
}

// The inverse STFT by weighted overlap-add, as librosa.istft: each frame's
// inverse FFT is multiplied by the window, overlap-added, and divided by the
// summed squared window wherever that sum is non-zero. `length` < 0 gives
// the natural length (n_fft + hop * (frames - 1), minus the centring
// padding); otherwise the output is cut or zero-padded to `length`, and
// frames that lie wholly past it are not used.
istft :: proc(s: Spectrogram, cfg: Stft_Config, length := -1, allocator := context.allocator) -> []f64 {
	n_fft := cfg.n_fft
	hop := cfg.hop_length
	assert(s.bins == n_fft / 2 + 1, "istft: spectrogram bins do not match n_fft")
	n_frames := s.frames
	if length >= 0 {
		padded_length := cfg.center ? length + 2 * (n_fft / 2) : length
		n_frames = min(n_frames, (padded_length + hop - 1) / hop)
	}
	out_len := length
	if length < 0 {
		out_len = max(0, n_fft + hop * (n_frames - 1) - (cfg.center ? 2 * (n_fft / 2) : 0))
	}
	y := make([]f64, out_len, allocator)
	if n_frames <= 0 {
		return y
	}

	window := stft_window(cfg, context.temp_allocator)
	defer delete(window, context.temp_allocator)
	full_len := n_fft + hop * (n_frames - 1)
	acc := make([]f64, full_len, context.temp_allocator)
	defer delete(acc, context.temp_allocator)
	wss := make([]f64, full_len, context.temp_allocator)
	defer delete(wss, context.temp_allocator)
	plan := rfft_plan_make(n_fft, context.temp_allocator)
	defer rfft_plan_destroy(plan)
	frame := make([]f64, n_fft, context.temp_allocator)
	defer delete(frame, context.temp_allocator)
	for t in 0 ..< n_frames {
		irfft(plan, s.data[t * s.bins:(t + 1) * s.bins], frame)
		start := t * hop
		for i in 0 ..< n_fft {
			acc[start + i] += window[i] * frame[i]
			wss[start + i] += window[i] * window[i]
		}
	}
	offset := cfg.center ? n_fft / 2 : 0
	TINY :: 2.2250738585072014e-308 // smallest normal float64, librosa's threshold
	for i in 0 ..< out_len {
		j := i + offset
		if j >= full_len {
			break
		}
		v := acc[j]
		if wss[j] > TINY {
			v /= wss[j]
		}
		y[i] = v
	}
	return y
}

// |S| per bin, frames-major like the spectrogram.
magnitude :: proc(s: Spectrogram, allocator := context.allocator) -> []f64 {
	out := make([]f64, len(s.data), allocator)
	for v, i in s.data {
		out[i] = abs(v)
	}
	return out
}

// Frame energy: the L2 norm of each frame's magnitude spectrum (the energy
// feature of FastSpeech 2).
frame_energy :: proc(s: Spectrogram, allocator := context.allocator) -> []f64 {
	out := make([]f64, s.frames, allocator)
	for t in 0 ..< s.frames {
		e := 0.0
		for v in s.data[t * s.bins:(t + 1) * s.bins] {
			e += real(v) * real(v) + imag(v) * imag(v)
		}
		out[t] = math.sqrt(e)
	}
	return out
}

// The analysis window: Hann of win_length, centred in n_fft.
stft_window :: proc(cfg: Stft_Config, allocator := context.allocator) -> []f64 {
	w := hann_window(cfg.win_length, context.temp_allocator)
	defer delete(w, context.temp_allocator)
	return pad_center(w, cfg.n_fft, allocator)
}

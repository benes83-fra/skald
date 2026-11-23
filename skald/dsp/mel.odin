package dsp

import "base:runtime"
import "core:math"

Mel_Scale :: enum u8 {
	Slaney, // linear below 1 kHz, logarithmic above (librosa's default, Auditory Toolbox)
	Htk,    // 2595 log10(1 + f / 700)
}

Mel_Norm :: enum u8 {
	Slaney, // each filter scaled to unit area: 2 / (upper edge - lower edge) in Hz
	None,   // peak 1
}

hz_to_mel :: proc(f: f64, scale: Mel_Scale) -> f64 {
	if scale == .Htk {
		return 2595.0 * math.log10(1.0 + f / 700.0)
	}
	F_SP :: 200.0 / 3
	MIN_LOG_HZ :: 1000.0
	min_log_mel := MIN_LOG_HZ / F_SP
	logstep := math.ln(f64(6.4)) / 27.0
	if f >= MIN_LOG_HZ {
		return min_log_mel + math.ln(f / MIN_LOG_HZ) / logstep
	}
	return f / F_SP
}

mel_to_hz :: proc(m: f64, scale: Mel_Scale) -> f64 {
	if scale == .Htk {
		return 700.0 * (math.pow(10.0, m / 2595.0) - 1.0)
	}
	F_SP :: 200.0 / 3
	MIN_LOG_HZ :: 1000.0
	min_log_mel := MIN_LOG_HZ / F_SP
	logstep := math.ln(f64(6.4)) / 27.0
	if m >= min_log_mel {
		return MIN_LOG_HZ * math.exp(logstep * (m - min_log_mel))
	}
	return F_SP * m
}

// A mel filterbank: n_mels triangular filters over the n_fft/2 + 1 STFT bins,
// row-major weights[m * bins + k], as librosa.filters.mel.
Mel_Filterbank :: struct {
	weights:   []f64,
	n_mels:    int,
	bins:      int,
	allocator: runtime.Allocator,
}

// Filters with edges equally spaced on the mel scale between fmin and fmax
// (fmax <= 0 means sample_rate / 2).
mel_filterbank :: proc(sample_rate: f64, n_fft, n_mels: int, fmin: f64 = 0, fmax: f64 = 0, scale := Mel_Scale.Slaney, norm := Mel_Norm.Slaney, allocator := context.allocator) -> Mel_Filterbank {
	top := fmax > 0 ? fmax : sample_rate / 2
	bins := n_fft / 2 + 1
	fb := Mel_Filterbank {
		weights   = make([]f64, n_mels * bins, allocator),
		n_mels    = n_mels,
		bins      = bins,
		allocator = allocator,
	}
	// n_mels + 2 band edges: numpy.linspace on the mel scale, back to Hz
	edges := make([]f64, n_mels + 2, context.temp_allocator)
	defer delete(edges, context.temp_allocator)
	lo := hz_to_mel(fmin, scale)
	hi := hz_to_mel(top, scale)
	num := n_mels + 2
	step := (hi - lo) / f64(num - 1)
	for i in 0 ..< num {
		m := i == num - 1 ? hi : f64(i) * step + lo
		edges[i] = mel_to_hz(m, scale)
	}
	// FFT bin centre frequencies (numpy.fft.rfftfreq)
	freqs := make([]f64, bins, context.temp_allocator)
	defer delete(freqs, context.temp_allocator)
	val := 1.0 / (f64(n_fft) * (1.0 / sample_rate))
	for k in 0 ..< bins {
		freqs[k] = f64(k) * val
	}
	for m in 0 ..< n_mels {
		d_lo := edges[m + 1] - edges[m]
		d_hi := edges[m + 2] - edges[m + 1]
		enorm := norm == .Slaney ? 2.0 / (edges[m + 2] - edges[m]) : 1.0
		for k in 0 ..< bins {
			lower := -(edges[m] - freqs[k]) / d_lo
			upper := (edges[m + 2] - freqs[k]) / d_hi
			w := max(0, min(lower, upper))
			fb.weights[m * bins + k] = norm == .Slaney ? w * enorm : w
		}
	}
	return fb
}

mel_filterbank_destroy :: proc(fb: ^Mel_Filterbank) {
	delete(fb.weights, fb.allocator)
	fb^ = {}
}

// Settings for log-mel features.
Mel_Config :: struct {
	sample_rate: f64,
	stft:        Stft_Config,
	n_mels:      int,
	fmin, fmax:  f64, // fmax <= 0: sample_rate / 2
	scale:       Mel_Scale,
	norm:        Mel_Norm,
	power:       f64, // 1 = magnitude, 2 = power spectrum
	log_floor:   f64, // log(max(mel, log_floor))
}

// skald's acoustic features: 24 kHz, n_fft 1024, hop 256, 100 Slaney mel
// bands over 0-12 kHz of the magnitude spectrum, natural log floored at 1e-5.
MEL_24K :: Mel_Config {
	sample_rate = 24000,
	stft        = STFT_24K,
	n_mels      = 100,
	fmin        = 0,
	fmax        = 0,
	scale       = .Slaney,
	norm        = .Slaney,
	power       = 1,
	log_floor   = 1e-5,
}

// A mel spectrogram, frames-major: data[t * n_mels + m].
Mel_Spectrogram :: struct {
	data:      []f64,
	frames:    int,
	n_mels:    int,
	allocator: runtime.Allocator,
}

mel_spectrogram_destroy :: proc(m: ^Mel_Spectrogram) {
	delete(m.data, m.allocator)
	m^ = {}
}

// mel[t, m] = sum_k weights[m, k] |S[t, k]|^power, as
// librosa.feature.melspectrogram with the same settings.
mel_spectrogram :: proc(x: []f64, cfg: Mel_Config, allocator := context.allocator) -> Mel_Spectrogram {
	s := stft(x, cfg.stft, context.temp_allocator)
	defer spectrogram_destroy(&s)
	fb := mel_filterbank(cfg.sample_rate, cfg.stft.n_fft, cfg.n_mels, cfg.fmin, cfg.fmax, cfg.scale, cfg.norm, context.temp_allocator)
	defer mel_filterbank_destroy(&fb)
	return mel_from_spectrogram(s, fb, cfg.power, allocator)
}

mel_from_spectrogram :: proc(s: Spectrogram, fb: Mel_Filterbank, power: f64, allocator := context.allocator) -> Mel_Spectrogram {
	assert(s.bins == fb.bins)
	out := Mel_Spectrogram {
		data      = make([]f64, s.frames * fb.n_mels, allocator),
		frames    = s.frames,
		n_mels    = fb.n_mels,
		allocator = allocator,
	}
	mag := make([]f64, s.bins, context.temp_allocator)
	defer delete(mag, context.temp_allocator)
	for t in 0 ..< s.frames {
		for k in 0 ..< s.bins {
			a := abs(s.data[t * s.bins + k])
			mag[k] = power == 1 ? a : power == 2 ? a * a : math.pow(a, power)
		}
		for m in 0 ..< fb.n_mels {
			w := fb.weights[m * fb.bins:(m + 1) * fb.bins]
			acc := 0.0
			for k in 0 ..< s.bins {
				acc += w[k] * mag[k]
			}
			out.data[t * fb.n_mels + m] = acc
		}
	}
	return out
}

// log(max(mel, cfg.log_floor)) of the mel spectrogram of x: skald's acoustic features.
log_mel_spectrogram :: proc(x: []f64, cfg := MEL_24K, allocator := context.allocator) -> Mel_Spectrogram {
	m := mel_spectrogram(x, cfg, allocator)
	for &v in m.data {
		v = math.ln(max(v, cfg.log_floor))
	}
	return m
}

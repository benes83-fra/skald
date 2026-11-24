package data

import audio "../audio"
import dsp "../dsp"
import "base:runtime"
import "core:fmt"
import "core:math"

// How audio becomes features: the sample rate everything is resampled to,
// the log-mel settings, the F0 settings (frames aligned with the mel frames)
// and silence trimming.
Feature_Config :: struct {
	sample_rate: int,
	mel:         dsp.Mel_Config,
	f0:          dsp.F0_Config,
	trim:        audio.Silence_Params, // top_db <= 0: no trimming
}

// skald's features: 24 kHz; 100-band log-mel (n_fft 1024, hop 256); pYIN F0
// over 65-800 Hz on the same frames; frame energy; leading and trailing
// audio more than 40 dB below the loudest frame trimmed, measured on
// 1024-sample frames every 256 samples.
FEATURES_24K :: Feature_Config {
	sample_rate = 24000,
	mel = dsp.MEL_24K,
	f0 = dsp.F0_24K,
	trim = {top_db = 40, frame_length = 1024, hop_length = 256},
}

// The features of one utterance, frames-major, as float32: mel[t * n_mels + m]
// (natural log), f0[t] in Hz (0 where pYIN finds no voicing), energy[t] (the
// L2 norm of the frame's magnitude spectrum), and the symbol ids of its text.
Features :: struct {
	frames:    int,
	n_mels:    int,
	mel:       []f32,
	f0:        []f32,
	energy:    []f32,
	symbols:   []u8,
	allocator: runtime.Allocator,
}

features_destroy :: proc(f: ^Features) {
	context.allocator = f.allocator
	delete(f.mel)
	delete(f.f0)
	delete(f.energy)
	delete(f.symbols)
	f^ = {}
}

// Where the features came from in the audio: the trimmed range
// [trim_start, trim_end) of the mono `samples`-long signal at the feature
// sample rate.
Feature_Span :: struct {
	trim_start, trim_end, samples: int,
}

// The settings as one line of text, stored with prepared features so a
// resumed preparation can tell whether its settings changed.
feature_config_line :: proc(cfg: Feature_Config, allocator := context.allocator) -> string {
	return fmt.aprintf(
		"skald-features 1 sample_rate=%d n_fft=%d hop=%d win=%d pad=%v n_mels=%d fmin=%v fmax=%v scale=%v norm=%v power=%v log_floor=%v f0=pyin f0_min=%v f0_max=%v f0_frame=%d f0_win=%d trim_db=%v trim_frame=%d trim_hop=%d",
		cfg.sample_rate,
		cfg.mel.stft.n_fft,
		cfg.mel.stft.hop_length,
		cfg.mel.stft.win_length,
		cfg.mel.stft.pad_mode,
		cfg.mel.n_mels,
		cfg.mel.fmin,
		cfg.mel.fmax,
		cfg.mel.scale,
		cfg.mel.norm,
		cfg.mel.power,
		cfg.mel.log_floor,
		cfg.f0.fmin,
		cfg.f0.fmax,
		cfg.f0.frame_length,
		cfg.f0.win_length,
		cfg.trim.top_db,
		cfg.trim.frame_length,
		cfg.trim.hop_length,
		allocator = allocator,
	)
}

// Checks that the F0 frames line up with the mel frames and the rates agree.
feature_config_valid :: proc(cfg: Feature_Config) -> bool {
	m, f := cfg.mel, cfg.f0
	return(
		cfg.sample_rate > 0 &&
		f64(cfg.sample_rate) == m.sample_rate &&
		f64(cfg.sample_rate) == f.sample_rate &&
		m.stft.center &&
		f.center &&
		m.stft.hop_length == f.hop_length &&
		m.stft.n_fft == f.frame_length &&
		dsp.f0_config_valid(f) \
	)
}

// Turns audio into the mono, resampled and trimmed signal the features are
// computed from (allocated), with its place in the untrimmed signal. False
// if resampling fails or less than one FFT window of audio is left.
feature_signal :: proc(a: audio.Audio, cfg: Feature_Config, allocator := context.allocator) -> (x: []f64, span: Feature_Span, ok: bool) {
	mono := a.channels == 1 ? a : audio.downmix(a, context.temp_allocator)
	defer if a.channels != 1 {
		audio.audio_destroy(&mono)
	}
	rs := mono
	if mono.sample_rate != cfg.sample_rate {
		rok: bool
		rs, rok = audio.resample(mono, cfg.sample_rate, context.temp_allocator)
		if !rok {
			return nil, {}, false
		}
	}
	defer if mono.sample_rate != cfg.sample_rate {
		audio.audio_destroy(&rs)
	}
	n := len(rs.samples)
	span = {0, n, n}
	if cfg.trim.top_db > 0 {
		span.trim_start, span.trim_end = audio.trim_range(rs, cfg.trim)
	}
	if span.trim_end - span.trim_start < cfg.mel.stft.n_fft {
		return nil, span, false
	}
	x = make([]f64, span.trim_end - span.trim_start, allocator)
	copy(x, rs.samples[span.trim_start:span.trim_end])
	return x, span, true
}

// The features of a prepared signal (from feature_signal): log-mel, F0 and
// energy. The log-mel equals dsp.log_mel_spectrogram(x, cfg.mel) and the F0
// dsp.pyin(x, cfg.f0) (unvoiced as 0), rounded to float32. `symbols` stays
// empty. False if the settings are invalid.
compute_features :: proc(x: []f64, cfg: Feature_Config, allocator := context.allocator) -> (f: Features, ok: bool) {
	if !feature_config_valid(cfg) {
		return {}, false
	}
	s := dsp.stft(x, cfg.mel.stft, context.temp_allocator)
	defer dsp.spectrogram_destroy(&s)
	fb := dsp.mel_filterbank(cfg.mel.sample_rate, cfg.mel.stft.n_fft, cfg.mel.n_mels, cfg.mel.fmin, cfg.mel.fmax, cfg.mel.scale, cfg.mel.norm, context.temp_allocator)
	defer dsp.mel_filterbank_destroy(&fb)
	mel := dsp.mel_from_spectrogram(s, fb, cfg.mel.power, context.temp_allocator)
	defer dsp.mel_spectrogram_destroy(&mel)
	energy := dsp.frame_energy(s, context.temp_allocator)
	defer delete(energy, context.temp_allocator)
	pitch, pok := dsp.pyin(x, cfg.f0, allocator = context.temp_allocator)
	if !pok {
		return {}, false
	}
	defer dsp.pitch_destroy(&pitch)
	if len(pitch.f0) != s.frames {
		return {}, false
	}

	context.allocator = allocator
	f = Features {
		frames    = s.frames,
		n_mels    = mel.n_mels,
		mel       = make([]f32, len(mel.data)),
		f0        = make([]f32, s.frames),
		energy    = make([]f32, s.frames),
		symbols   = make([]u8, 0),
		allocator = allocator,
	}
	for v, i in mel.data {
		f.mel[i] = f32(math.ln(max(v, cfg.mel.log_floor)))
	}
	for t in 0 ..< s.frames {
		f.energy[t] = f32(energy[t])
		f.f0[t] = pitch.voiced[t] ? f32(pitch.f0[t]) : 0
	}
	return f, true
}

package speaker

import audio "../audio"
import data "../data"
import dsp "../dsp"
import "core:math"

// The log-mel settings of an encoder configuration: Slaney mel bands of the
// magnitude spectrum over 0 to half the sample rate, periodic Hann window,
// reflect-padded centred frames.
mel_config :: proc(cfg: Encoder_Config) -> dsp.Mel_Config {
	return dsp.Mel_Config {
		sample_rate = f64(cfg.sample_rate),
		stft = {n_fft = cfg.n_fft, hop_length = cfg.hop, win_length = cfg.win_length, center = true, pad_mode = .Reflect},
		n_mels = cfg.n_mels,
		scale = .Slaney,
		norm = .Slaney,
		power = 1,
		log_floor = cfg.mel_floor,
	}
}

// Leading and trailing audio more than 40 dB below the loudest frame is
// trimmed (frames of n_fft samples every hop).
silence_params :: proc(cfg: Encoder_Config) -> audio.Silence_Params {
	return {top_db = 40, frame_length = cfg.n_fft, hop_length = cfg.hop}
}

// The encoder's features of mono samples at cfg.sample_rate: leading and
// trailing silence trimmed, the rest scaled to an RMS of cfg.level_db dBFS,
// its log-mel. False if less than one window of audio is left or it is
// silent.
utterance_mel :: proc(x: []f64, cfg: Encoder_Config, allocator := context.allocator) -> (m: dsp.Mel_Spectrogram, ok: bool) {
	a := audio.Audio {
		samples     = x,
		channels    = 1,
		sample_rate = cfg.sample_rate,
	}
	lo, hi := audio.trim_range(a, silence_params(cfg))
	if hi - lo < cfg.n_fft {
		return {}, false
	}
	sq := 0.0
	for v in x[lo:hi] {sq += v * v}
	rms := math.sqrt(sq / f64(hi - lo))
	if rms <= 0 {
		return {}, false
	}
	g := math.pow(10, cfg.level_db / 20) / rms
	y := make([]f64, hi - lo, context.temp_allocator)
	for v, i in x[lo:hi] {y[i] = g * v}
	return dsp.log_mel_spectrogram(y, mel_config(cfg), allocator), true
}

// utterance_mel of an audio file (any format audio_decode reads, any rate).
utterance_mel_file :: proc(path: string, cfg: Encoder_Config, allocator := context.allocator) -> (m: dsp.Mel_Spectrogram, ok: bool) {
	x := data.load_mono(path, cfg.sample_rate, context.temp_allocator) or_return
	return utterance_mel(x, cfg, allocator)
}

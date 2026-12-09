package acoustic

import gpu "../../wotan/wotan/gpu"
import nn "../../wotan/wotan/nn"
import t "../../wotan/wotan/tensor"
import dsp "../dsp"
import "core:math"

// A synthesised utterance: the log-mel [frames, n_mels] and each symbol's
// predicted frames.
Synthesis :: struct {
	mel:       dsp.Mel_Spectrogram,
	durations: []int,
}

synthesis_destroy :: proc(s: ^Synthesis) {
	dsp.mel_spectrogram_destroy(&s.mel)
	delete(s.durations)
	s^ = {}
}

// Inference for one symbol sequence: encoder, predicted durations
// (exp(prediction) - 1, rounded, at least 0; `pace` > 1 speaks slower),
// predicted pitch and energy, length regulator, decoder and postnet. A
// multi-speaker model needs `speaker`, a speaker embedding of length
// cfg.speaker_dim (the voice to speak in); an adapted model speaks in its own
// voice (m.voice) when `speaker` is nil. The model may be on the CPU or the
// GPU. False for an empty input or a missing speaker embedding.
synthesize :: proc(m: ^Acoustic_Model, symbols: []int, pace := 1.0, speaker: []f64 = nil, allocator := context.allocator) -> (out: Synthesis, ok: bool) {
	S := len(symbols)
	speaker := speaker
	if speaker == nil && m.voice != nil {
		speaker = t.tensor_values(m.voice)[:m.cfg.speaker_dim]
	}
	if S == 0 || (m.cfg.speaker_dim > 0 && len(speaker) != m.cfg.speaker_dim) {
		return {}, false
	}
	cfg := m.cfg
	on_device := t.tensor_is_on_device(m.embed.weight)
	ids := make([]f64, S, context.temp_allocator)
	ones := make([]f64, S, context.temp_allocator)
	for s, i in symbols {
		ids[i] = f64(s)
		ones[i] = 1
	}
	ids_t := konst_new(ids, {1, S, 1, 1}, 1, S)
	mask_t := konst_new(ones, {1, S, 1, 1}, 1, S)
	spk_t: ^t.Tensor
	if m.cfg.speaker_dim > 0 {
		spk_t = konst_new(speaker, {1, m.cfg.speaker_dim, 1, 1}, 1, m.cfg.speaker_dim)
		if on_device {gpu.to_device(spk_t)}
	}
	defer {
		t.tensor_free(ids_t)
		t.tensor_free(mask_t)
		if spk_t != nil {t.tensor_free(spk_t)}
	}
	if on_device {gpu.to_device([]^t.Tensor{ids_t, mask_t})}

	scope: t.Graph_Scope
	defer t.graph_scope_destroy(&scope)
	t.graph_begin(&scope, no_grad = true)
	x := nn.positional_encoding_forward(&m.pos, nn.embedding_layer_forward(&m.embed, ids_t))
	for &b in m.encoder {x = fft_block_forward(&b, x, mask_t, 0, false)}
	x = add_speaker(m, x, spk_t, 1, S)
	dur_pred := t.tensor_values(predictor_forward(&m.duration, x, 0, false))
	durations := make([]int, S, allocator)
	T := 0
	for i in 0 ..< S {
		durations[i] = max(int(math.round((math.exp(dur_pred[i]) - 1) * pace)), 0)
		T += durations[i]
	}
	if T == 0 {
		durations[S / 2] = 1
		T = 1
	}
	T = min(T, MAX_FRAMES)
	pitch := predictor_forward(&m.pitch, x, 0, false)
	x = t.tensor_add(x, nn.conv1d_layer_forward(&m.pitch_embed, pitch))
	energy := predictor_forward(&m.energy, x, 0, false)
	x = t.tensor_add(x, nn.conv1d_layer_forward(&m.energy_embed, energy))
	y, _ := t.tensor_length_regulate(x, durations, T, allocator = t.graph_allocator(&scope))
	y = nn.positional_encoding_forward(&m.pos, y)
	frame_mask := make([]f64, T, context.temp_allocator)
	for &v in frame_mask {v = 1}
	fm := konst_new(frame_mask, {1, T, 1, 1}, 1, T)
	defer t.tensor_free(fm)
	if on_device {gpu.to_device(fm)}
	y = decoder_forward(m, y, fm, spk_t, 1, T, false)
	mel := t.tensor_reshape(nn.linear_forward(&m.mel_out, y), {1, T, cfg.n_mels, 1})
	post := postnet_forward(m, mel, false)
	vals := t.tensor_values(post)
	out.mel = dsp.Mel_Spectrogram {
		data      = make([]f64, T * cfg.n_mels, allocator),
		frames    = T,
		n_mels    = cfg.n_mels,
		allocator = allocator,
	}
	copy(out.mel.data, vals[:T * cfg.n_mels])
	t.graph_end(&scope)
	out.durations = durations
	return out, true
}

// Audio (24 kHz samples) from a log-mel spectrogram of skald's features
// (dsp.MEL_24K): the filterbank's pseudo-inverse, then Griffin-Lim with
// `iterations` iterations.
mel_to_audio :: proc(log_mel: dsp.Mel_Spectrogram, iterations := 64, allocator := context.allocator) -> []f64 {
	cfg := dsp.MEL_24K
	fb := dsp.mel_filterbank(cfg.sample_rate, cfg.stft.n_fft, cfg.n_mels, cfg.fmin, cfg.fmax, cfg.scale, cfg.norm, context.temp_allocator)
	defer dsp.mel_filterbank_destroy(&fb)
	pinv, ok := dsp.mel_pseudo_inverse(fb, context.temp_allocator)
	assert(ok)
	defer delete(pinv, context.temp_allocator)
	mag := dsp.mel_to_magnitude(log_mel, pinv, fb.bins, context.temp_allocator)
	defer delete(mag, context.temp_allocator)
	return dsp.griffin_lim(mag, log_mel.frames, cfg.stft, n_iter = iterations, allocator = allocator)
}

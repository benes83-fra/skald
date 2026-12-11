package eval

import audio "../audio"
import dsp "../dsp"
import speaker "../speaker"
import "core:math"

// Speaker embeddings (unit length) of mono clips at `rate`, with the
// encoder (on the GPU if its parameters are there). False if a clip cannot
// be resampled or has less than one window of non-silent audio.
embed_clips :: proc(enc: ^speaker.Encoder, clips: [][]f64, rate: int, allocator := context.allocator) -> (emb: [][]f64, ok: bool) {
	mels := make([]dsp.Mel_Spectrogram, len(clips), context.temp_allocator)
	for x, i in clips {
		y := x
		if rate != enc.cfg.sample_rate {
			r := audio.resample(audio.Audio{samples = x, channels = 1, sample_rate = rate}, enc.cfg.sample_rate, context.temp_allocator) or_return
			y = r.samples
		}
		mels[i] = speaker.utterance_mel(y, enc.cfg, context.temp_allocator) or_return
	}
	if len(clips) == 0 {return make([][]f64, 0, allocator), true}
	return speaker.embed_utterances(enc, mels, allocator = allocator), true
}

// The enrolment of a speaker: the mean of embeddings, scaled to unit length
// (zero if the mean is zero).
enrolment :: proc(emb: [][]f64, allocator := context.allocator) -> []f64 {
	if len(emb) == 0 {return nil}
	v := make([]f64, len(emb[0]), allocator)
	for row in emb {
		for x, k in row {v[k] += x}
	}
	n := 0.0
	for x in v {n += x * x}
	n = math.sqrt(n)
	if n > 0 {
		for &x in v {x /= n}
	}
	return v
}

cosine :: proc(a, b: []f64) -> f64 {
	s, na, nb := 0.0, 0.0, 0.0
	for x, i in a {
		s += x * b[i]
		na += x * x
		nb += b[i] * b[i]
	}
	return na > 0 && nb > 0 ? s / math.sqrt(na * nb) : 0
}

// Verification trials of test embeddings against enrolments: every
// embedding of speaker s (test[s]) scored by cosine against every enrolment;
// against enrols[s] it is a target trial (same), against the others a
// non-target trial (other). Speakers without test embeddings add none.
Trials :: struct {
	same, other: [dynamic]f64,
}

trials_destroy :: proc(t: ^Trials) {
	delete(t.same)
	delete(t.other)
}

speaker_trials :: proc(test: [][][]f64, enrols: [][]f64, allocator := context.allocator) -> (t: Trials) {
	t.same = make([dynamic]f64, allocator)
	t.other = make([dynamic]f64, allocator)
	for per, s in test {
		for e in per {
			for en, j in enrols {
				append(j == s ? &t.same : &t.other, cosine(e, en))
			}
		}
	}
	return
}

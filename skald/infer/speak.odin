package infer

import gpu "../../wotan/wotan/gpu"
import acoustic "../acoustic"
import text "../text"
import vocoder "../vocoder"
import "core:time"

// Text is spoken one sentence at a time: the symbols of the whole text are
// split after each sentence-final mark (. ? !), and a sentence longer than
// MAX_SENTENCE_SYMBOLS is split further after a , ; or :, or else at a word
// boundary. Each part is synthesised and vocoded alone (so memory does not
// grow with the length of the text), and the parts are joined with a pause.

// About 1,000–1,500 frames of speech, inside the model's limit
// (acoustic.MAX_FRAMES).
MAX_SENTENCE_SYMBOLS :: 200
SENTENCE_PAUSE_SECONDS :: 0.3 // after . ? !
PHRASE_PAUSE_SECONDS :: 0.1 // after a split at , ; : or a word boundary

// A part of a symbol sequence, [start, end), and the pause after it.
Sentence_Span :: struct {
	start, end: int,
	pause:      f64, // seconds
}

@(private)
is_symbol :: proc(id: int, mark: u8) -> bool {
	m, ok := text.punctuation_symbol(mark)
	return ok && id == m
}

@(private)
is_sentence_end :: proc(id: int) -> bool {
	return is_symbol(id, '.') || is_symbol(id, '?') || is_symbol(id, '!')
}

@(private)
is_phrase_end :: proc(id: int) -> bool {
	return is_symbol(id, ',') || is_symbol(id, ';') || is_symbol(id, ':')
}

// The parts `symbols` is spoken in (see above), allocated with `allocator`.
// No part is longer than `max_symbols`, none is empty, and a part never
// begins with a word boundary. The last part has no pause.
sentence_spans :: proc(symbols: []int, max_symbols := MAX_SENTENCE_SYMBOLS, allocator := context.allocator) -> []Sentence_Span {
	spans := make([dynamic]Sentence_Span, allocator)
	start := 0
	add :: proc(spans: ^[dynamic]Sentence_Span, symbols: []int, start, end: int, pause: f64) -> int {
		if end > start {append(spans, Sentence_Span{start, end, pause})}
		next := end
		for next < len(symbols) && symbols[next] == text.SYMBOL_WORD_BOUNDARY {next += 1}
		return next
	}
	for start < len(symbols) {
		end := start
		for end < len(symbols) && end - start < max_symbols && !is_sentence_end(symbols[end]) {end += 1}
		if end < len(symbols) && is_sentence_end(symbols[end]) && end + 1 - start <= max_symbols {
			start = add(&spans, symbols, start, end + 1, SENTENCE_PAUSE_SECONDS)
			continue
		}
		if end >= len(symbols) {
			start = add(&spans, symbols, start, len(symbols), 0)
			continue
		}
		// too long: the last phrase mark, else the last word boundary, else cut
		limit := start + max_symbols
		cut := -1
		for i := limit - 1; i > start; i -= 1 {
			if is_phrase_end(symbols[i]) {
				cut = i + 1
				break
			}
		}
		if cut < 0 {
			for i := limit - 1; i > start; i -= 1 {
				if symbols[i] == text.SYMBOL_WORD_BOUNDARY {
					cut = i
					break
				}
			}
		}
		if cut < 0 {cut = limit}
		start = add(&spans, symbols, start, cut, PHRASE_PAUSE_SECONDS)
	}
	if len(spans) > 0 {spans[len(spans) - 1].pause = 0}
	return spans[:]
}

// Moves the voice's models to the GPU (gpu.init must have succeeded).
voice_to_device :: proc(v: ^Voice) {
	ps := acoustic.acoustic_parameters(&v.acoustic, context.temp_allocator)
	gpu.to_device(ps[:])
	vp := vocoder.generator_parameters(&v.vocoder, context.temp_allocator)
	gpu.to_device(vp[:])
	vc := vocoder.generator_constants(&v.vocoder)
	gpu.to_device(vc[:])
}

// The text front end of the voice: its dictionary, then its G2P model.
voice_frontend :: proc(v: ^Voice) -> text.Frontend {
	return text.Frontend{lexicon = &v.lexicon, g2p = &v.g2p}
}

Speech :: struct {
	samples:   []f64,
	rate:      int,
	symbols:   []int, // of the whole text
	sentences: int, // parts synthesised
	seconds:   f64, // wall-clock time of the synthesis (front end included)
}

speech_destroy :: proc(s: ^Speech) {
	delete(s.samples)
	delete(s.symbols)
	s^ = {}
}

// The real-time factor: synthesis time over audio length.
speech_rtf :: proc(s: Speech) -> f64 {
	audio := f64(len(s.samples)) / f64(max(s.rate, 1))
	return audio > 0 ? s.seconds / audio : 0
}

// Speaks `input` in the voice (on the host or the GPU): text to symbols,
// then sentence by sentence the acoustic model and the vocoder. A
// multi-speaker model without a voice of its own speaks with the bundle's
// speaker embedding. `pace` > 1 speaks slower. False if the text has nothing
// to say.
speak :: proc(v: ^Voice, input: string, pace := 1.0, allocator := context.allocator) -> (s: Speech, ok: bool) {
	start := time.tick_now()
	r, rok := text.text_to_symbols(voice_frontend(v), input)
	if !rok {return {}, false}
	defer text.front_result_destroy(&r)
	spans := sentence_spans(r.symbols, allocator = context.temp_allocator)
	if len(spans) == 0 {return {}, false}
	rate := v.vocoder.cfg.sample_rate
	out := make([dynamic]f64, allocator)
	spk: []f64 = v.acoustic.voice == nil ? v.speaker : nil
	for sp in spans {
		syn, sok := acoustic.synthesize(&v.acoustic, r.symbols[sp.start:sp.end], pace, spk)
		if !sok {
			delete(out)
			return {}, false
		}
		// the vocoder gives (frames - 1)·hop samples: nothing for one frame
		if syn.mel.frames >= 2 {
			y := vocoder.vocode(&v.vocoder, syn.mel, allocator = context.temp_allocator)
			append(&out, ..y)
			delete(y, context.temp_allocator)
		}
		acoustic.synthesis_destroy(&syn)
		pause := int(sp.pause * f64(rate) + 0.5)
		for _ in 0 ..< pause {append(&out, 0)}
	}
	s.symbols = make([]int, len(r.symbols), allocator)
	copy(s.symbols, r.symbols)
	s.samples = out[:]
	s.rate = rate
	s.sentences = len(spans)
	s.seconds = time.duration_seconds(time.tick_since(start))
	return s, true
}

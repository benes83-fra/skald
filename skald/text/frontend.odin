package text

import "core:strings"

// Text to the symbol ids of the acoustic model (see SYMBOL_* in
// phonemes.odin): normalise, look every word up in the lexicon (its first
// pronunciation), then in the extra lexicon, and pronounce the remaining
// words with the G2P model.
Frontend :: struct {
	lexicon: ^Lexicon,
	extra:   ^Lexicon, // optional: more words, for example G2P pronunciations made in advance
	g2p:     ^G2P_Model, // nil: words in neither lexicon make the conversion fail
}

// Where a word's pronunciation came from.
Pron_Source :: enum u8 {
	Lexicon,
	G2P,
	Extra,
}

// The distinct normalised words of `input` that are in neither lexicon of
// `fe`, in order of first appearance (strings allocated).
unknown_words :: proc(fe: Frontend, input: string, allocator := context.allocator) -> [dynamic]string {
	normalized := normalize(input, context.temp_allocator)
	defer delete(normalized, context.temp_allocator)
	fields := strings.fields(normalized, context.temp_allocator)
	defer delete(fields, context.temp_allocator)
	out := make([dynamic]string, allocator)
	outer: for f in fields {
		if len(f) == 1 {
			if _, is_punct := punctuation_symbol(f[0]); is_punct {
				continue
			}
		}
		if _, found := lexicon_lookup(fe.lexicon, f); found {
			continue
		}
		if _, found := extra_lookup(fe, f); found {
			continue
		}
		for w in out {
			if w == f {
				continue outer
			}
		}
		append(&out, strings.clone(f, allocator))
	}
	return out
}

// One normalised token: a word with its pronunciation, or a punctuation mark.
Front_Token :: struct {
	word:        string, // the normalised word or punctuation mark
	phones:      []u8, // ARPAbet ids; empty for punctuation
	source:      Pron_Source,
	punctuation: bool,
}

Front_Result :: struct {
	tokens:  []Front_Token,
	symbols: []int, // symbol ids
	text:    string, // the normalised text the tokens point into
	g2p:     [dynamic][]u8, // pronunciations made by the G2P model (owned)
}

front_result_destroy :: proc(r: ^Front_Result) {
	delete(r.tokens)
	delete(r.symbols)
	delete(r.text)
	for p in r.g2p {
		delete(p)
	}
	delete(r.g2p)
	r^ = {}
}

// Converts text to symbols. Words follow each other with a word-boundary
// symbol between them; a punctuation mark replaces the boundary after its
// word. Returns false (and an empty result) if a word is neither in the
// lexicon nor pronounceable because there is no G2P model.
text_to_symbols :: proc(fe: Frontend, input: string, allocator := context.allocator) -> (r: Front_Result, ok: bool) {
	context.allocator = allocator
	r.text = normalize(input)
	fields := strings.fields(r.text, context.temp_allocator)
	defer delete(fields, context.temp_allocator)
	tokens := make([dynamic]Front_Token)
	r.g2p = make([dynamic][]u8)
	unknown := make([dynamic]string, context.temp_allocator)
	defer delete(unknown)
	unknown_at := make([dynamic]int, context.temp_allocator)
	defer delete(unknown_at)
	for f in fields {
		if len(f) == 1 {
			if _, is_punct := punctuation_symbol(f[0]); is_punct {
				append(&tokens, Front_Token{word = f, punctuation = true})
				continue
			}
		}
		if p, found := lexicon_lookup(fe.lexicon, f); found {
			append(&tokens, Front_Token{word = f, phones = p, source = .Lexicon})
		} else if p2, found2 := extra_lookup(fe, f); found2 {
			append(&tokens, Front_Token{word = f, phones = p2, source = .Extra})
		} else {
			append(&unknown, f)
			append(&unknown_at, len(tokens))
			append(&tokens, Front_Token{word = f, source = .G2P})
		}
	}
	if len(unknown) > 0 {
		if fe.g2p == nil {
			delete(tokens)
			front_result_destroy(&r)
			return {}, false
		}
		preds := g2p_predict(fe.g2p, unknown[:])
		defer delete(preds)
		for p, i in preds {
			append(&r.g2p, p)
			tokens[unknown_at[i]].phones = p
		}
	}
	r.tokens = tokens[:]

	symbols := make([dynamic]int)
	prev_word := false
	for tok in r.tokens {
		if tok.punctuation {
			id, _ := punctuation_symbol(tok.word[0])
			append(&symbols, id)
			prev_word = false
			continue
		}
		if prev_word {
			append(&symbols, SYMBOL_WORD_BOUNDARY)
		}
		for ph in tok.phones {
			append(&symbols, SYMBOL_PHONEME_BASE + int(ph))
		}
		prev_word = true
	}
	r.symbols = symbols[:]
	return r, true
}

@(private)
extra_lookup :: proc(fe: Frontend, word: string) -> (pron: []u8, ok: bool) {
	if fe.extra == nil {
		return nil, false
	}
	return lexicon_lookup(fe.extra, word)
}

// The symbols as readable text: phonemes separated by spaces, " | " for a
// word boundary, punctuation as itself.
symbols_to_string :: proc(symbols: []int, allocator := context.allocator) -> string {
	b := strings.builder_make(allocator)
	for s, i in symbols {
		if i > 0 {
			strings.write_byte(&b, ' ')
		}
		if s == SYMBOL_WORD_BOUNDARY {
			strings.write_byte(&b, '|')
		} else {
			strings.write_string(&b, symbol_name(s))
		}
	}
	return strings.to_string(b)
}

package text

import "base:runtime"
import "core:os"
import "core:strings"

// A pronouncing dictionary: lowercase words, each with one or more
// pronunciations as ARPAbet ids (see ARPABET_SYMBOLS).
Lexicon :: struct {
	entries:   map[string]Lexicon_Entry, // keys owned by the lexicon
	words:     [dynamic]string, // in file order (the same strings as the keys)
	prons:     [dynamic]Pron_Span, // all pronunciations, grouped by word
	phones:    [dynamic]u8, // ARPAbet ids of all pronunciations
	allocator: runtime.Allocator,
}

Lexicon_Entry :: struct {
	first: i32, // index of the word's first pronunciation in `prons`
	count: i32,
}

Pron_Span :: struct {
	offset: i32, // into `phones`
	length: i32,
}

// Reads a dictionary in the format of cmusphinx/cmudict's cmudict.dict:
// one pronunciation per line, `word P1 P2 ...`, alternatives as `word(2)`,
// comments after `#`. Words are lowercased. Returns false if the file
// cannot be read or a line has an unknown phoneme or no phonemes.
load_cmudict :: proc(path: string, allocator := context.allocator) -> (lex: Lexicon, ok: bool) {
	bytes, err := os.read_entire_file(path, context.temp_allocator)
	if err != nil {
		return {}, false
	}
	defer delete(bytes, context.temp_allocator)
	return parse_cmudict(string(bytes), allocator)
}

// parse_cmudict parses dictionary text (see load_cmudict).
parse_cmudict :: proc(content: string, allocator := context.allocator) -> (lex: Lexicon, ok: bool) {
	context.allocator = allocator
	lex = Lexicon {
		entries   = make(map[string]Lexicon_Entry),
		words     = make([dynamic]string),
		prons     = make([dynamic]Pron_Span),
		phones    = make([dynamic]u8),
		allocator = allocator,
	}
	// pronunciations of one word may be split across the file; collect them
	// per word first, then lay them out grouped
	pending := make(map[string][dynamic][2]i32, allocator = context.temp_allocator)
	defer {
		for _, v in pending {
			delete(v)
		}
		delete(pending)
	}
	raw := make([dynamic]u8, context.temp_allocator)
	defer delete(raw)

	rest := content
	for line in strings.split_lines_iterator(&rest) {
		l := line
		if i := strings.index_byte(l, '#'); i >= 0 {
			l = l[:i]
		}
		l = strings.trim_space(l)
		if len(l) == 0 {
			continue
		}
		fields := strings.fields(l, context.temp_allocator)
		defer delete(fields, context.temp_allocator)
		if len(fields) < 2 {
			lexicon_destroy(&lex)
			return {}, false
		}
		word := fields[0]
		if p := strings.index_byte(word, '('); p > 0 && word[len(word) - 1] == ')' {
			word = word[:p]
		}
		offset := i32(len(raw))
		for f in fields[1:] {
			id, known := arpabet_id(f)
			if !known {
				lexicon_destroy(&lex)
				return {}, false
			}
			append(&raw, u8(id))
		}
		key := strings.to_lower(word, context.temp_allocator)
		list, found := &pending[key]
		if !found {
			owned := strings.clone(key)
			append(&lex.words, owned)
			pending[owned] = make([dynamic][2]i32, context.temp_allocator)
			list = &pending[owned]
		}
		append(list, [2]i32{offset, i32(len(raw)) - offset})
	}
	for w in lex.words {
		spans := pending[w]
		lex.entries[w] = Lexicon_Entry{first = i32(len(lex.prons)), count = i32(len(spans))}
		for s in spans {
			append(&lex.prons, Pron_Span{offset = i32(len(lex.phones)), length = s[1]})
			append(&lex.phones, ..raw[s[0]:s[0] + s[1]])
		}
	}
	return lex, true
}

// An empty lexicon, for words added with lexicon_add.
lexicon_make :: proc(allocator := context.allocator) -> Lexicon {
	return Lexicon {
		entries = make(map[string]Lexicon_Entry, allocator = allocator),
		words = make([dynamic]string, allocator),
		prons = make([dynamic]Pron_Span, allocator),
		phones = make([dynamic]u8, allocator),
		allocator = allocator,
	}
}

// Adds a word (lowercased) with one pronunciation; false if the word is
// already in the lexicon or the pronunciation is empty. Adding may move the
// phonemes: slices returned by earlier lookups become invalid.
lexicon_add :: proc(lex: ^Lexicon, word: string, phones: []u8) -> bool {
	context.allocator = lex.allocator
	if len(phones) == 0 {
		return false
	}
	key := strings.to_lower(word, context.temp_allocator)
	defer delete(key, context.temp_allocator)
	if key in lex.entries {
		return false
	}
	owned := strings.clone(key)
	append(&lex.words, owned)
	lex.entries[owned] = Lexicon_Entry{first = i32(len(lex.prons)), count = 1}
	append(&lex.prons, Pron_Span{offset = i32(len(lex.phones)), length = i32(len(phones))})
	append(&lex.phones, ..phones)
	return true
}

lexicon_destroy :: proc(lex: ^Lexicon) {
	context.allocator = lex.allocator
	for w in lex.words {
		delete(w)
	}
	delete(lex.words)
	delete(lex.entries)
	delete(lex.prons)
	delete(lex.phones)
	lex^ = {}
}

// The first (most common) pronunciation of a word, as ARPAbet ids that
// belong to the lexicon; false if the word is not in it. The lookup is
// case-insensitive.
lexicon_lookup :: proc(lex: ^Lexicon, word: string) -> (pron: []u8, ok: bool) {
	e, found := lexicon_entry(lex, word)
	if !found {
		return nil, false
	}
	return lexicon_pron(lex, int(e.first)), true
}

// The entry of a word (its range of pronunciations), case-insensitive.
lexicon_entry :: proc(lex: ^Lexicon, word: string) -> (e: Lexicon_Entry, ok: bool) {
	key := strings.to_lower(word, context.temp_allocator)
	defer delete(key, context.temp_allocator)
	return lex.entries[key]
}

// Pronunciation number i (0 ..< len(lex.prons)) as ARPAbet ids.
lexicon_pron :: proc(lex: ^Lexicon, i: int) -> []u8 {
	s := lex.prons[i]
	return lex.phones[s.offset:s.offset + s.length]
}

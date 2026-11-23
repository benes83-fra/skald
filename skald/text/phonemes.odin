/*
English text front end: text normalisation, the phoneme set, the CMU
Pronouncing Dictionary, a trained grapheme-to-phoneme (G2P) model for words
the dictionary lacks, and the pipeline from text to the symbol ids the
acoustic model reads.
*/
package text

// The 39 ARPAbet phonemes of CMUdict. Vowels carry a stress digit
// (0 none, 1 primary, 2 secondary), which gives the 69 symbols of
// ARPABET_SYMBOLS.
ARPABET_VOWELS :: [15]string{"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}
ARPABET_CONSONANTS :: [24]string{"B", "CH", "D", "DH", "F", "G", "HH", "JH", "K", "L", "M", "N", "NG", "P", "R", "S", "SH", "T", "TH", "V", "W", "Y", "Z", "ZH"}

ARPABET_COUNT :: 69

// The 69 stressed ARPAbet symbols in a fixed order: each vowel with stress
// 0, 1, 2, then the consonants. A phoneme's index in this table is its
// ARPAbet id (0 ..< 69).
ARPABET_SYMBOLS := [ARPABET_COUNT]string {
	"AA0", "AA1", "AA2", "AE0", "AE1", "AE2", "AH0", "AH1", "AH2", "AO0", "AO1", "AO2",
	"AW0", "AW1", "AW2", "AY0", "AY1", "AY2", "EH0", "EH1", "EH2", "ER0", "ER1", "ER2",
	"EY0", "EY1", "EY2", "IH0", "IH1", "IH2", "IY0", "IY1", "IY2", "OW0", "OW1", "OW2",
	"OY0", "OY1", "OY2", "UH0", "UH1", "UH2", "UW0", "UW1", "UW2", "B", "CH", "D",
	"DH", "F", "G", "HH", "JH", "K", "L", "M", "N", "NG", "P", "R",
	"S", "SH", "T", "TH", "V", "W", "Y", "Z", "ZH",
}

// The ARPAbet id of a symbol such as "AH0" or "K"; false if unknown.
arpabet_id :: proc(symbol: string) -> (id: int, ok: bool) {
	for s, i in ARPABET_SYMBOLS {
		if s == symbol {
			return i, true
		}
	}
	return -1, false
}

// True for vowels (the symbols with a stress digit).
arpabet_is_vowel :: proc(id: int) -> bool {
	return id >= 0 && id < 45
}

// The phoneme without its stress digit, as an index into the 39 base
// phonemes (vowels 0 ..< 15 in ARPABET_VOWELS order, consonants 15 ..< 39).
arpabet_base :: proc(id: int) -> int {
	return id < 45 ? id / 3 : 15 + (id - 45)
}

// The symbols the acoustic model reads: padding, a word boundary,
// punctuation (which shapes pauses and intonation) and the 69 phonemes.
//
//     0       padding
//     1       word boundary
//     2 ..< 8 punctuation  ,  .  ?  !  ;  :   ("-" and ":" pause like ",")
//     8 ..    ARPAbet phonemes, SYMBOL_PHONEME_BASE + arpabet id
SYMBOL_PAD :: 0
SYMBOL_WORD_BOUNDARY :: 1
SYMBOL_PUNCTUATION :: [6]u8{',', '.', '?', '!', ';', ':'}
SYMBOL_PHONEME_BASE :: 8
SYMBOL_COUNT :: SYMBOL_PHONEME_BASE + ARPABET_COUNT

// The symbol id of a punctuation mark; false if it has none.
punctuation_symbol :: proc(c: u8) -> (id: int, ok: bool) {
	for p, i in SYMBOL_PUNCTUATION {
		if p == c {
			return 2 + i, true
		}
	}
	return -1, false
}

// A readable name for a symbol id: "_" padding, " " word boundary, the
// punctuation mark, or the ARPAbet symbol.
symbol_name :: proc(id: int) -> string {
	switch {
	case id == SYMBOL_PAD:
		return "_"
	case id == SYMBOL_WORD_BOUNDARY:
		return " "
	case id >= 2 && id < SYMBOL_PHONEME_BASE:
		PUNCT_NAMES :: [6]string{",", ".", "?", "!", ";", ":"}
		names := PUNCT_NAMES
		return names[id - 2]
	case id >= SYMBOL_PHONEME_BASE && id < SYMBOL_COUNT:
		return ARPABET_SYMBOLS[id - SYMBOL_PHONEME_BASE]
	}
	return "?"
}

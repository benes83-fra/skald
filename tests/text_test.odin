package main

import text "../skald/text"
import "core:fmt"

// The normaliser's behaviour, case by case: input and expected output.
NORMALIZE_CASES := [?][2]string {
	// plain text, case, punctuation
	{"Hello, world!", "hello , world !"},
	{"  Several   spaces\tand\nlines ", "several spaces and lines"},
	{"Is it? Yes; it is: really.", "is it ? yes ; it is : really ."},
	{"Wait?!", "wait ?"},
	{"(quoted) \"words\" [here]", "quoted words here"},
	{"It’s “fine” — really…", "it's fine , really ."},
	{"don't can't o'clock", "don't can't o'clock"},
	{"the dogs' bones", "the dogs bones"},
	{"well-known state-of-the-art", "well known state of the art"},
	// cardinals
	{"0", "zero"},
	{"7", "seven"},
	{"13", "thirteen"},
	{"42", "forty two"},
	{"100", "one hundred"},
	{"101", "one hundred one"},
	{"999", "nine hundred ninety nine"},
	{"1,000", "one thousand"},
	{"12,345", "twelve thousand three hundred forty five"},
	{"1,000,000", "one million"},
	{"3,000,000,005", "three billion five"},
	{"10000", "ten thousand"},
	{"-5", "minus five"},
	{"3.14", "three point one four"},
	{"0.5", "zero point five"},
	{".5", "zero point five"},
	{"10-20", "ten to twenty"},
	{"2 million people", "two million people"},
	// years and decades
	{"In 1984 and 1905.", "in nineteen eighty four and nineteen oh five ."},
	{"1900 2000 2005 2010 2021 1100", "nineteen hundred two thousand two thousand five twenty ten twenty twenty one eleven hundred"},
	{"the 1990s and 80s", "the nineteen nineties and eighties"},
	{"3000", "three thousand"},
	// ordinals
	{"1st 2nd 3rd 4th", "first second third fourth"},
	{"11th 12th 13th 21st 22nd 23rd", "eleventh twelfth thirteenth twenty first twenty second twenty third"},
	{"100th 101st 1000th", "one hundredth one hundred first one thousandth"},
	{"40th 90th", "fortieth ninetieth"},
	// dates and times
	{"March 3rd, 2021", "march third , twenty twenty one"},
	{"3/14/2021", "march fourteenth twenty twenty one"},
	{"12/25/99", "december twenty fifth nineteen ninety nine"},
	{"1/2", "january second"},
	{"3:30", "three thirty"},
	{"10:05 pm", "ten oh five p m"},
	{"7:00", "seven o'clock"},
	{"7:00am", "seven a m"},
	{"9:15 a.m.", "nine fifteen a m"},
	{"Leave at 9 a.m. tomorrow.", "leave at nine a m tomorrow ."},
	{"It ends at 5 p.m.", "it ends at five p m"},
	{"No way. No. 7 won.", "no way . number seven won ."},
	// currency and percent
	{"$5", "five dollars"},
	{"$1", "one dollar"},
	{"$5.50", "five dollars fifty cents"},
	{"$0.99", "ninety nine cents"},
	{"$1.01", "one dollar one cent"},
	{"$1,000", "one thousand dollars"},
	{"$2.5 million", "two point five million dollars"},
	{"€20", "twenty euros"},
	{"£3.50", "three pounds fifty pence"},
	{"50%", "fifty percent"},
	{"3.5%", "three point five percent"},
	// units
	{"5 km", "five kilometers"},
	{"1 kg", "one kilogram"},
	{"10kg", "ten kilograms"},
	{"60 mph", "sixty miles per hour"},
	// abbreviations and symbols
	{"Dr. Smith met Mr. and Mrs. Jones.", "doctor smith met mister and missus jones ."},
	{"St. Louis vs. Boston", "saint louis versus boston"},
	{"apples, pears, etc.", "apples , pears , et cetera"},
	{"e.g. this", "for example this"},
	{"the U.S. and the U.K.", "the u s and the u k"},
	{"Tom & Jerry", "tom and jerry"},
	{"No. 5", "number five"},
	{"#1", "number one"},
	{"2 + 2 = 4", "two plus two equals four"},
	{"MP3 player", "mp three player"},
	{"NASA", "nasa"},
}

// The normaliser turns every case of NORMALIZE_CASES into its expected text.
normalize_test :: proc() {
	fmt.println("normalize_test: text normalisation, table of", len(NORMALIZE_CASES), "cases")
	passed := 0
	for c in NORMALIZE_CASES {
		got := text.normalize(c[0])
		defer delete(got)
		ok := got == c[1]
		check(ok, "normalize(%q) = %q, expected %q", c[0], got, c[1])
		if ok {
			passed += 1
		}
	}
	fmt.printfln("    %d/%d cases as expected", passed, len(NORMALIZE_CASES))
}

// The phoneme table: 69 symbols, ids round-trip, vowels carry stress, and
// the dictionary parser handles alternatives, comments, case and errors.
phoneme_lexicon_test :: proc() {
	fmt.println("phoneme_lexicon_test: ARPAbet table and dictionary parsing")
	all_ok := true
	for s, i in text.ARPABET_SYMBOLS {
		id, ok := text.arpabet_id(s)
		vowel := len(s) == 3 && s[2] >= '0' && s[2] <= '2'
		if !ok || id != i || text.arpabet_is_vowel(i) != vowel {
			all_ok = false
		}
	}
	check(all_ok, "ARPAbet ids do not round-trip")
	_, unknown := text.arpabet_id("XX1")
	check(!unknown, "unknown symbol accepted")
	check(text.arpabet_base(0) == 0 && text.arpabet_base(2) == 0 && text.arpabet_base(44) == 14 && text.arpabet_base(45) == 15 && text.arpabet_base(68) == 38, "base phoneme mapping")
	check(text.symbol_name(text.SYMBOL_PHONEME_BASE) == "AA0" && text.symbol_name(text.SYMBOL_WORD_BOUNDARY) == " " && text.symbol_name(3) == ".", "symbol names")

	SAMPLE :: `tomato T AH0 M EY1 T OW2
# a comment line
read R IY1 D
tomato(2) T AH0 M AA1 T OW2  # british
Read(2) R EH1 D
`
	lex, ok := text.parse_cmudict(SAMPLE)
	defer text.lexicon_destroy(&lex)
	check(ok && len(lex.words) == 2 && len(lex.prons) == 4, "parse: ok %v, %d words, %d pronunciations", ok, len(lex.words), len(lex.prons))
	e, found := text.lexicon_entry(&lex, "TOMATO")
	check(found && e.count == 2, "tomato has %d pronunciations", e.count)
	if found {
		alt := text.lexicon_pron(&lex, int(e.first) + 1)
		aa1, _ := text.arpabet_id("AA1")
		check(len(alt) == 6 && int(alt[3]) == aa1, "tomato(2) parsed wrongly: %v", alt)
	}
	read, rfound := text.lexicon_lookup(&lex, "read")
	iy1, _ := text.arpabet_id("IY1")
	check(rfound && len(read) == 3 && int(read[1]) == iy1, "read: %v", read)
	bad, bad_ok := text.parse_cmudict("word W ER1 D QQ\n")
	check(!bad_ok, "a line with an unknown phoneme should fail")
	text.lexicon_destroy(&bad)
	fmt.println("    69 ARPAbet symbols round-trip; dictionary parsing handles alternatives, comments, case and bad lines")
}


// The front end turns text into symbols: lexicon words, word boundaries,
// punctuation; a word outside the lexicon without a G2P model fails.
frontend_test :: proc() {
	fmt.println("frontend_test: text to symbols with a small lexicon")
	DICT :: "hello HH AH0 L OW1\nworld W ER1 L D\ntwo T UW1\ndollars D AA1 L ER0 Z\n"
	lex, ok := text.parse_cmudict(DICT)
	defer text.lexicon_destroy(&lex)
	fe := text.Frontend{lexicon = &lex}
	r, rok := text.text_to_symbols(fe, "Hello, world! $2.")
	defer text.front_result_destroy(&r)
	s := text.symbols_to_string(r.symbols)
	defer delete(s)
	check(ok && rok && s == "HH AH0 L OW1 , W ER1 L D ! T UW1 | D AA1 L ER0 Z .", "symbols: %q", s)
	_, unknown_ok := text.text_to_symbols(fe, "hello stranger")
	check(!unknown_ok, "a word outside the lexicon without G2P should fail")
	fmt.printfln("    %q -> %s", "Hello, world! $2.", s)
}

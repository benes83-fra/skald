package main

import data "../skald/data"
import text "../skald/text"
import "core:fmt"

// The real CMUdict (cmusphinx/cmudict, see README, Data): every line parses,
// known words have their dictionary pronunciations, the G2P split has the
// planned proportions, and a sentence of dictionary words converts fully.
cmudict_test :: proc() {
	fmt.println("cmudict_test: the CMU Pronouncing Dictionary and the front end on it")
	path, found := data.cmudict_path(context.temp_allocator)
	if !found {
		check(false, "cmudict.dict not found under the data root (see README, Data)")
		return
	}
	lex, ok := text.load_cmudict(path)
	defer text.lexicon_destroy(&lex)
	check(ok && len(lex.words) > 120000 && len(lex.prons) > 130000, "load: ok %v, %d words, %d pronunciations", ok, len(lex.words), len(lex.prons))
	if !ok {
		return
	}
	expect := [?][2]string{{"hello", "HH AH0 L OW1"}, {"voice", "V OY1 S"}, {"cloning", "K L OW1 N IH0 NG"}, {"don't", "D OW1 N T"}}
	for e in expect {
		p, pf := text.lexicon_lookup(&lex, e[0])
		syms := make([]int, len(p), context.temp_allocator)
		for v, i in p {
			syms[i] = text.SYMBOL_PHONEME_BASE + int(v)
		}
		got := text.symbols_to_string(syms, context.temp_allocator)
		check(pf && got == e[1], "%s: %q, expected %q", e[0], got, e[1])
	}
	counts: [text.G2P_Split]int
	for w in lex.words {
		counts[text.g2p_split_of(w)] += 1
	}
	n := f64(len(lex.words))
	test_share, dev_share := f64(counts[.Test]) / n, f64(counts[.Dev]) / n
	check(abs(test_share - 0.05) < 0.003 && abs(dev_share - 0.02) < 0.002, "split shares: test %.4f, dev %.4f", test_share, dev_share)

	fe := text.Frontend{lexicon = &lex}
	r, rok := text.text_to_symbols(fe, "Dr. Smith paid $5.50 on March 3rd, 2021.")
	defer text.front_result_destroy(&r)
	check(rok, "the sentence has a word outside the dictionary")
	s := text.symbols_to_string(r.symbols, context.temp_allocator)
	fmt.printfln("    %d words, %d pronunciations; split train/dev/test %d/%d/%d words", len(lex.words), len(lex.prons), counts[.Train], counts[.Dev], counts[.Test])
	fmt.printfln("    %q -> %s", r.text, s)
}

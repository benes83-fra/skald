package main

import t "../wotan/wotan/tensor"
import acoustic "../skald/acoustic"
import infer "../skald/infer"
import text "../skald/text"
import vocoder "../skald/vocoder"
import "common"
import "core:fmt"
import "core:os"
import "core:path/filepath"
import "core:strings"

TINY_INFO := []infer.Info_Field{{"name", "tiny"}, {"licence", "one"}, {"licence", "two"}, {"precision", "ignored"}}

read_bytes :: proc(path: string) -> []u8 {
	b, err := os.read_entire_file(path, context.temp_allocator)
	return err == nil ? b : nil
}

// Bundles of a tiny voice: saving a loaded bundle gives the same bytes (f32
// and f64, with a section of a later version kept); an f64 bundle holds the
// model files' weights exactly, an f32 bundle each rounded to f32; the
// description and speaker embedding survive.
bundle_round_trip_test :: proc() {
	fmt.println("bundle_round_trip_test: voice bundles save and load bit-exactly")
	tmp, terr := os.make_directory_temp("", "skald_bundle_test_*", context.allocator)
	if terr != nil {
		check(false, "cannot create a temporary folder")
		return
	}
	defer {
		os.remove_all(tmp)
		delete(tmp)
	}
	files, fok := common.tiny_voice_files(tmp)
	check(fok, "cannot write the tiny model files")
	if !fok {return}
	ref_m, _, _ := acoustic.acoustic_load(files.acoustic)
	defer acoustic.acoustic_model_free(&ref_m)
	ref_g, _, _ := vocoder.generator_load(files.vocoder)
	defer vocoder.generator_free(&ref_g)
	ref_p, _, _ := text.g2p_load(files.g2p)
	defer text.g2p_model_free(&ref_p)
	ref := [3][]^t.Tensor {
		acoustic.acoustic_parameters(&ref_m, context.temp_allocator)[:],
		vocoder.generator_parameters(&ref_g, context.temp_allocator)[:],
		text.g2p_parameters(&ref_p, context.temp_allocator)[:],
	}

	for precision in infer.Precision {
		name := infer.PRECISION_NAMES[precision]
		parts := infer.Voice_Parts{files.acoustic, files.vocoder, files.g2p, files.lexicon, common.TINY_SPEAKER, TINY_INFO, precision}
		v, err := infer.voice_assemble(parts)
		check(err == .None, "%s: voice_assemble: %v", name, err)
		if err != .None {continue}
		append(&v.extra, infer.Section{strings.clone("consent"), transmute([]u8)strings.clone("later version\x00\x01")})
		a := filepath.join({tmp, fmt.tprintf("a_%s.skald", name)}, context.temp_allocator) or_else ""
		b := filepath.join({tmp, fmt.tprintf("b_%s.skald", name)}, context.temp_allocator) or_else ""
		check(infer.voice_save(&v, a) == .None, "%s: cannot save", name)
		infer.voice_free(&v)

		w, lerr := infer.voice_load(a)
		check(lerr == .None, "%s: voice_load: %v", name, lerr)
		if lerr != .None {continue}
		check(infer.voice_save(&w, b) == .None, "%s: cannot save the loaded voice", name)
		ba, bb := read_bytes(a), read_bytes(b)
		check(ba != nil && string(ba) == string(bb), "%s: saving the loaded bundle changed its bytes (%d and %d bytes)", name, len(ba), len(bb))

		// weights: exact (f64) or rounded to f32
		got := [3][]^t.Tensor {
			acoustic.acoustic_parameters(&w.acoustic, context.temp_allocator)[:],
			vocoder.generator_parameters(&w.vocoder, context.temp_allocator)[:],
			text.g2p_parameters(&w.g2p, context.temp_allocator)[:],
		}
		bad, rounded := 0, 0
		for ps, k in got {
			for p, i in ps {
				for x, j in p.data.data {
					r := ref[k][i].data.data[j]
					want := precision == .F64 ? r : f64(f32(r))
					if x != want {bad += 1}
					if x != r {rounded += 1}
				}
			}
		}
		check(bad == 0, "%s: %d weights differ from the model files", name, bad)
		check(precision == .F64 || rounded > 0, "f32: no weight was rounded (the bundle holds f64 values?)")
		check(w.precision == precision && w.acoustic_step == 7 && w.vocoder_step == 11 && w.g2p_step == 13, "%s: precision %v, steps %d %d %d", name, w.precision, w.acoustic_step, w.vocoder_step, w.g2p_step)
		same_spk := len(w.speaker) == len(common.TINY_SPEAKER)
		if same_spk {for x, i in w.speaker {same_spk &&= x == common.TINY_SPEAKER[i]}}
		check(same_spk, "%s: the speaker embedding changed: %v", name, w.speaker)
		licences := 0
		for f in w.info {if f.key == "licence" {licences += 1}}
		check(infer.voice_info(&w, "name") == "tiny" && licences == 2 && infer.voice_info(&w, "precision") == name && infer.voice_info(&w, "skald") != "", "%s: description %v", name, w.info[:])
		check(len(w.extra) == 1 && w.extra[0].name == "consent" && string(w.extra[0].payload) == "later version\x00\x01", "%s: the section of a later version was not kept", name)
		check(w.lexicon_text == common.INFER_DICT, "%s: the dictionary changed", name)
		pron, pok := text.lexicon_lookup(&w.lexicon, "world")
		check(pok && len(pron) == 4, "%s: the loaded dictionary does not know \"world\"", name)

		s, serr := infer.bundle_summary(a)
		check(serr == .None && s.bytes == len(ba) && len(s.sections) == 7, "%s: bundle_summary: %v, %d bytes, %d sections", name, serr, s.bytes, len(s.sections))
		fmt.printfln("    %s: %d bytes, saved again identical, weights %s", name, len(ba), precision == .F64 ? "equal to the model files" : "the model files' rounded to f32")
		infer.voice_free(&w)
	}
}

// Damaged, foreign and inconsistent bundles are refused with the reason.
bundle_errors_test :: proc() {
	fmt.println("bundle_errors_test: damaged or inconsistent bundles are refused")
	tmp, terr := os.make_directory_temp("", "skald_bundle_test_*", context.allocator)
	if terr != nil {
		check(false, "cannot create a temporary folder")
		return
	}
	defer {
		os.remove_all(tmp)
		delete(tmp)
	}
	files, fok := common.tiny_voice_files(tmp)
	check(fok, "cannot write the tiny model files")
	if !fok {return}
	good := filepath.join({tmp, "good.skald"}, context.temp_allocator) or_else ""
	parts := infer.Voice_Parts{files.acoustic, files.vocoder, files.g2p, files.lexicon, common.TINY_SPEAKER, TINY_INFO, .F32}
	v, err := infer.voice_assemble(parts)
	check(err == .None && infer.voice_save(&v, good) == .None, "cannot make the bundle: %v", err)
	infer.voice_free(&v)
	bytes := read_bytes(good)
	if bytes == nil {return}

	expect :: proc(tmp, name: string, b: []u8, want: infer.Bundle_Error) {
		path := filepath.join({tmp, name}, context.temp_allocator) or_else ""
		_ = os.write_entire_file(path, b)
		w, err := infer.voice_load(path)
		if err == .None {infer.voice_free(&w)}
		_, serr := infer.bundle_summary(path)
		check(err == want && serr == want, "%s: voice_load %v, bundle_summary %v, expected %v", name, err, serr, want)
	}
	mutate :: proc(b: []u8, at: int) -> []u8 {
		c := make([]u8, len(b), context.temp_allocator)
		copy(c, b)
		c[at] ~= 0x10
		return c
	}
	expect(tmp, "flipped_weight.skald", mutate(bytes, len(bytes) / 2), .Checksum)
	expect(tmp, "flipped_checksum.skald", mutate(bytes, len(bytes) - 1), .Checksum)
	expect(tmp, "truncated.skald", bytes[:len(bytes) - 100], .Checksum)
	expect(tmp, "tiny.skald", bytes[:20], .Malformed)
	expect(tmp, "magic.skald", mutate(bytes, 0), .Not_A_Bundle)
	newer := mutate(bytes, len(infer.BUNDLE_MAGIC))
	newer[len(infer.BUNDLE_MAGIC)] = 2
	expect(tmp, "newer.skald", newer, .Version)
	_, missing := infer.voice_load(filepath.join({tmp, "missing.skald"}, context.temp_allocator) or_else "")
	check(missing == .Read, "a missing file: %v", missing)

	// a multi-speaker model without a voice needs the speaker embedding, of its length
	no_spk := parts
	no_spk.speaker = nil
	_, e1 := infer.voice_assemble(no_spk)
	check(e1 == .Speaker, "no speaker embedding for a zero-shot voice: %v", e1)
	short := parts
	short.speaker = common.TINY_SPEAKER[:2]
	_, e2 := infer.voice_assemble(short)
	check(e2 == .Speaker, "a speaker embedding of the wrong length: %v", e2)
	// an adapted model needs none
	adir := filepath.join({tmp, "adapted"}, context.temp_allocator) or_else ""
	os.make_directory(adir)
	afiles, _ := common.tiny_voice_files(adir, adapted = true)
	adapted := infer.Voice_Parts{afiles.acoustic, afiles.vocoder, afiles.g2p, afiles.lexicon, nil, nil, .F64}
	av, e3 := infer.voice_assemble(adapted)
	check(e3 == .None, "an adapted voice without a speaker embedding: %v", e3)
	if e3 == .None {infer.voice_free(&av)}
	// the vocoder must take the acoustic model's mel bands
	cfg := common.VOCODER_TINY
	cfg.n_mels += 1
	g := vocoder.generator_new(cfg)
	other := filepath.join({tmp, "other_vocoder.bin"}, context.temp_allocator) or_else ""
	vocoder.generator_save(&g, other)
	vocoder.generator_free(&g)
	mism := parts
	mism.vocoder_path = other
	_, e4 := infer.voice_assemble(mism)
	check(e4 == .Mismatch, "a vocoder of other mel bands: %v", e4)
	bad_lex := parts
	bad_lex.lexicon_path = files.g2p
	_, e5 := infer.voice_assemble(bad_lex)
	check(e5 == .Lexicon, "a dictionary that is not CMUdict text: %v", e5)
	no_model := parts
	no_model.acoustic_path = files.vocoder
	_, e6 := infer.voice_assemble(no_model)
	check(e6 == .Acoustic, "a vocoder given as the acoustic model: %v", e6)
	fmt.println("    flipped bytes, truncation, foreign and newer files, missing or wrong speaker embeddings and mismatched models are refused")
}

// The sentence split of long texts.
sentence_spans_test :: proc() {
	fmt.println("sentence_spans_test: text is spoken sentence by sentence")
	dot, _ := text.punctuation_symbol('.')
	q, _ := text.punctuation_symbol('?')
	comma, _ := text.punctuation_symbol(',')
	B :: text.SYMBOL_WORD_BOUNDARY
	P :: 20 // a phoneme
	Want :: struct {
		start, end: int,
		pause:      f64,
	}
	same :: proc(got: []infer.Sentence_Span, want: []Want) -> bool {
		if len(got) != len(want) {return false}
		for g, i in got {
			if g.start != want[i].start || g.end != want[i].end || g.pause != want[i].pause {return false}
		}
		return true
	}
	// two sentences, then a trailing part without a mark
	syms := []int{P, B, P, dot, P, P, q, P, B, P}
	got := infer.sentence_spans(syms, allocator = context.temp_allocator)
	check(same(got, {{0, 4, infer.SENTENCE_PAUSE_SECONDS}, {4, 7, infer.SENTENCE_PAUSE_SECONDS}, {7, 10, 0}}), "sentences: %v", got)
	// the last sentence has no pause after it
	got = infer.sentence_spans(syms[:7], allocator = context.temp_allocator)
	check(same(got, {{0, 4, infer.SENTENCE_PAUSE_SECONDS}, {4, 7, 0}}), "final pause: %v", got)
	// too long: split after the comma, then at a word boundary (dropped), then cut
	long := []int{P, P, comma, P, P, P, B, P, P, P, P, P, P, dot}
	got = infer.sentence_spans(long, max_symbols = 5, allocator = context.temp_allocator)
	check(same(got, {{0, 3, infer.PHRASE_PAUSE_SECONDS}, {3, 6, infer.PHRASE_PAUSE_SECONDS}, {7, 12, infer.PHRASE_PAUSE_SECONDS}, {12, 14, 0}}), "long sentence: %v", got)
	for sp in got {check(sp.end - sp.start <= 5 && sp.end > sp.start && long[sp.start] != B, "bad part %v", sp)}
	check(len(infer.sentence_spans(nil, allocator = context.temp_allocator)) == 0, "no symbols should give no parts")
	fmt.println("    sentence marks, length limit (phrase mark, word boundary, cut) and pauses as specified")
}

// Speaking from a bundle equals the steps by hand: front end, acoustic model
// and vocoder per sentence, with the pauses between.
speak_test :: proc() {
	fmt.println("speak_test: a voice speaks a text sentence by sentence")
	tmp, terr := os.make_directory_temp("", "skald_bundle_test_*", context.allocator)
	if terr != nil {
		check(false, "cannot create a temporary folder")
		return
	}
	defer {
		os.remove_all(tmp)
		delete(tmp)
	}
	files, fok := common.tiny_voice_files(tmp)
	check(fok, "cannot write the tiny model files")
	if !fok {return}
	path := filepath.join({tmp, "v.skald"}, context.temp_allocator) or_else ""
	v, err := infer.voice_assemble({files.acoustic, files.vocoder, files.g2p, files.lexicon, common.TINY_SPEAKER, nil, .F64})
	check(err == .None && infer.voice_save(&v, path) == .None, "cannot make the bundle: %v", err)
	infer.voice_free(&v)
	w, lerr := infer.voice_load(path)
	check(lerr == .None, "voice_load: %v", lerr)
	if lerr != .None {return}
	defer infer.voice_free(&w)

	input := "Hello world. This is a test, again!"
	PACE :: 40 // the tiny model predicts short durations; slower gives frames to vocode
	s, ok := infer.speak(&w, input, PACE)
	check(ok, "speak failed")
	if !ok {return}
	defer infer.speech_destroy(&s)

	// by hand, from the model files
	lex, _ := text.parse_cmudict(common.INFER_DICT)
	defer text.lexicon_destroy(&lex)
	g2p, _, _ := text.g2p_load(files.g2p)
	defer text.g2p_model_free(&g2p)
	r, _ := text.text_to_symbols(text.Frontend{lexicon = &lex, g2p = &g2p}, input)
	defer text.front_result_destroy(&r)
	m, _, _ := acoustic.acoustic_load(files.acoustic)
	defer acoustic.acoustic_model_free(&m)
	g, _, _ := vocoder.generator_load(files.vocoder)
	defer vocoder.generator_free(&g)
	want := make([dynamic]f64, context.temp_allocator)
	spans := infer.sentence_spans(r.symbols, allocator = context.temp_allocator)
	voiced := 0
	for sp in spans {
		syn, _ := acoustic.synthesize(&m, r.symbols[sp.start:sp.end], PACE, common.TINY_SPEAKER)
		if syn.mel.frames < 2 {
			acoustic.synthesis_destroy(&syn)
			continue
		}
		voiced += 1
		y := vocoder.vocode(&g, syn.mel, allocator = context.temp_allocator)
		acoustic.synthesis_destroy(&syn)
		append(&want, ..y)
		for _ in 0 ..< int(sp.pause * 24000 + 0.5) {append(&want, 0)}
	}
	same := len(want) == len(s.samples)
	if same {for x, i in want {same &&= x == s.samples[i]}}
	check(same, "speak differs from the steps by hand (%d and %d samples)", len(s.samples), len(want))
	check(s.sentences == 2 && len(spans) == 2 && voiced == 2 && s.rate == 24000, "sentences %d (by hand %d, %d vocoded), rate %d", s.sentences, len(spans), voiced, s.rate)
	check(infer.speech_rtf(s) > 0, "no real-time factor")
	_, nothing := infer.speak(&w, "  ")
	check(!nothing, "empty text was spoken")
	fmt.printfln("    2 sentences, %d samples equal to the steps by hand, real-time factor %.3f", len(s.samples), infer.speech_rtf(s))
}

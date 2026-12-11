// Writes skald's fixed benchmark lists (benchmarks/*.tsv; format in
// skald/eval/benchmark.odin) from the prepared datasets under the data root:
//
// - ljspeech.tsv: the first 100 sentences (by id) of the acoustic model's
//   validation split of LJSpeech (acoustic.acoustic_split with the training
//   defaults), which training never saw; the enrolment is the first
//   training utterances (by id) up to 60 s of speech.
// - vctk.tsv: the 8 VCTK speakers of the adaptation benchmark (S10), their 20
//   held-out sentences each (acoustic.adapt_split with 20 test, 10 dev and
//   10 minutes, as tts-adapt); the enrolment is their adaptation
//   recordings up to 60 s, as tts-adapt-eval.
//
// The recordings are cut to the trimmed span the preparation found. The
// lists are kept in the repository; run this only to rebuild them:
//
//     odin run tools/make_benchmarks -- benchmarks
package main

import acoustic "../../skald/acoustic"
import data "../../skald/data"
import "core:fmt"
import "core:os"
import "core:path/filepath"
import "core:slice"
import "core:strings"

LJSPEECH_TEST :: 100
ENROL_SECONDS :: 60.0
VCTK_SPEAKERS := []string{"p225", "p234", "p266", "p294", "p226", "p237", "p345", "p251"}

row :: proc(b: ^strings.Builder, role, prefix: string, u: data.Utterance) {
	audio, _ := strings.replace_all(u.audio, "\\", "/", context.temp_allocator)
	fmt.sbprintf(b, "%s\t%s\t%s\t%s/%s\t%d\t%d\t%s\n", role, u.speaker, u.id, prefix, audio, u.trim_start, u.trim_end, u.text)
}

// Utterances from `idx` (in order) until they hold ENROL_SECONDS of audio.
enrol_rows :: proc(b: ^strings.Builder, ds: ^data.Dataset, idx: []int, prefix: string) -> f64 {
	seconds := 0.0
	for i in idx {
		if seconds >= ENROL_SECONDS {break}
		u := ds.utterances[i]
		row(b, "enrol", prefix, u)
		seconds += f64(u.trim_end - u.trim_start) / 24000
	}
	return seconds
}

by_id :: proc(ds: ^data.Dataset, idx: []int) {
	context.user_ptr = ds
	slice.sort_by(idx, proc(a, b: int) -> bool {
		ds := (^data.Dataset)(context.user_ptr)
		return ds.utterances[a].id < ds.utterances[b].id
	})
}

open :: proc(name: string) -> (ds: data.Dataset, ok: bool) {
	dir, found := data.prepared_dir(name, context.temp_allocator)
	if !found {
		fmt.eprintfln("make_benchmarks: no prepared dataset %s (skald prepare %s)", dir, name)
		return {}, false
	}
	ds, ok = data.dataset_open(dir)
	if !ok {fmt.eprintfln("make_benchmarks: cannot open %s", dir)}
	return
}

HEADER :: "role\tspeaker\tid\taudio\tstart\tend\ttext\n"

ljspeech :: proc(out: string) -> bool {
	ds := open("ljspeech") or_return
	defer data.dataset_close(&ds)
	tr, va := acoustic.acoustic_split(&ds, acoustic.ACOUSTIC_TRAIN_DEFAULT, context.temp_allocator)
	by_id(&ds, tr[:])
	by_id(&ds, va[:])
	b := strings.builder_make(context.temp_allocator)
	fmt.sbprintf(&b, "# skald benchmark: LJSpeech 1.1, %d sentences of the acoustic model's validation split (2 %% by id hash),\n", LJSPEECH_TEST)
	fmt.sbprintf(&b, "# enrolment: the first training utterances up to %.0f s. Made by tools/make_benchmarks.\n", ENROL_SECONDS)
	strings.write_string(&b, HEADER)
	secs := enrol_rows(&b, &ds, tr[:], "LJSpeech-1.1")
	n := min(LJSPEECH_TEST, len(va))
	for i in va[:n] {row(&b, "test", "LJSpeech-1.1", ds.utterances[i])}
	path, _ := filepath.join({out, "ljspeech.tsv"}, context.temp_allocator)
	if os.write_entire_file(path, b.buf[:]) != nil {return false}
	fmt.printfln("%s: %d test sentences, %.1f s of enrolment", path, n, secs)
	return true
}

vctk :: proc(out: string) -> bool {
	ds := open("vctk") or_return
	defer data.dataset_close(&ds)
	b := strings.builder_make(context.temp_allocator)
	fmt.sbprintf(&b, "# skald benchmark: VCTK 0.92 (mic1), the 8 speakers of the adaptation benchmark, 20 held-out sentences each\n")
	fmt.sbprintf(&b, "# (the split of skald tts-adapt); enrolment: each speaker's adaptation recordings up to %.0f s. Made by tools/make_benchmarks.\n", ENROL_SECONDS)
	strings.write_string(&b, HEADER)
	for s in VCTK_SPEAKERS {
		tr, _, test, ok := acoustic.adapt_split(&ds, s, 20, 10, 10, context.temp_allocator)
		if !ok {
			fmt.eprintfln("make_benchmarks: VCTK speaker %s has too few utterances", s)
			return false
		}
		secs := enrol_rows(&b, &ds, tr, "VCTK-Corpus-0.92")
		for i in test {row(&b, "test", "VCTK-Corpus-0.92", ds.utterances[i])}
		fmt.printfln("vctk %s: %d test sentences, %.1f s of enrolment", s, len(test), secs)
	}
	path, _ := filepath.join({out, "vctk.tsv"}, context.temp_allocator)
	if os.write_entire_file(path, b.buf[:]) != nil {return false}
	fmt.printfln("%s written", path)
	return true
}

main :: proc() {
	if len(os.args) != 2 {
		fmt.eprintln("usage: make_benchmarks OUT_DIR")
		os.exit(2)
	}
	out := os.args[1]
	if !os.is_dir(out) && os.make_directory_all(out) != nil {
		fmt.eprintfln("make_benchmarks: cannot create %s", out)
		os.exit(1)
	}
	if !ljspeech(out) || !vctk(out) {os.exit(1)}
}

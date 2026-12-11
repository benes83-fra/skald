package eval

import data "../data"
import "base:runtime"
import "core:os"
import "core:path/filepath"
import "core:strconv"
import "core:strings"

// A benchmark list: a tab-separated text file naming recordings under the
// data root. Lines starting with # are comments; the first other line is
// the header
//
//     role	speaker	id	audio	start	end	text
//
// role is `test` (a sentence to synthesise and score against its
// recording) or `enrol` (a recording of the speaker that is not scored but
// forms the speaker's enrolment for the similarity scores); audio is the
// recording's path relative to the data root (forward slashes); start and
// end are sample positions at 24 kHz (BENCHMARK_RATE) after resampling, the
// part of the recording that is used (end 0: to the end); text is the
// sentence as read. The lists in benchmarks/ are made by
// tools/make_benchmarks.
BENCHMARK_RATE :: 24000

Benchmark_Role :: enum {
	Test,
	Enrol,
}

Benchmark_Row :: struct {
	role:                    Benchmark_Role,
	speaker, id, audio, text: string,
	start, end:              int,
}

Benchmark :: struct {
	rows:      []Benchmark_Row,
	speakers:  []string, // in order of first appearance
	allocator: runtime.Allocator,
}

benchmark_destroy :: proc(b: ^Benchmark) {
	context.allocator = b.allocator
	for r in b.rows {
		delete(r.speaker)
		delete(r.id)
		delete(r.audio)
		delete(r.text)
	}
	delete(b.rows)
	delete(b.speakers)
	b^ = {}
}

BENCHMARK_HEADER :: "role\tspeaker\tid\taudio\tstart\tend\ttext"

// Parses a benchmark list. Fails (with the 1-based line number) on a missing
// or different header, a row without seven fields, an unknown role, bad
// sample positions or a repeated test id.
benchmark_parse :: proc(src: string, allocator := context.allocator) -> (b: Benchmark, bad_line: int, ok: bool) {
	b.allocator = allocator
	rows := make([dynamic]Benchmark_Row, allocator)
	speakers := make([dynamic]string, allocator)
	ids := make(map[string]bool, context.temp_allocator)
	header := false
	rest := src
	line_no := 0
	for line_raw in strings.split_lines_iterator(&rest) {
		line_no += 1
		line := strings.trim_right(line_raw, "\r")
		if len(strings.trim_space(line)) == 0 || strings.has_prefix(line, "#") {continue}
		if !header {
			if line != BENCHMARK_HEADER {
				b.rows, b.speakers = rows[:], speakers[:]
				benchmark_destroy(&b)
				return {}, line_no, false
			}
			header = true
			continue
		}
		f := strings.split(line, "\t", context.temp_allocator)
		r: Benchmark_Row
		good := len(f) == 7
		if good {
			switch f[0] {
			case "test":
				r.role = .Test
			case "enrol":
				r.role = .Enrol
			case:
				good = false
			}
			s, sok := strconv.parse_int(f[4], 10)
			e, eok := strconv.parse_int(f[5], 10)
			good = good && sok && eok && s >= 0 && (e == 0 || e > s) && len(f[1]) > 0 && len(f[2]) > 0 && len(f[3]) > 0
			r.start, r.end = s, e
			if good && r.role == .Test {
				good = !ids[f[2]] && len(strings.trim_space(f[6])) > 0
				ids[f[2]] = true
			}
		}
		if !good {
			b.rows, b.speakers = rows[:], speakers[:]
			benchmark_destroy(&b)
			return {}, line_no, false
		}
		r.speaker = strings.clone(f[1], allocator)
		r.id = strings.clone(f[2], allocator)
		r.audio = strings.clone(f[3], allocator)
		r.text = strings.clone(f[6], allocator)
		known := false
		for s in speakers {if s == r.speaker {known = true}}
		if !known {append(&speakers, r.speaker)}
		append(&rows, r)
	}
	b.rows, b.speakers = rows[:], speakers[:]
	if !header {
		benchmark_destroy(&b)
		return {}, line_no, false
	}
	return b, 0, true
}

// Reads a benchmark list file (see benchmark_parse).
benchmark_load :: proc(path: string, allocator := context.allocator) -> (b: Benchmark, bad_line: int, ok: bool) {
	src, err := os.read_entire_file(path, context.temp_allocator)
	if err != nil {return {}, 0, false}
	return benchmark_parse(string(src), allocator)
}

// The rows of `speaker` with `role`, in list order (indices into b.rows).
benchmark_rows :: proc(b: Benchmark, speaker: string, role: Benchmark_Role, allocator := context.allocator) -> []int {
	out := make([dynamic]int, allocator)
	for r, i in b.rows {
		if r.speaker == speaker && r.role == role {append(&out, i)}
	}
	return out[:]
}

// The recording of a row: the file under `root`, mono at BENCHMARK_RATE,
// cut to [start, end). False if the file cannot be read or is shorter than
// the row says.
benchmark_recording :: proc(r: Benchmark_Row, root: string, allocator := context.allocator) -> (x: []f64, ok: bool) {
	path, _ := filepath.join({root, r.audio}, context.temp_allocator)
	full := data.load_mono(path, BENCHMARK_RATE, context.temp_allocator) or_return
	end := r.end == 0 ? len(full) : r.end
	if end > len(full) || r.start >= end {return nil, false}
	x = make([]f64, end - r.start, allocator)
	copy(x, full[r.start:end])
	return x, true
}

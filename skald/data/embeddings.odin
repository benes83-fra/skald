package data

import train "../train"
import "base:runtime"
import "core:os"
import "core:slice"
import "core:strings"

/*
Speaker embeddings of a prepared dataset's utterances, for multi-speaker
training: the file speaker_embeddings.bin in the dataset folder (written by
`skald spk-embed`):

    "SKALDEM1"            8 bytes
    header length         u32, little-endian
    header                text: a description line (format, length of the
                          embeddings, the encoder they came from), then one
                          utterance id per line, each line ending in '\n'
    values                f32 [utterances, dim], little-endian, in the order
                          of the ids
*/

EMBEDDINGS_MAGIC :: "SKALDEM1"
EMBEDDINGS_FILE :: "speaker_embeddings.bin"

Embeddings :: struct {
	dim:       int,
	note:      string, // the description line
	ids:       [dynamic]string, // point into `text`
	values:    []f32, // [len(ids), dim]
	index:     map[string]int, // id -> row
	text:      []u8,
	allocator: runtime.Allocator,
}

embeddings_destroy :: proc(e: ^Embeddings) {
	context.allocator = e.allocator
	delete(e.ids)
	delete(e.values)
	delete(e.index)
	delete(e.text)
	e^ = {}
}

// The embedding of row `r`.
embedding_row :: proc(e: ^Embeddings, r: int) -> []f32 {
	return e.values[r * e.dim:][:e.dim]
}

// Writes embeddings: `values` holds len(ids) rows of `dim` values. `note`
// (one line, no newline) describes them. Through a temporary file and a rename.
embeddings_write :: proc(path, note: string, dim: int, ids: []string, values: []f32) -> bool {
	if dim <= 0 || len(values) != len(ids) * dim || strings.contains_any(note, "\r\n") {
		return false
	}
	header := strings.builder_make(context.temp_allocator)
	defer strings.builder_destroy(&header)
	strings.write_string(&header, note)
	strings.write_byte(&header, '\n')
	for id in ids {
		if len(id) == 0 || strings.contains_any(id, "\r\n") {
			return false
		}
		strings.write_string(&header, id)
		strings.write_byte(&header, '\n')
	}
	hlen := strings.builder_len(header)
	buf := make([]u8, 12 + hlen + 4 * len(values), context.temp_allocator)
	defer delete(buf, context.temp_allocator)
	copy(buf, EMBEDDINGS_MAGIC)
	h := u32(hlen)
	copy(buf[8:], ([^]u8)(&h)[:4])
	copy(buf[12:], header.buf[:])
	copy(buf[12 + hlen:], slice.to_bytes(values))
	tmp := strings.concatenate({path, ".tmp"}, context.temp_allocator)
	defer delete(tmp, context.temp_allocator)
	if os.write_entire_file(tmp, buf) != nil {
		return false
	}
	return train.replace_file(tmp, path)
}

// Reads an embeddings file. The length of the embeddings is the `dim=` field
// of the description line.
embeddings_read :: proc(path: string, allocator := context.allocator) -> (e: Embeddings, ok: bool) {
	bytes, err := os.read_entire_file(path, context.temp_allocator)
	if err != nil {
		return {}, false
	}
	defer delete(bytes, context.temp_allocator)
	if len(bytes) < 12 || string(bytes[:8]) != EMBEDDINGS_MAGIC {
		return {}, false
	}
	hlen := int((^u32)(&bytes[8])^)
	if 12 + hlen > len(bytes) {
		return {}, false
	}
	context.allocator = allocator
	e.allocator = allocator
	e.text = slice.clone(bytes[12:][:hlen])
	e.ids = make([dynamic]string)
	e.index = make(map[string]int)
	rest := string(e.text)
	first := true
	for line in strings.split_lines_iterator(&rest) {
		if first {
			e.note, first = line, false
			continue
		}
		e.index[line] = len(e.ids)
		append(&e.ids, line)
	}
	e.dim = settings_int(e.note, "dim")
	n := len(e.ids)
	if first || e.dim <= 0 || len(e.index) != n || len(bytes) - 12 - hlen != 4 * n * e.dim {
		embeddings_destroy(&e)
		return {}, false
	}
	e.values = make([]f32, n * e.dim)
	copy(slice.to_bytes(e.values), bytes[12 + hlen:])
	return e, true
}

// The embeddings file of a prepared dataset folder.
embeddings_path :: proc(dataset_dir: string, allocator := context.allocator) -> string {
	return train.run_file(dataset_dir, EMBEDDINGS_FILE, allocator)
}

// For each utterance of `ds`, its row in `e`, or -1 if `e` lacks it.
embedding_rows :: proc(e: ^Embeddings, ds: ^Dataset, allocator := context.allocator) -> []int {
	rows := make([]int, len(ds.utterances), allocator)
	for u, i in ds.utterances {
		rows[i] = e.index[u.id] or_else -1
	}
	return rows
}

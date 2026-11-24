package data

import train "../train"
import "base:runtime"
import "core:fmt"
import "core:os"
import "core:slice"
import "core:strconv"
import "core:strings"

/*
The feature store of a prepared dataset is a folder:

    manifest.tsv          the prepared utterances, one per line (written last)
    shard_00000.bin ...   the features, a fixed number of utterances per shard

A shard file is

    "SKALDSH1"            8 bytes
    header length         u32, little-endian
    header                text: the feature settings line, then one row per
                          utterance (the columns of MANIFEST_COLUMNS after
                          `shard`), each line ending in '\n'
    records               per prepared utterance, at its `offset` from the
                          end of the header: mel f32[frames * n_mels], f0
                          f32[frames], energy f32[frames], symbols
                          u8[n_symbols], little-endian

Rows of utterances that could not be prepared have a status other than
`ok` and no record. manifest.tsv starts with "# " and the settings line, then
a line of column names, then the rows of all shards with the shard number in
front. Both files are written to a temporary name and renamed, so a shard
or manifest that exists is complete.
*/

#assert(ODIN_ENDIAN == .Little)

SHARD_MAGIC :: "SKALDSH1"

MANIFEST_COLUMNS :: [?]string {
	"shard",
	"id",
	"speaker",
	"status",
	"frames",
	"n_symbols",
	"offset",
	"trim_start",
	"trim_end",
	"samples",
	"voiced",
	"f0_sum",
	"f0_sq",
	"energy_sum",
	"energy_sq",
	"audio",
	"text",
}

// Why an utterance was left out.
Utterance_Status :: enum u8 {
	Ok,
	Audio, // unreadable audio, or less than one FFT window after trimming
	Text, // a word with no pronunciation (no G2P model)
}

status_name :: proc(s: Utterance_Status) -> string {
	switch s {
	case .Ok:
		return "ok"
	case .Audio:
		return "audio"
	case .Text:
		return "text"
	}
	return "?"
}

// One prepared utterance (a manifest row). The strings point into the
// dataset's manifest text.
Utterance :: struct {
	id, speaker, audio, text:             string,
	speaker_index:                        int, // into Dataset.speakers
	status:                               Utterance_Status,
	frames, n_symbols:                    int,
	shard:                                int,
	offset:                               i64, // of the record, from the end of the shard header
	trim_start, trim_end, samples:        int, // see Feature_Span
	voiced:                               int, // frames with F0
	f0_sum, f0_sq, energy_sum, energy_sq: f64, // over voiced frames (F0) and all frames (energy)
}

// A prepared dataset, opened for reading. Reading features is safe from
// several threads at once.
Dataset :: struct {
	dir:        string,
	settings:   string, // the feature settings line
	n_mels:     int,
	utterances: [dynamic]Utterance, // the prepared ones (status ok), in manifest order
	skipped:    [Utterance_Status]int, // rows per status other than ok
	speakers:   [dynamic]string, // sorted
	shards:     [dynamic]Shard_Reader,
	manifest:   []u8, // the manifest text the strings point into
	allocator:  runtime.Allocator,
}

Shard_Reader :: struct {
	file:        ^os.File,
	data_offset: i64, // where the records start
}

shard_name :: proc(i: int, allocator := context.allocator) -> string {
	return fmt.aprintf("shard_%05d.bin", i, allocator = allocator)
}

// A manifest row without the shard column, as stored in shard headers.
// Strings are written as they are (no tabs or newlines in ids or texts).
format_row :: proc(b: ^strings.Builder, u: Utterance) {
	fmt.sbprintf(
		b,
		"%s\t%s\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%v\t%v\t%v\t%v\t%s\t%s\n",
		u.id,
		u.speaker,
		status_name(u.status),
		u.frames,
		u.n_symbols,
		u.offset,
		u.trim_start,
		u.trim_end,
		u.samples,
		u.voiced,
		u.f0_sum,
		u.f0_sq,
		u.energy_sum,
		u.energy_sq,
		u.audio,
		u.text,
	)
}

// Parses a row without the shard column; strings point into `line`.
parse_row :: proc(line: string) -> (u: Utterance, ok: bool) {
	cols: [16]string
	rest := line
	for i in 0 ..< 16 {
		if i == 15 {
			cols[i] = rest
			break
		}
		tab := strings.index_byte(rest, '\t')
		if tab < 0 {
			return {}, false
		}
		cols[i], rest = rest[:tab], rest[tab + 1:]
	}
	u.id, u.speaker = cols[0], cols[1]
	found := false
	for s in Utterance_Status {
		if cols[2] == status_name(s) {
			u.status, found = s, true
		}
	}
	ints := [?]^int{&u.frames, &u.n_symbols, nil, &u.trim_start, &u.trim_end, &u.samples, &u.voiced}
	for p, i in ints {
		v, vok := strconv.parse_i64(cols[3 + i])
		if !vok {
			return {}, false
		}
		if p == nil {
			u.offset = v
		} else {
			p^ = int(v)
		}
	}
	floats := [?]^f64{&u.f0_sum, &u.f0_sq, &u.energy_sum, &u.energy_sq}
	for p, i in floats {
		v, vok := strconv.parse_f64(cols[10 + i])
		if !vok {
			return {}, false
		}
		p^ = v
	}
	u.audio, u.text = cols[14], cols[15]
	return u, found
}

// Bytes of an utterance's record.
record_size :: proc(frames, n_mels, n_symbols: int) -> int {
	return 4 * frames * (n_mels + 2) + n_symbols
}

// Writes a shard: `rows` (offsets and sizes filled in by the caller) and the
// records of the prepared ones in `feats` (same order; ignored for other
// statuses). Through a temporary file and a rename.
write_shard :: proc(path, settings: string, rows: []Utterance, feats: []Features) -> bool {
	header := strings.builder_make(context.temp_allocator)
	defer strings.builder_destroy(&header)
	strings.write_string(&header, settings)
	strings.write_byte(&header, '\n')
	for r in rows {
		format_row(&header, r)
	}
	size := 8 + 4 + strings.builder_len(header)
	for r, i in rows {
		if r.status == .Ok {
			size += record_size(r.frames, feats[i].n_mels, r.n_symbols)
		}
	}
	buf := make([]u8, size, context.temp_allocator)
	defer delete(buf, context.temp_allocator)
	copy(buf, SHARD_MAGIC)
	hlen := u32(strings.builder_len(header))
	copy(buf[8:], ([^]u8)(&hlen)[:4])
	copy(buf[12:], header.buf[:])
	data := buf[12 + int(hlen):]
	for r, i in rows {
		if r.status != .Ok {
			continue
		}
		f := feats[i]
		at := int(r.offset)
		at += copy(data[at:], slice.to_bytes(f.mel))
		at += copy(data[at:], slice.to_bytes(f.f0))
		at += copy(data[at:], slice.to_bytes(f.energy))
		copy(data[at:], f.symbols)
	}
	tmp := strings.concatenate({path, ".tmp"}, context.temp_allocator)
	defer delete(tmp, context.temp_allocator)
	if os.write_entire_file(tmp, buf) != nil {
		return false
	}
	return train.replace_file(tmp, path)
}

// The header of a shard file: its settings line and rows (strings point into
// `text`, which the caller frees), and where its records start.
read_shard_header :: proc(path: string, allocator := context.allocator) -> (settings: string, rows: [dynamic]Utterance, text: []u8, data_offset: i64, ok: bool) {
	f, err := os.open(path)
	if err != nil {
		return
	}
	defer os.close(f)
	head: [12]u8
	if n, rerr := os.read_full(f, head[:]); rerr != nil || n != 12 || string(head[:8]) != SHARD_MAGIC {
		return
	}
	hlen := int((^u32)(&head[8])^)
	text = make([]u8, hlen, allocator)
	if n, rerr := os.read_full(f, text); rerr != nil || n != hlen {
		delete(text, allocator)
		return "", nil, nil, 0, false
	}
	rows = make([dynamic]Utterance, allocator)
	rest := string(text)
	first := true
	for line in strings.split_lines_iterator(&rest) {
		if first {
			settings, first = line, false
			continue
		}
		u, rok := parse_row(line)
		if !rok {
			delete(rows)
			delete(text, allocator)
			return "", nil, nil, 0, false
		}
		append(&rows, u)
	}
	if first {
		delete(rows)
		delete(text, allocator)
		return "", nil, nil, 0, false
	}
	return settings, rows, text, i64(12 + hlen), true
}

// Writes manifest.tsv from the shard headers 0 ..< n_shards.
write_manifest :: proc(dir, settings: string, n_shards: int) -> bool {
	b := strings.builder_make(context.temp_allocator)
	defer strings.builder_destroy(&b)
	fmt.sbprintf(&b, "# %s\n", settings)
	cols := MANIFEST_COLUMNS
	strings.write_string(&b, strings.join(cols[:], "\t", context.temp_allocator))
	strings.write_byte(&b, '\n')
	row := strings.builder_make(context.temp_allocator)
	defer strings.builder_destroy(&row)
	for i in 0 ..< n_shards {
		path := train.run_file(dir, shard_name(i, context.temp_allocator), context.temp_allocator)
		_, rows, text, _, ok := read_shard_header(path, context.temp_allocator)
		if !ok {
			return false
		}
		for r in rows {
			strings.builder_reset(&row)
			format_row(&row, r)
			fmt.sbprintf(&b, "%d\t%s", i, strings.to_string(row))
		}
		delete(rows)
		delete(text, context.temp_allocator)
	}
	path := train.run_file(dir, "manifest.tsv", context.temp_allocator)
	tmp := strings.concatenate({path, ".tmp"}, context.temp_allocator)
	if os.write_entire_file(tmp, b.buf[:]) != nil {
		return false
	}
	return train.replace_file(tmp, path)
}

// Opens a prepared dataset: reads manifest.tsv and opens every shard. False
// if the folder holds no complete preparation.
dataset_open :: proc(dir: string, allocator := context.allocator) -> (ds: Dataset, ok: bool) {
	context.allocator = allocator
	path := train.run_file(dir, "manifest.tsv", context.temp_allocator)
	text, err := os.read_entire_file(path, allocator)
	if err != nil {
		return {}, false
	}
	ds.manifest = text
	ds.allocator = allocator
	ds.dir = strings.clone(dir)
	ds.utterances = make([dynamic]Utterance)
	ds.speakers = make([dynamic]string)
	ds.shards = make([dynamic]Shard_Reader)
	rest := string(text)
	line_no := 0
	n_shards := 0
	for line in strings.split_lines_iterator(&rest) {
		line_no += 1
		switch line_no {
		case 1:
			if !strings.has_prefix(line, "# ") {
				dataset_close(&ds)
				return {}, false
			}
			ds.settings = line[2:]
			continue
		case 2:
			continue // column names
		}
		tab := strings.index_byte(line, '\t')
		shard, sok := strconv.parse_int(line[:max(tab, 0)])
		u, rok := parse_row(line[tab + 1:])
		if tab < 0 || !sok || !rok || shard < 0 {
			dataset_close(&ds)
			return {}, false
		}
		u.shard = shard
		n_shards = max(n_shards, shard + 1)
		if u.status != .Ok {
			ds.skipped[u.status] += 1
			continue
		}
		append(&ds.utterances, u)
	}
	ds.n_mels = settings_int(ds.settings, "n_mels")
	if line_no < 2 || ds.n_mels <= 0 {
		dataset_close(&ds)
		return {}, false
	}

	// speakers, sorted, and each utterance's index
	names := make(map[string]int, allocator = context.temp_allocator)
	defer delete(names)
	for u in ds.utterances {
		if u.speaker not_in names {
			names[u.speaker] = 0
			append(&ds.speakers, u.speaker)
		}
	}
	slice.sort(ds.speakers[:])
	for s, i in ds.speakers {
		names[s] = i
	}
	for &u in ds.utterances {
		u.speaker_index = names[u.speaker]
	}

	for i in 0 ..< n_shards {
		spath := train.run_file(dir, shard_name(i, context.temp_allocator), context.temp_allocator)
		f, ferr := os.open(spath)
		if ferr != nil {
			dataset_close(&ds)
			return {}, false
		}
		head: [12]u8
		n, rerr := os.read_full(f, head[:])
		append(&ds.shards, Shard_Reader{file = f, data_offset = i64(12) + i64((^u32)(&head[8])^)})
		if rerr != nil || n != 12 || string(head[:8]) != SHARD_MAGIC {
			dataset_close(&ds)
			return {}, false
		}
	}
	return ds, true
}

dataset_close :: proc(ds: ^Dataset) {
	context.allocator = ds.allocator
	for s in ds.shards {
		os.close(s.file)
	}
	delete(ds.shards)
	delete(ds.speakers)
	delete(ds.utterances)
	delete(ds.manifest)
	delete(ds.dir)
	ds^ = {}
}

// Reads the features of utterance i (an index into ds.utterances).
read_features :: proc(ds: ^Dataset, i: int, allocator := context.allocator) -> (f: Features, ok: bool) {
	u := ds.utterances[i]
	sh := ds.shards[u.shard]
	size := record_size(u.frames, ds.n_mels, u.n_symbols)
	buf := make([]u8, size, context.temp_allocator)
	defer delete(buf, context.temp_allocator)
	n, err := os.read_at(sh.file, buf, sh.data_offset + u.offset)
	if err != nil || n != size {
		return {}, false
	}
	context.allocator = allocator
	f = Features {
		frames    = u.frames,
		n_mels    = ds.n_mels,
		mel       = make([]f32, u.frames * ds.n_mels),
		f0        = make([]f32, u.frames),
		energy    = make([]f32, u.frames),
		symbols   = make([]u8, u.n_symbols),
		allocator = allocator,
	}
	at := 0
	at += copy(slice.to_bytes(f.mel), buf[at:])
	at += copy(slice.to_bytes(f.f0), buf[at:])
	at += copy(slice.to_bytes(f.energy), buf[at:])
	copy(f.symbols, buf[at:])
	return f, true
}

// The integer value of `key=` in a settings line; 0 if absent.
settings_int :: proc(settings, key: string) -> int {
	rest := settings
	for field in strings.fields_iterator(&rest) {
		eq := strings.index_byte(field, '=')
		if eq > 0 && field[:eq] == key {
			v, _ := strconv.parse_int(field[eq + 1:])
			return v
		}
	}
	return 0
}

// Hours of prepared (trimmed) audio, at the given sample rate.
dataset_hours :: proc(ds: ^Dataset) -> f64 {
	rate := settings_int(ds.settings, "sample_rate")
	total := 0
	for u in ds.utterances {
		total += u.trim_end - u.trim_start
	}
	return rate > 0 ? f64(total) / f64(rate) / 3600 : 0
}

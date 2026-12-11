package infer

import t "../../wotan/wotan/tensor"
import skald ".."
import acoustic "../acoustic"
import text "../text"
import train "../train"
import vocoder "../vocoder"
import "core:crypto/sha2"
import "core:encoding/endian"
import "core:os"
import "core:strings"

// A voice bundle (`.skald`) is one file holding everything `skald say` needs
// to speak in a voice: the acoustic model, the vocoder, the G2P model, the
// pronunciation dictionary, the speaker's embedding and a description.
//
//     "skald-voice\n"                  magic, 12 bytes
//     u32 version                      BUNDLE_VERSION
//     u32 section count
//     per section:
//         u32 name length, name        "info", "acoustic", ...
//         u64 length, payload
//     32 bytes                         SHA-256 of everything before it
//
// All integers are little-endian. The sections, in the order they are
// written:
//
//     info      text, one `key=value` per line (name, speaker, created,
//               skald version, precision, licence lines, ...); keys may repeat
//     acoustic  a model: u32 metadata length, the model file's metadata line
//               (acoustic_metadata), u32 bytes per value (4: f32, 8: f64),
//               u32 tensor count, per tensor u32 rows, u32 cols and the
//               values, in acoustic_parameters order
//     vocoder   a model as above (generator_metadata, generator_parameters)
//     g2p       a model as above (g2p_metadata, g2p_parameters)
//     lexicon   the pronunciation dictionary as CMUdict text
//     speaker   u32 dimension and the speaker embedding of the voice's
//               recordings (f64); needed by a multi-speaker model without a
//               voice of its own, optional otherwise
//
// Sections with other names (a later version's, such as a consent record)
// are kept as they are when a bundle is loaded and saved again. Every model
// in a bundle has the same precision. An f32 bundle holds the weights
// rounded to f32 (half the size); they are used as f64 after loading, so
// saving a loaded bundle again gives the same bytes.

BUNDLE_MAGIC :: "skald-voice\n"
BUNDLE_VERSION :: 1
BUNDLE_EXTENSION :: ".skald"

Precision :: enum {
	F32,
	F64,
}

PRECISION_NAMES := [Precision]string {
	.F32 = "f32",
	.F64 = "f64",
}

Info_Field :: struct {
	key, value: string,
}

Section :: struct {
	name:    string,
	payload: []u8,
}

// A loaded voice: models ready for synthesis (on the host; voice_to_device
// moves them to the GPU).
Voice :: struct {
	info:          [dynamic]Info_Field, // strings owned
	precision:     Precision,
	acoustic:      acoustic.Acoustic_Model,
	acoustic_step: int,
	vocoder:       vocoder.Generator,
	vocoder_step:  int,
	g2p:           text.G2P_Model,
	g2p_step:      int,
	lexicon_text:  string, // owned; the lexicon is parsed from it
	lexicon:       text.Lexicon,
	speaker:       []f64, // nil if the bundle has none
	extra:         [dynamic]Section, // sections of a later version (owned)
}

Bundle_Error :: enum {
	None,
	Read, // the file can't be read
	Write, // the file can't be written
	Not_A_Bundle, // wrong magic
	Version, // a newer format version
	Checksum, // the content doesn't match its SHA-256
	Malformed, // a section is missing, truncated or inconsistent
	Acoustic, // the acoustic model file can't be loaded
	Vocoder, // the vocoder file can't be loaded
	G2P, // the G2P model file can't be loaded
	Lexicon, // the dictionary can't be read or parsed
	Speaker, // the speaker embedding is missing or has the wrong length
	Mismatch, // the acoustic model and the vocoder don't fit together
}

BUNDLE_ERROR_TEXT := [Bundle_Error]string {
	.None         = "no error",
	.Read         = "cannot read the file",
	.Write        = "cannot write the file",
	.Not_A_Bundle = "not a skald voice bundle",
	.Version      = "made by a newer skald (unknown bundle version)",
	.Checksum     = "the checksum does not match: the file is damaged or was changed",
	.Malformed    = "the bundle is incomplete or damaged",
	.Acoustic     = "cannot load the acoustic model",
	.Vocoder      = "cannot load the vocoder",
	.G2P          = "cannot load the G2P model",
	.Lexicon      = "cannot read the pronunciation dictionary",
	.Speaker      = "the speaker embedding is missing or does not fit the acoustic model",
	.Mismatch     = "the acoustic model and the vocoder use different mel features",
}

voice_free :: proc(v: ^Voice) {
	for f in v.info {
		delete(f.key)
		delete(f.value)
	}
	delete(v.info)
	acoustic.acoustic_model_free(&v.acoustic)
	vocoder.generator_free(&v.vocoder)
	text.g2p_model_free(&v.g2p)
	text.lexicon_destroy(&v.lexicon)
	delete(v.lexicon_text)
	delete(v.speaker)
	for s in v.extra {
		delete(s.name)
		delete(s.payload)
	}
	delete(v.extra)
	v^ = {}
}

// The first value of `key` in the voice's description, or "".
voice_info :: proc(v: ^Voice, key: string) -> string {
	for f in v.info {
		if f.key == key {return f.value}
	}
	return ""
}

// What a new voice is made of: model files, the dictionary, the speaker
// embedding (nil for none) and the description (`info`; the skald version
// and the precision are added, replacing any given).
Voice_Parts :: struct {
	acoustic_path, vocoder_path, g2p_path, lexicon_path: string,
	speaker:                                             []f64,
	info:                                                []Info_Field,
	precision:                                           Precision,
}

// Builds a voice from model files. With f32 precision every weight is
// rounded to f32, so the voice speaks exactly as it will after saving and
// loading.
voice_assemble :: proc(parts: Voice_Parts) -> (v: Voice, err: Bundle_Error) {
	ok: bool
	v.precision = parts.precision
	v.acoustic, v.acoustic_step, ok = acoustic.acoustic_load(parts.acoustic_path)
	if !ok {return {}, .Acoustic}
	v.vocoder, v.vocoder_step, ok = vocoder.generator_load(parts.vocoder_path)
	if !ok {
		acoustic.acoustic_model_free(&v.acoustic)
		return {}, .Vocoder
	}
	v.g2p, v.g2p_step, ok = text.g2p_load(parts.g2p_path)
	if !ok {
		acoustic.acoustic_model_free(&v.acoustic)
		vocoder.generator_free(&v.vocoder)
		return {}, .G2P
	}
	lex_bytes, rerr := os.read_entire_file(parts.lexicon_path, context.allocator)
	if rerr != nil {
		voice_free(&v)
		return {}, .Lexicon
	}
	v.lexicon_text = string(lex_bytes)
	v.lexicon, ok = text.parse_cmudict(v.lexicon_text)
	if !ok {
		voice_free(&v)
		return {}, .Lexicon
	}
	if parts.speaker != nil {
		v.speaker = make([]f64, len(parts.speaker))
		copy(v.speaker, parts.speaker)
	}
	for f in parts.info {
		if f.key == "precision" || f.key == "skald" {continue}
		append(&v.info, Info_Field{strings.clone(f.key), strings.clone(f.value)})
	}
	append(&v.info, Info_Field{strings.clone("skald"), strings.clone(skald.VERSION)})
	append(&v.info, Info_Field{strings.clone("precision"), strings.clone(PRECISION_NAMES[v.precision])})
	if e := voice_check(&v); e != .None {
		voice_free(&v)
		return {}, e
	}
	if v.precision == .F32 {
		for ps in voice_models(&v) {
			for p in ps {
				for &x in t.tensor_values(p) {x = f64(f32(x))}
				t.tensor_mark_host_dirty(p)
			}
		}
	}
	return v, .None
}

// The parameter lists of the three models (temporary allocator).
@(private)
voice_models :: proc(v: ^Voice) -> [3][]^t.Tensor {
	a := acoustic.acoustic_parameters(&v.acoustic, context.temp_allocator)
	b := vocoder.generator_parameters(&v.vocoder, context.temp_allocator)
	c := text.g2p_parameters(&v.g2p, context.temp_allocator)
	return {a[:], b[:], c[:]}
}

// The checks a loaded voice must pass besides its format.
@(private)
voice_check :: proc(v: ^Voice) -> Bundle_Error {
	if v.acoustic.cfg.n_mels != v.vocoder.cfg.n_mels {return .Mismatch}
	D := v.acoustic.cfg.speaker_dim
	if v.speaker != nil && len(v.speaker) != D {return .Speaker}
	if D > 0 && v.acoustic.voice == nil && v.speaker == nil {return .Speaker}
	return .None
}

// Writes the voice as a bundle (through a temporary file and a rename).
voice_save :: proc(v: ^Voice, path: string) -> Bundle_Error {
	b := make([dynamic]u8, 0, 1 << 20)
	defer delete(b)
	append(&b, BUNDLE_MAGIC)
	put_u32(&b, BUNDLE_VERSION)
	count := 5 + (v.speaker != nil ? 1 : 0) + len(v.extra)
	put_u32(&b, count)

	info := strings.builder_make(context.temp_allocator)
	for f in v.info {
		strings.write_string(&info, f.key)
		strings.write_byte(&info, '=')
		strings.write_string(&info, f.value)
		strings.write_byte(&info, '\n')
	}
	put_section(&b, "info", transmute([]u8)strings.to_string(info))
	models := voice_models(v)
	metas := [3]string {
		acoustic.acoustic_metadata(&v.acoustic, v.acoustic_step),
		vocoder.generator_metadata(&v.vocoder, v.vocoder_step),
		text.g2p_metadata(&v.g2p, v.g2p_step),
	}
	names := [3]string{"acoustic", "vocoder", "g2p"}
	for ps, i in models {
		start := section_begin(&b, names[i])
		put_u32(&b, len(metas[i]))
		append(&b, metas[i])
		bytes := v.precision == .F32 ? 4 : 8
		put_u32(&b, bytes)
		put_u32(&b, len(ps))
		for p in ps {
			vals := t.tensor_values(p)
			put_u32(&b, p.data.rows)
			put_u32(&b, p.data.cols)
			at := len(b)
			resize(&b, at + bytes * len(vals))
			if bytes == 4 {
				for x, k in vals {endian.put_f32(b[at + 4 * k:], .Little, f32(x))}
			} else {
				for x, k in vals {endian.put_f64(b[at + 8 * k:], .Little, x)}
			}
		}
		section_end(&b, start)
	}
	put_section(&b, "lexicon", transmute([]u8)v.lexicon_text)
	if v.speaker != nil {
		start := section_begin(&b, "speaker")
		put_u32(&b, len(v.speaker))
		at := len(b)
		resize(&b, at + 8 * len(v.speaker))
		for x, k in v.speaker {endian.put_f64(b[at + 8 * k:], .Little, x)}
		section_end(&b, start)
	}
	for s in v.extra {put_section(&b, s.name, s.payload)}

	digest: [sha2.DIGEST_SIZE_256]u8
	ctx: sha2.Context_256
	sha2.init_256(&ctx)
	sha2.update(&ctx, b[:])
	sha2.final(&ctx, digest[:])
	append(&b, ..digest[:])

	tmp := strings.concatenate({path, ".tmp"}, context.temp_allocator)
	if os.write_entire_file(tmp, b[:]) != nil {
		return .Write
	}
	if !train.replace_file(tmp, path) {
		return .Write
	}
	return .None
}

// A bundle's sections after its magic, version and checksum were checked
// (slices of `data`).
@(private)
bundle_sections :: proc(data: []u8) -> (sections: [dynamic]Section, err: Bundle_Error) {
	if len(data) < len(BUNDLE_MAGIC) || string(data[:len(BUNDLE_MAGIC)]) != BUNDLE_MAGIC {
		return nil, .Not_A_Bundle
	}
	r := Reader{data, len(BUNDLE_MAGIC), true}
	version := get_u32(&r)
	if !r.ok {return nil, .Malformed}
	if version < 1 || version > BUNDLE_VERSION {return nil, .Version}
	if len(data) < r.pos + 4 + sha2.DIGEST_SIZE_256 {return nil, .Malformed}
	body := data[:len(data) - sha2.DIGEST_SIZE_256]
	digest: [sha2.DIGEST_SIZE_256]u8
	ctx: sha2.Context_256
	sha2.init_256(&ctx)
	sha2.update(&ctx, body)
	sha2.final(&ctx, digest[:])
	if string(digest[:]) != string(data[len(body):]) {return nil, .Checksum}
	r.data = body
	n := get_u32(&r)
	sections = make([dynamic]Section, context.temp_allocator)
	for _ in 0 ..< n {
		name := string(take(&r, get_u32(&r)))
		size := get_u64(&r)
		payload := take(&r, size)
		if !r.ok {return nil, .Malformed}
		append(&sections, Section{name, payload})
	}
	if !r.ok || r.pos != len(body) {return nil, .Malformed}
	return sections, .None
}

// A bundle's description without loading its models: the info fields
// (strings allocated with the temporary allocator) and the section sizes.
Bundle_Summary :: struct {
	info:     []Info_Field,
	sections: []Section, // payload slices are nil; len is in sizes
	sizes:    []int,
	bytes:    int,
}

// Reads and verifies a bundle (magic, version, checksum, sections).
bundle_summary :: proc(path: string) -> (s: Bundle_Summary, err: Bundle_Error) {
	data, rerr := os.read_entire_file(path, context.allocator)
	if rerr != nil {return {}, .Read}
	defer delete(data)
	sections := bundle_sections(data) or_return
	s.bytes = len(data)
	s.sections = make([]Section, len(sections), context.temp_allocator)
	s.sizes = make([]int, len(sections), context.temp_allocator)
	for sec, i in sections {
		s.sections[i].name = strings.clone(sec.name, context.temp_allocator)
		s.sizes[i] = len(sec.payload)
		if sec.name == "info" {
			s.info = parse_info(string(sec.payload), context.temp_allocator) or_return
		}
	}
	return s, .None
}

// Loads a bundle: checks it, builds the models and parses the dictionary.
// The models are on the host.
voice_load :: proc(path: string) -> (v: Voice, err: Bundle_Error) {
	data, rerr := os.read_entire_file(path, context.allocator)
	if rerr != nil {return {}, .Read}
	defer delete(data)
	sections := bundle_sections(data) or_return
	seen: [6]bool
	precision: [3]Precision // of the acoustic model, vocoder and G2P model
	// frees what was built so far (before the result is cleared)
	fail :: proc(v: ^Voice, e: Bundle_Error) -> Bundle_Error {
		voice_free(v)
		return e
	}
	for sec in sections {
		switch sec.name {
		case "info":
			if seen[0] {return {}, fail(&v, .Malformed)}
			seen[0] = true
			fields, iok := parse_info(string(sec.payload), context.allocator)
			if iok != .None {return {}, fail(&v, .Malformed)}
			for f in fields {append(&v.info, f)}
			delete(fields)
		case "acoustic":
			if seen[1] {return {}, fail(&v, .Malformed)}
			seen[1] = true
			meta, p, r, rok := model_header(sec.payload)
			info, iok := acoustic.acoustic_info_parse(meta)
			if !rok || !iok {return {}, fail(&v, .Malformed)}
			v.acoustic = acoustic.acoustic_model_from_info(info)
			v.acoustic_step = info.step
			ps := acoustic.acoustic_parameters(&v.acoustic, context.temp_allocator)
			if !read_tensors(&r, ps[:], p) {return {}, fail(&v, .Malformed)}
			precision[0] = p
		case "vocoder":
			if seen[2] {return {}, fail(&v, .Malformed)}
			seen[2] = true
			meta, p, r, rok := model_header(sec.payload)
			info, iok := vocoder.vocoder_info_parse(meta)
			if !rok || !iok {return {}, fail(&v, .Malformed)}
			v.vocoder = vocoder.generator_new(info.cfg)
			v.vocoder_step = info.step
			ps := vocoder.generator_parameters(&v.vocoder, context.temp_allocator)
			if !read_tensors(&r, ps[:], p) {return {}, fail(&v, .Malformed)}
			precision[1] = p
		case "g2p":
			if seen[3] {return {}, fail(&v, .Malformed)}
			seen[3] = true
			meta, p, r, rok := model_header(sec.payload)
			cfg, step, iok := text.g2p_info_parse(meta)
			if !rok || !iok {return {}, fail(&v, .Malformed)}
			v.g2p = text.g2p_model_new(cfg)
			v.g2p_step = step
			ps := text.g2p_parameters(&v.g2p, context.temp_allocator)
			if !read_tensors(&r, ps[:], p) {return {}, fail(&v, .Malformed)}
			precision[2] = p
		case "lexicon":
			if seen[4] {return {}, fail(&v, .Malformed)}
			seen[4] = true
			v.lexicon_text = strings.clone(string(sec.payload))
			lok: bool
			v.lexicon, lok = text.parse_cmudict(v.lexicon_text)
			if !lok {return {}, fail(&v, .Lexicon)}
		case "speaker":
			if seen[5] {return {}, fail(&v, .Malformed)}
			seen[5] = true
			r := Reader{sec.payload, 0, true}
			n := get_u32(&r)
			vals := take(&r, 8 * n)
			if !r.ok || r.pos != len(sec.payload) || n == 0 {return {}, fail(&v, .Malformed)}
			v.speaker = make([]f64, n)
			for &x, k in v.speaker {x, _ = endian.get_f64(vals[8 * k:], .Little)}
		case:
			append(&v.extra, Section{strings.clone(sec.name), clone_bytes(sec.payload)})
		}
	}
	for s in seen[:5] {
		if !s {return {}, fail(&v, .Malformed)}
	}
	if precision[1] != precision[0] || precision[2] != precision[0] {return {}, fail(&v, .Malformed)}
	v.precision = precision[0]
	if e := voice_check(&v); e != .None {return {}, fail(&v, e)}
	return v, .None
}

@(private)
clone_bytes :: proc(b: []u8) -> []u8 {
	c := make([]u8, len(b))
	copy(c, b)
	return c
}

// Parses the info text: `key=value` lines.
@(private)
parse_info :: proc(s: string, allocator := context.allocator) -> (fields: []Info_Field, err: Bundle_Error) {
	out := make([dynamic]Info_Field, allocator)
	rest := s
	for line in strings.split_lines_iterator(&rest) {
		if line == "" {continue}
		eq := strings.index_byte(line, '=')
		if eq <= 0 {
			for f in out {
				delete(f.key, allocator)
				delete(f.value, allocator)
			}
			delete(out)
			return nil, .Malformed
		}
		append(&out, Info_Field{strings.clone(line[:eq], allocator), strings.clone(line[eq + 1:], allocator)})
	}
	return out[:], .None
}

// The start of a model section: metadata, precision and a reader at the
// tensor count.
@(private)
model_header :: proc(payload: []u8) -> (meta: string, p: Precision, r: Reader, ok: bool) {
	r = Reader{payload, 0, true}
	meta = string(take(&r, get_u32(&r)))
	bytes := get_u32(&r)
	if !r.ok || (bytes != 4 && bytes != 8) {return "", {}, r, false}
	return meta, bytes == 4 ? .F32 : .F64, r, true
}

// Reads the tensors of a model section into `ps` (count and shapes must
// match) and checks that the section ends there.
@(private)
read_tensors :: proc(r: ^Reader, ps: []^t.Tensor, p: Precision) -> bool {
	bytes := p == .F32 ? 4 : 8
	if get_u32(r) != len(ps) || !r.ok {return false}
	for p in ps {
		rows, cols := get_u32(r), get_u32(r)
		if !r.ok || rows != p.data.rows || cols != p.data.cols {return false}
		vals := take(r, bytes * rows * cols)
		if !r.ok {return false}
		dst := t.tensor_values(p)
		if bytes == 4 {
			for &x, k in dst {
				f, _ := endian.get_f32(vals[4 * k:], .Little)
				x = f64(f)
			}
		} else {
			for &x, k in dst {x, _ = endian.get_f64(vals[8 * k:], .Little)}
		}
		t.tensor_mark_host_dirty(p)
	}
	return r.pos == len(r.data)
}

// ---- byte helpers ----

@(private)
Reader :: struct {
	data: []u8,
	pos:  int,
	ok:   bool,
}

@(private)
take :: proc(r: ^Reader, n: int) -> []u8 {
	if !r.ok || n < 0 || n > len(r.data) - r.pos {
		r.ok = false
		return nil
	}
	b := r.data[r.pos:r.pos + n]
	r.pos += n
	return b
}

@(private)
get_u32 :: proc(r: ^Reader) -> int {
	b := take(r, 4)
	if b == nil {return 0}
	v, _ := endian.get_u32(b, .Little)
	return int(v)
}

@(private)
get_u64 :: proc(r: ^Reader) -> int {
	b := take(r, 8)
	if b == nil {return 0}
	v, _ := endian.get_u64(b, .Little)
	if v > u64(max(int)) {
		r.ok = false
		return 0
	}
	return int(v)
}

@(private)
put_u32 :: proc(b: ^[dynamic]u8, v: int) {
	x: [4]u8
	endian.put_u32(x[:], .Little, u32(v))
	append(b, ..x[:])
}

@(private)
put_u64 :: proc(b: ^[dynamic]u8, v: int) {
	x: [8]u8
	endian.put_u64(x[:], .Little, u64(v))
	append(b, ..x[:])
}

// Writes a section's name and a length placeholder; returns where the
// payload starts.
@(private)
section_begin :: proc(b: ^[dynamic]u8, name: string) -> int {
	put_u32(b, len(name))
	append(b, name)
	put_u64(b, 0)
	return len(b)
}

@(private)
section_end :: proc(b: ^[dynamic]u8, start: int) {
	endian.put_u64(b[start - 8:start], .Little, u64(len(b) - start))
}

@(private)
put_section :: proc(b: ^[dynamic]u8, name: string, payload: []u8) {
	start := section_begin(b, name)
	append(b, ..payload)
	section_end(b, start)
}

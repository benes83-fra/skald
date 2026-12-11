package vocoder

import nn "../../wotan/wotan/nn"
import train "../train"
import "core:fmt"
import "core:strconv"
import "core:strings"

// Vocoder files are wotan parameter files (nn.save_parameters) whose metadata
// is one line of text:
//
//     skald-vocoder 1 sample_rate=24000 n_mels=100 ... step=120000
//
// `vocoder.bin` holds the generator; a training checkpoint is two files, the
// generator with its AdamW state and the discriminators with theirs
// (`skald-vocoder-disc 1 layout=... step=...`), and both must have the same
// step.

VOCODER_FILE_MAGIC :: "skald-vocoder"
DISC_FILE_MAGIC :: "skald-vocoder-disc"

// Saves the generator (with `opt` its AdamW state) and the step, through a
// temporary file and a rename.
generator_save :: proc(g: ^Generator, path: string, opt: ^nn.Adam = nil, step := 0) -> bool {
	meta := generator_metadata(g, step)
	ps := generator_parameters(g, context.temp_allocator)
	defer delete(ps)
	tmp := strings.concatenate({path, ".tmp"}, context.temp_allocator)
	if !nn.save_parameters(tmp, ps[:], opt, transmute([]u8)meta) {
		return false
	}
	return train.replace_file(tmp, path)
}

// The metadata line of a generator file, allocated with the temporary
// allocator.
generator_metadata :: proc(g: ^Generator, step: int) -> string {
	c := g.cfg
	return fmt.tprintf(
		"%s 1 sample_rate=%d n_mels=%d n_fft=%d hop=%d dim=%d intermediate=%d layers=%d layer_scale=%v mel_floor=%v step=%d",
		VOCODER_FILE_MAGIC,
		c.sample_rate,
		c.n_mels,
		c.n_fft,
		c.hop,
		c.dim,
		c.intermediate,
		c.layers,
		c.layer_scale,
		c.mel_floor,
		step,
	)
}

Vocoder_File_Info :: struct {
	cfg:  Vocoder_Config,
	step: int,
}

vocoder_file_info :: proc(path: string) -> (info: Vocoder_File_Info, ok: bool) {
	meta, mok := nn.read_parameters_metadata(path, context.temp_allocator)
	if !mok {
		return {}, false
	}
	return vocoder_info_parse(string(meta))
}

// Parses a metadata line of generator_metadata.
vocoder_info_parse :: proc(meta: string) -> (info: Vocoder_File_Info, ok: bool) {
	fields := strings.fields(meta, context.temp_allocator)
	if len(fields) < 2 || fields[0] != VOCODER_FILE_MAGIC || fields[1] != "1" {
		return {}, false
	}
	c := &info.cfg
	Key_Int :: struct {key: string, p: ^int}
	Key_F64 :: struct {key: string, p: ^f64}
	ints := [?]Key_Int {
		{"sample_rate", &c.sample_rate},
		{"n_mels", &c.n_mels},
		{"n_fft", &c.n_fft},
		{"hop", &c.hop},
		{"dim", &c.dim},
		{"intermediate", &c.intermediate},
		{"layers", &c.layers},
		{"step", &info.step},
	}
	floats := [?]Key_F64{{"layer_scale", &c.layer_scale}, {"mel_floor", &c.mel_floor}}
	seen := 0
	for f in fields[2:] {
		eq := strings.index_byte(f, '=')
		if eq < 0 {
			return {}, false
		}
		key, val := f[:eq], f[eq + 1:]
		for e in ints {
			if e.key == key {
				v, vok := strconv.parse_int(val)
				if !vok {return {}, false}
				e.p^ = v
				seen += 1
			}
		}
		for e in floats {
			if e.key == key {
				v, vok := strconv.parse_f64(val)
				if !vok {return {}, false}
				e.p^ = v
				seen += 1
			}
		}
	}
	ok = seen == len(ints) + len(floats) && c.n_mels > 0 && c.n_fft > 0 && c.hop > 0 && c.dim > 0 && c.layers > 0
	return info, ok
}

// Loads a generator file (and with `opt` its AdamW state; the parameters are
// registered with `opt` first, in generator_parameters order). Nothing stays
// allocated on failure.
generator_load :: proc(path: string, opt: ^nn.Adam = nil) -> (g: Generator, step: int, ok: bool) {
	info, iok := vocoder_file_info(path)
	if !iok {
		return {}, 0, false
	}
	g = generator_new(info.cfg)
	ps := generator_parameters(&g, context.temp_allocator)
	defer delete(ps)
	if opt != nil {
		for p in ps {nn.adam_add_param(opt, p)}
	}
	meta, load_ok := nn.load_parameters(path, ps[:], opt, context.temp_allocator)
	delete(meta, context.temp_allocator)
	if !load_ok {
		generator_free(&g)
		return {}, 0, false
	}
	return g, info.step, true
}

// The discriminators' layout as text, stored in their file and compared on
// loading.
disc_layout :: proc(cfg: Disc_Config) -> string {
	b := strings.builder_make(context.temp_allocator)
	list :: proc(b: ^strings.Builder, name: string, xs: []int) {
		strings.write_string(b, name)
		for x, i in xs {fmt.sbprintf(b, "%s%d", i == 0 ? "=" : ",", x)}
		strings.write_byte(b, ';')
	}
	list(&b, "periods", cfg.periods)
	list(&b, "mpd_channels", cfg.mpd_channels)
	list(&b, "resolutions", cfg.resolutions)
	strings.write_string(&b, "bands")
	for x, i in cfg.bands {fmt.sbprintf(&b, "%s%v:%v", i == 0 ? "=" : ",", x[0], x[1])}
	fmt.sbprintf(&b, ";mrd_channels=%d", cfg.mrd_channels)
	return strings.to_string(b)
}

discriminators_save :: proc(d: ^Discriminators, path: string, opt: ^nn.Adam, step: int) -> bool {
	meta := fmt.tprintf("%s 1 layout=%s step=%d", DISC_FILE_MAGIC, disc_layout(d.cfg), step)
	ps := discriminator_parameters(d, context.temp_allocator)
	defer delete(ps)
	tmp := strings.concatenate({path, ".tmp"}, context.temp_allocator)
	if !nn.save_parameters(tmp, ps[:], opt, transmute([]u8)meta) {
		return false
	}
	return train.replace_file(tmp, path)
}

// Loads discriminators of layout `cfg` and their AdamW state into `d` (new,
// with its parameters registered with `opt` here). False if the file's
// layout differs.
discriminators_load :: proc(path: string, cfg: Disc_Config, opt: ^nn.Adam) -> (d: Discriminators, step: int, ok: bool) {
	meta, mok := nn.read_parameters_metadata(path, context.temp_allocator)
	if !mok {
		return {}, 0, false
	}
	fields := strings.fields(string(meta), context.temp_allocator)
	if len(fields) != 4 || fields[0] != DISC_FILE_MAGIC || fields[1] != "1" || fields[2] != strings.concatenate({"layout=", disc_layout(cfg)}, context.temp_allocator) || !strings.has_prefix(fields[3], "step=") {
		return {}, 0, false
	}
	step, ok = strconv.parse_int(fields[3][len("step="):])
	if !ok {
		return {}, 0, false
	}
	d = discriminators_new(cfg)
	ps := discriminator_parameters(&d, context.temp_allocator)
	defer delete(ps)
	for p in ps {nn.adam_add_param(opt, p)}
	m, load_ok := nn.load_parameters(path, ps[:], opt, context.temp_allocator)
	delete(m, context.temp_allocator)
	if !load_ok {
		discriminators_free(&d)
		return {}, 0, false
	}
	return d, step, true
}

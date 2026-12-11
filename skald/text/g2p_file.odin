package text

import nn "../../wotan/wotan/nn"
import train "../train"
import "core:fmt"
import "core:strconv"
import "core:strings"

// G2P model files and training checkpoints are wotan parameter files
// (nn.save_parameters): the parameters in g2p_parameters order, the Adam
// state for checkpoints, and as metadata a line of text with the format
// name, the configuration and the training step:
//
//     skald-g2p 1 d_model=256 heads=4 d_ff=1024 enc_layers=3 dec_layers=3 dropout=0.1 step=30000

G2P_FILE_MAGIC :: "skald-g2p"
G2P_FILE_VERSION :: 1

// Saves the model (and with `opt` its Adam state, for resuming) with the
// training step reached. Writes `path` through a temporary file and a
// rename, so an interrupted save leaves the previous file intact.
g2p_save :: proc(m: ^G2P_Model, path: string, opt: ^nn.Adam = nil, step := 0) -> bool {
	meta := g2p_metadata(m, step)
	ps := g2p_parameters(m, context.temp_allocator)
	defer delete(ps)
	tmp := strings.concatenate({path, ".tmp"}, context.temp_allocator)
	defer delete(tmp, context.temp_allocator)
	if !nn.save_parameters(tmp, ps[:], opt, transmute([]u8)meta) {
		return false
	}
	return train.replace_file(tmp, path)
}

// The metadata line of a G2P file, allocated with the temporary allocator.
g2p_metadata :: proc(m: ^G2P_Model, step: int) -> string {
	return fmt.tprintf(
		"%s %d d_model=%d heads=%d d_ff=%d enc_layers=%d dec_layers=%d dropout=%v step=%d",
		G2P_FILE_MAGIC,
		G2P_FILE_VERSION,
		m.cfg.d_model,
		m.cfg.heads,
		m.cfg.d_ff,
		m.cfg.enc_layers,
		m.cfg.dec_layers,
		m.cfg.dropout,
		step,
	)
}

// The configuration and training step stored in a G2P file.
g2p_file_info :: proc(path: string) -> (cfg: G2P_Config, step: int, ok: bool) {
	meta, mok := nn.read_parameters_metadata(path, context.temp_allocator)
	if !mok {
		return {}, 0, false
	}
	defer delete(meta, context.temp_allocator)
	return g2p_info_parse(string(meta))
}

// Parses a metadata line of g2p_metadata.
g2p_info_parse :: proc(meta: string) -> (cfg: G2P_Config, step: int, ok: bool) {
	fields := strings.fields(meta, context.temp_allocator)
	defer delete(fields, context.temp_allocator)
	if len(fields) < 2 || fields[0] != G2P_FILE_MAGIC || fields[1] != "1" {
		return {}, 0, false
	}
	seen := 0
	for f in fields[2:] {
		eq := strings.index_byte(f, '=')
		if eq < 0 {
			return {}, 0, false
		}
		key, val := f[:eq], f[eq + 1:]
		iv, int_ok := strconv.parse_int(val)
		switch key {
		case "d_model":
			cfg.d_model = iv
		case "heads":
			cfg.heads = iv
		case "d_ff":
			cfg.d_ff = iv
		case "enc_layers":
			cfg.enc_layers = iv
		case "dec_layers":
			cfg.dec_layers = iv
		case "step":
			step = iv
		case "dropout":
			d, d_ok := strconv.parse_f64(val)
			if !d_ok {
				return {}, 0, false
			}
			cfg.dropout = d
			seen += 1
			continue
		case:
			continue // unknown keys from newer files are ignored
		}
		if !int_ok {
			return {}, 0, false
		}
		seen += 1
	}
	valid := seen >= 7 && cfg.d_model > 0 && cfg.heads > 0 && cfg.d_model % cfg.heads == 0 && cfg.d_ff > 0 && cfg.enc_layers > 0 && cfg.dec_layers > 0
	return cfg, step, valid
}

// Loads a G2P model file: builds the model from the stored configuration and
// loads its weights (and, when `opt` is given, the Adam state into `opt`,
// whose parameters the caller registers through `register`, called with the
// new model before loading). Returns the training step too. False for a
// missing or foreign file; nothing is left allocated then.
g2p_load :: proc(path: string, opt: ^nn.Adam = nil, register: proc(opt: ^nn.Adam, m: ^G2P_Model) = nil) -> (m: G2P_Model, step: int, ok: bool) {
	cfg, s, info_ok := g2p_file_info(path)
	if !info_ok {
		return {}, 0, false
	}
	m = g2p_model_new(cfg)
	if opt != nil && register != nil {
		register(opt, &m)
	}
	ps := g2p_parameters(&m, context.temp_allocator)
	defer delete(ps)
	meta, load_ok := nn.load_parameters(path, ps[:], opt, context.temp_allocator)
	delete(meta, context.temp_allocator)
	if !load_ok {
		g2p_model_free(&m)
		return {}, 0, false
	}
	return m, s, true
}

// Registers every parameter of the model with the optimizer (the order of
// g2p_parameters), as checkpoints expect.
g2p_register :: proc(opt: ^nn.Adam, m: ^G2P_Model) {
	ps := g2p_parameters(m, context.temp_allocator)
	defer delete(ps)
	for p in ps {
		nn.adam_add_param(opt, p)
	}
}

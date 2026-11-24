package acoustic

import nn "../../wotan/wotan/nn"
import train "../train"
import "core:fmt"
import "core:strconv"
import "core:strings"

// Acoustic model files and training checkpoints are wotan parameter files
// (nn.save_parameters): the parameters in acoustic_parameters order, the
// Adam state for checkpoints, and as metadata one line of text with the
// format name, the configuration, the pitch and energy statistics and the
// training step:
//
//     skald-acoustic 1 d_model=256 heads=2 ... f0_mean=211.4 ... step=120000

ACOUSTIC_FILE_MAGIC :: "skald-acoustic"
ACOUSTIC_FILE_VERSION :: 1

// Saves the model (and with `opt` its Adam state, for resuming) with the
// training step reached, through a temporary file and a rename.
acoustic_save :: proc(m: ^Acoustic_Model, path: string, opt: ^nn.Adam = nil, step := 0) -> bool {
	c := m.cfg
	meta := fmt.tprintf(
		"%s %d d_model=%d heads=%d d_ff=%d ff_kernel=%d enc_layers=%d dec_layers=%d pred_filter=%d pred_kernel=%d postnet_layers=%d postnet_channels=%d postnet_kernel=%d n_mels=%d align_channels=%d dropout=%v pred_dropout=%v postnet_dropout=%v align_temperature=%v f0_mean=%v f0_std=%v energy_mean=%v energy_std=%v step=%d",
		ACOUSTIC_FILE_MAGIC,
		ACOUSTIC_FILE_VERSION,
		c.d_model,
		c.heads,
		c.d_ff,
		c.ff_kernel,
		c.enc_layers,
		c.dec_layers,
		c.pred_filter,
		c.pred_kernel,
		c.postnet_layers,
		c.postnet_channels,
		c.postnet_kernel,
		c.n_mels,
		c.align_channels,
		c.dropout,
		c.pred_dropout,
		c.postnet_dropout,
		c.align_temperature,
		m.f0_mean,
		m.f0_std,
		m.energy_mean,
		m.energy_std,
		step,
	)
	ps := acoustic_parameters(m, context.temp_allocator)
	defer delete(ps)
	tmp := strings.concatenate({path, ".tmp"}, context.temp_allocator)
	if !nn.save_parameters(tmp, ps[:], opt, transmute([]u8)meta) {
		return false
	}
	return train.replace_file(tmp, path)
}

// The model description stored in a file: configuration, statistics, step.
Acoustic_File_Info :: struct {
	cfg:                                      Acoustic_Config,
	f0_mean, f0_std, energy_mean, energy_std: f64,
	step:                                     int,
}

acoustic_file_info :: proc(path: string) -> (info: Acoustic_File_Info, ok: bool) {
	meta, mok := nn.read_parameters_metadata(path, context.temp_allocator)
	if !mok {
		return {}, false
	}
	fields := strings.fields(string(meta), context.temp_allocator)
	if len(fields) < 2 || fields[0] != ACOUSTIC_FILE_MAGIC || fields[1] != "1" {
		return {}, false
	}
	c := &info.cfg
	Key_Int :: struct {key: string, p: ^int}
	Key_F64 :: struct {key: string, p: ^f64}
	ints := [?]Key_Int {
		{"d_model", &c.d_model},
		{"heads", &c.heads},
		{"d_ff", &c.d_ff},
		{"ff_kernel", &c.ff_kernel},
		{"enc_layers", &c.enc_layers},
		{"dec_layers", &c.dec_layers},
		{"pred_filter", &c.pred_filter},
		{"pred_kernel", &c.pred_kernel},
		{"postnet_layers", &c.postnet_layers},
		{"postnet_channels", &c.postnet_channels},
		{"postnet_kernel", &c.postnet_kernel},
		{"n_mels", &c.n_mels},
		{"align_channels", &c.align_channels},
		{"step", &info.step},
	}
	floats := [?]Key_F64 {
		{"dropout", &c.dropout},
		{"pred_dropout", &c.pred_dropout},
		{"postnet_dropout", &c.postnet_dropout},
		{"align_temperature", &c.align_temperature},
		{"f0_mean", &info.f0_mean},
		{"f0_std", &info.f0_std},
		{"energy_mean", &info.energy_mean},
		{"energy_std", &info.energy_std},
	}
	seen := 0
	for f in fields[2:] {
		eq := strings.index_byte(f, '=')
		if eq < 0 {
			return {}, false
		}
		key, val := f[:eq], f[eq + 1:]
		// unknown keys from newer files are ignored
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
	ok = seen == len(ints) + len(floats) && c.d_model > 0 && c.heads > 0 && c.d_model % c.heads == 0 && c.n_mels > 0 && info.f0_std > 0 && info.energy_std > 0
	return info, ok
}

// Loads a model file: builds the model from the stored configuration and
// loads its weights (and, with `opt`, the Adam state; the parameters are
// registered with `opt` first, in acoustic_parameters order). Returns the
// training step too. Nothing stays allocated on failure.
acoustic_load :: proc(path: string, opt: ^nn.Adam = nil) -> (m: Acoustic_Model, step: int, ok: bool) {
	info, iok := acoustic_file_info(path)
	if !iok {
		return {}, 0, false
	}
	m = acoustic_model_new(info.cfg)
	m.f0_mean, m.f0_std, m.energy_mean, m.energy_std = info.f0_mean, info.f0_std, info.energy_mean, info.energy_std
	ps := acoustic_parameters(&m, context.temp_allocator)
	defer delete(ps)
	if opt != nil {
		for p in ps {nn.adam_add_param(opt, p)}
	}
	meta, load_ok := nn.load_parameters(path, ps[:], opt, context.temp_allocator)
	delete(meta, context.temp_allocator)
	if !load_ok {
		acoustic_model_free(&m)
		return {}, 0, false
	}
	return m, info.step, true
}

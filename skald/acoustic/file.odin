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
// training step, and whether the model is adapted (has a voice, stored as the
// last parameter):
//
//     skald-acoustic 3 d_model=256 heads=2 ... speaker_dim=256 f0_mean=211.4 ... step=120000 voice=0
//
// Older files still load: version 1 (single-speaker models) has no
// speaker_dim, version 2 no voice.

ACOUSTIC_FILE_MAGIC :: "skald-acoustic"
ACOUSTIC_FILE_VERSION :: 3

// Saves the model (and with `opt` its Adam state, for resuming) with the
// training step reached, through a temporary file and a rename.
acoustic_save :: proc(m: ^Acoustic_Model, path: string, opt: ^nn.Adam = nil, step := 0) -> bool {
	meta := acoustic_metadata(m, step)
	ps := acoustic_parameters(m, context.temp_allocator)
	defer delete(ps)
	tmp := strings.concatenate({path, ".tmp"}, context.temp_allocator)
	if !nn.save_parameters(tmp, ps[:], opt, transmute([]u8)meta) {
		return false
	}
	return train.replace_file(tmp, path)
}

// The metadata line of a model file (format, configuration, statistics,
// step, voice flag), allocated with the temporary allocator.
acoustic_metadata :: proc(m: ^Acoustic_Model, step: int) -> string {
	c := m.cfg
	return fmt.tprintf(
		"%s %d d_model=%d heads=%d d_ff=%d ff_kernel=%d enc_layers=%d dec_layers=%d pred_filter=%d pred_kernel=%d postnet_layers=%d postnet_channels=%d postnet_kernel=%d n_mels=%d align_channels=%d dropout=%v pred_dropout=%v postnet_dropout=%v align_temperature=%v speaker_dim=%d f0_mean=%v f0_std=%v energy_mean=%v energy_std=%v step=%d voice=%d",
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
		c.speaker_dim,
		m.f0_mean,
		m.f0_std,
		m.energy_mean,
		m.energy_std,
		step,
		m.voice != nil ? 1 : 0,
	)
}

// The model description stored in a file: configuration, statistics, step.
Acoustic_File_Info :: struct {
	cfg:                                      Acoustic_Config,
	f0_mean, f0_std, energy_mean, energy_std: f64,
	step:                                     int,
	voice:                                    bool, // an adapted model
}

acoustic_file_info :: proc(path: string) -> (info: Acoustic_File_Info, ok: bool) {
	meta, mok := nn.read_parameters_metadata(path, context.temp_allocator)
	if !mok {
		return {}, false
	}
	return acoustic_info_parse(string(meta))
}

// Parses a metadata line of acoustic_metadata (any file version).
acoustic_info_parse :: proc(meta: string) -> (info: Acoustic_File_Info, ok: bool) {
	fields := strings.fields(meta, context.temp_allocator)
	if len(fields) < 2 || fields[0] != ACOUSTIC_FILE_MAGIC {
		return {}, false
	}
	version, vok := strconv.parse_int(fields[1])
	if !vok || version < 1 || version > ACOUSTIC_FILE_VERSION {
		return {}, false
	}
	voice := 0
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
		{"speaker_dim", &c.speaker_dim}, // not in version 1
		{"voice", &voice}, // last: not in versions 1 and 2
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
	want := len(ints) + len(floats) - (version == 1 ? 2 : version == 2 ? 1 : 0)
	info.voice = voice == 1
	ok = seen == want && (voice == 0 || voice == 1) && (!info.voice || c.speaker_dim > 0) && c.speaker_dim >= 0 && c.d_model > 0 && c.heads > 0 && c.d_model % c.heads == 0 && c.n_mels > 0 && info.f0_std > 0 && info.energy_std > 0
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
	m = acoustic_model_from_info(info)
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

// A new model of the configuration, statistics and voice flag of `info`
// (the voice zero): the shape a model file of that description loads into.
acoustic_model_from_info :: proc(info: Acoustic_File_Info) -> Acoustic_Model {
	m := acoustic_model_new(info.cfg)
	m.f0_mean, m.f0_std, m.energy_mean, m.energy_std = info.f0_mean, info.f0_std, info.energy_mean, info.energy_std
	if info.voice {
		acoustic_set_voice(&m, make([]f64, info.cfg.speaker_dim, context.temp_allocator))
	}
	return m
}

// Starts a multi-speaker model from a trained model without speakers (a warm
// start): every parameter of `path` is copied into the matching first
// parameters of `m` (see acoustic_parameters); the speaker layers keep their
// initial values, so `m` then computes what the loaded model computes. The
// two configurations must be equal apart from speaker_dim. The pitch and
// energy statistics of `m` are left as they are. `m` must be on the host.
acoustic_init_from :: proc(m: ^Acoustic_Model, path: string) -> bool {
	info, iok := acoustic_file_info(path)
	if !iok || info.cfg.speaker_dim != 0 || m.voice != nil {
		return false
	}
	want := m.cfg
	want.speaker_dim = 0
	if info.cfg != want {
		return false
	}
	src, _, ok := acoustic_load(path)
	if !ok {
		return false
	}
	defer acoustic_model_free(&src)
	from := acoustic_parameters(&src, context.temp_allocator)
	to := acoustic_parameters(m, context.temp_allocator)
	defer delete(from)
	defer delete(to)
	if len(to) != len(from) + speaker_parameter_count(m) {
		return false
	}
	for p, i in from {
		if len(p.data.data) != len(to[i].data.data) {
			return false
		}
		copy(to[i].data.data, p.data.data)
	}
	return true
}

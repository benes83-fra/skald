package speaker

import nn "../../wotan/wotan/nn"
import train "../train"
import "core:fmt"
import "core:strconv"
import "core:strings"

// Encoder files are wotan parameter files (nn.save_parameters) whose metadata
// is one line of text:
//
//     skald-speaker 1 sample_rate=16000 n_fft=512 ... step=100000 val_eer=0.042
//
// `encoder.bin` holds the weights; the training checkpoint
// `checkpoint.bin` also holds the Adam state. `val_eer`, the validation equal
// error rate at that step, is only there if the file was saved after a
// validation.

ENCODER_FILE_MAGIC :: "skald-speaker"

// Saves the encoder (with `opt` its Adam state), the step and (if not
// negative) the validation equal error rate, through a temporary file and a
// rename.
encoder_save :: proc(e: ^Encoder, path: string, opt: ^nn.Adam = nil, step := 0, val_eer := -1.0) -> bool {
	c := e.cfg
	meta := fmt.tprintf(
		"%s 1 sample_rate=%d n_fft=%d win_length=%d hop=%d n_mels=%d mel_floor=%v level_db=%v hidden=%d layers=%d embed=%d frames=%d step=%d",
		ENCODER_FILE_MAGIC,
		c.sample_rate,
		c.n_fft,
		c.win_length,
		c.hop,
		c.n_mels,
		c.mel_floor,
		c.level_db,
		c.hidden,
		c.layers,
		c.embed,
		c.frames,
		step,
	)
	if val_eer >= 0 {
		meta = fmt.tprintf("%s val_eer=%v", meta, val_eer)
	}
	ps := encoder_parameters(e, context.temp_allocator)
	tmp := strings.concatenate({path, ".tmp"}, context.temp_allocator)
	if !nn.save_parameters(tmp, ps[:], opt, transmute([]u8)meta) {
		return false
	}
	return train.replace_file(tmp, path)
}

Encoder_File_Info :: struct {
	cfg:     Encoder_Config,
	step:    int,
	val_eer: f64, // -1: not recorded
}

encoder_file_info :: proc(path: string) -> (info: Encoder_File_Info, ok: bool) {
	meta, mok := nn.read_parameters_metadata(path, context.temp_allocator)
	if !mok {
		return {}, false
	}
	fields := strings.fields(string(meta), context.temp_allocator)
	if len(fields) < 2 || fields[0] != ENCODER_FILE_MAGIC || fields[1] != "1" {
		return {}, false
	}
	c := &info.cfg
	info.val_eer = -1
	Key_Int :: struct {
		key: string,
		p:   ^int,
	}
	Key_F64 :: struct {
		key: string,
		p:   ^f64,
	}
	ints := [?]Key_Int {
		{"sample_rate", &c.sample_rate},
		{"n_fft", &c.n_fft},
		{"win_length", &c.win_length},
		{"hop", &c.hop},
		{"n_mels", &c.n_mels},
		{"hidden", &c.hidden},
		{"layers", &c.layers},
		{"embed", &c.embed},
		{"frames", &c.frames},
		{"step", &info.step},
	}
	floats := [?]Key_F64{{"mel_floor", &c.mel_floor}, {"level_db", &c.level_db}}
	seen := 0
	for f in fields[2:] {
		eq := strings.index_byte(f, '=')
		if eq < 0 {
			return {}, false
		}
		key, val := f[:eq], f[eq + 1:]
		if key == "val_eer" {
			v, vok := strconv.parse_f64(val)
			if !vok {return {}, false}
			info.val_eer = v
		}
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
	ok = seen == len(ints) + len(floats) && c.sample_rate > 0 && c.n_fft > 0 && c.hop > 0 && c.n_mels > 0 && c.hidden > 0 && c.layers > 0 && c.embed > 0 && c.frames > 0
	return info, ok
}

// Loads an encoder file (and with `opt` its Adam state; the parameters are
// registered with `opt` first, in encoder_parameters order). Nothing stays
// allocated on failure.
encoder_load :: proc(path: string, opt: ^nn.Adam = nil) -> (e: Encoder, step: int, ok: bool) {
	info, iok := encoder_file_info(path)
	if !iok {
		return {}, 0, false
	}
	e = encoder_new(info.cfg)
	ps := encoder_parameters(&e, context.temp_allocator)
	if opt != nil {
		for p in ps {nn.adam_add_param(opt, p)}
	}
	meta, load_ok := nn.load_parameters(path, ps[:], opt, context.temp_allocator)
	delete(meta, context.temp_allocator)
	if !load_ok {
		encoder_free(&e)
		return {}, 0, false
	}
	return e, info.step, true
}

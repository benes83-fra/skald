/*
Decoding of compressed audio files (FLAC, MP3) through vendor:miniaudio,
into the float64 buffers of `skald/audio`.

This package is separate from `skald/audio` because it links the miniaudio C
library, which on macOS and Linux has to be built once
(`make -C "$(odin root)/vendor/miniaudio/src"`). Programs that only read WAV
files do not need it.
*/
package audio_decode

import audio "../audio"
import "core:path/filepath"
import "core:strings"
import ma "vendor:miniaudio"

// Decodes a FLAC or MP3 file (anything miniaudio reads) at its own sample rate
// and channel count. FLAC is decoded to integers and converted exactly
// (sample / 2^(bits - 1)), so it equals soundfile's float64 output; `format`
// is set to the smallest PCM width that holds the samples. MP3 is decoded to
// float32 and `format` is Float32.
decode_file :: proc(path: string, allocator := context.allocator) -> (a: audio.Audio, ok: bool) {
	cpath := strings.clone_to_cstring(path, context.temp_allocator)
	defer delete(cpath, context.temp_allocator)
	is_flac := strings.to_lower(filepath.ext(path), context.temp_allocator) == ".flac"
	want: ma.format = is_flac ? .s32 : .f32

	config := ma.decoder_config_init(want, 0, 0)
	decoder: ma.decoder
	if ma.decoder_init_file(cpath, &config, &decoder) != .SUCCESS {
		return {}, false
	}
	defer ma.decoder_uninit(&decoder)

	got: ma.format
	channels, rate: u32
	if ma.decoder_get_data_format(&decoder, &got, &channels, &rate, nil, 0) != .SUCCESS || got != want || channels == 0 {
		return {}, false
	}

	CHUNK :: 16384 // frames per read
	ch := int(channels)
	samples := make([dynamic]f64, 0, CHUNK * ch, allocator)
	buf_i32 := make([]i32, CHUNK * ch, context.temp_allocator)
	defer delete(buf_i32, context.temp_allocator)
	buf_f32 := make([]f32, CHUNK * ch, context.temp_allocator)
	defer delete(buf_f32, context.temp_allocator)
	frames_per_read := u64(CHUNK)
	low_bits_used: u32 = 0
	for {
		read: u64
		r: ma.result
		if is_flac {
			r = ma.decoder_read_pcm_frames(&decoder, &buf_i32[0], frames_per_read, &read)
			for v in buf_i32[:int(read) * ch] {
				low_bits_used |= u32(v)
				append(&samples, f64(v) / 2147483648)
			}
		} else {
			r = ma.decoder_read_pcm_frames(&decoder, &buf_f32[0], frames_per_read, &read)
			for v in buf_f32[:int(read) * ch] {
				append(&samples, f64(v))
			}
		}
		if read == 0 || r == .AT_END {
			break
		}
		if r != .SUCCESS {
			delete(samples)
			return {}, false
		}
	}

	a = audio.Audio {
		samples     = samples[:],
		channels    = ch,
		sample_rate = int(rate),
		info        = make([dynamic]audio.Info_Entry, allocator),
		allocator   = allocator,
	}
	switch {
	case !is_flac:
		a.format = .Float32
	case low_bits_used & 0xFFFF == 0:
		a.format = .PCM16
	case low_bits_used & 0xFF == 0:
		a.format = .PCM24
	case:
		a.format = .PCM32
	}
	return a, true
}

// Loads any supported audio file: `.wav` through audio.wav_read, everything
// else through decode_file.
load :: proc(path: string, allocator := context.allocator) -> (a: audio.Audio, ok: bool) {
	if strings.to_lower(filepath.ext(path), context.temp_allocator) == ".wav" {
		w, err := audio.wav_read(path, allocator)
		return w, err == .None
	}
	return decode_file(path, allocator)
}

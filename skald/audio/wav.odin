package audio

import "core:encoding/endian"
import "core:math"
import "core:os"

Wav_Error :: enum u8 {
	None,
	File_Read_Failed,
	File_Write_Failed,
	Not_A_Wav_File,       // no RIFF/WAVE header
	Missing_Fmt_Chunk,
	Missing_Data_Chunk,
	Unsupported_Encoding, // not PCM 16/24/32 or float32
	Malformed,            // inconsistent sizes or channel counts
}

// Reads a WAV file: PCM 16, 24 and 32 bit, float32, plain or
// WAVE_FORMAT_EXTENSIBLE, any channel count, plus LIST/INFO metadata.
// Other chunks are skipped.
wav_read :: proc(path: string, allocator := context.allocator) -> (a: Audio, err: Wav_Error) {
	data, read_err := os.read_entire_file(path, context.temp_allocator)
	if read_err != nil {
		return {}, .File_Read_Failed
	}
	defer delete(data, context.temp_allocator)
	return wav_decode(data, allocator)
}

// Decodes a WAV file held in memory (see wav_read).
wav_decode :: proc(data: []u8, allocator := context.allocator) -> (a: Audio, err: Wav_Error) {
	if len(data) < 12 || string(data[0:4]) != "RIFF" || string(data[8:12]) != "WAVE" {
		return {}, .Not_A_Wav_File
	}
	have_fmt := false
	tag, channels, bits: int
	rate: int
	pcm: []u8
	have_data := false
	info := make([dynamic]Info_Entry, allocator)
	defer if err != .None {
		for e in info {
			delete(e.value, allocator)
		}
		delete(info)
	}

	pos := 12
	for pos + 8 <= len(data) {
		id := string(data[pos:pos + 4])
		size := int(u32le(data[pos + 4:]))
		body_start := pos + 8
		body_end := body_start + size
		if body_end > len(data) {
			// Streaming writers leave the data size unset; take what is there.
			if id != "data" {
				return {}, .Malformed
			}
			body_end = len(data)
		}
		body := data[body_start:body_end]
		switch id {
		case "fmt ":
			if len(body) < 16 {
				return {}, .Malformed
			}
			tag = int(u16le(body[0:]))
			channels = int(u16le(body[2:]))
			rate = int(u32le(body[4:]))
			block_align := int(u16le(body[12:]))
			bits = int(u16le(body[14:]))
			if tag == 0xFFFE {
				if len(body) < 40 {
					return {}, .Malformed
				}
				tag = int(u16le(body[24:])) // first two bytes of the sub-format GUID
			}
			if channels < 1 || bits % 8 != 0 || block_align != channels * bits / 8 {
				return {}, .Malformed
			}
			have_fmt = true
		case "data":
			pcm = body
			have_data = true
		case "LIST":
			if len(body) >= 4 && string(body[0:4]) == "INFO" {
				parse_info(body[4:], &info, allocator)
			}
		}
		pos = body_start + size + (size & 1)
	}
	if !have_fmt {
		return {}, .Missing_Fmt_Chunk
	}
	if !have_data {
		return {}, .Missing_Data_Chunk
	}

	format: Sample_Format
	switch {
	case tag == 1 && bits == 16:
		format = .PCM16
	case tag == 1 && bits == 24:
		format = .PCM24
	case tag == 1 && bits == 32:
		format = .PCM32
	case tag == 3 && bits == 32:
		format = .Float32
	case:
		return {}, .Unsupported_Encoding
	}

	width := bits / 8
	frames := len(pcm) / (width * channels)
	samples := make([]f64, frames * channels, allocator)
	for i in 0 ..< len(samples) {
		b := pcm[i * width:]
		switch format {
		case .PCM16:
			samples[i] = f64(i16(u16le(b))) / 32768
		case .PCM24:
			v := i32(u32(b[0]) | u32(b[1]) << 8 | u32(b[2]) << 16) << 8 >> 8
			samples[i] = f64(v) / 8388608
		case .PCM32:
			samples[i] = f64(i32(u32le(b))) / 2147483648
		case .Float32:
			samples[i] = f64(transmute(f32)u32le(b))
		}
	}
	return Audio {
			samples = samples,
			channels = channels,
			sample_rate = rate,
			format = format,
			info = info,
			allocator = allocator,
		},
		.None
}

// Encodes `a` as a WAV file. Integer formats round to the nearest step (ties
// to even) and clip to the format's range; float32 rounds to the nearest f32.
// The layout is the common minimal one, as scipy and libsndfile write it:
// `fmt ` (16 bytes for PCM; 18 bytes and a `fact` chunk for float), LIST/INFO
// if `a` has metadata, then `data`.
wav_encode :: proc(a: Audio, format: Sample_Format, allocator := context.allocator) -> []u8 {
	width := sample_width(format)
	frames := frame_count(a)
	data_size := frames * a.channels * width
	is_float := format == .Float32

	info_size := 0
	if len(a.info) > 0 {
		info_size = 4 // "INFO"
		for e in a.info {
			n := len(e.value) + 1
			info_size += 8 + n + (n & 1)
		}
	}
	fmt_size := is_float ? 18 : 16
	total := 12 + 8 + fmt_size + (is_float ? 12 : 0) + (info_size > 0 ? 8 + info_size : 0) + 8 + data_size + (data_size & 1)

	out := make([]u8, total, allocator)
	w := 0
	put_id :: proc(out: []u8, w: ^int, id: string) {
		copy(out[w^:], id)
		w^ += 4
	}
	put_u32 :: proc(out: []u8, w: ^int, v: int) {
		endian.put_u32(out[w^:], .Little, u32(v))
		w^ += 4
	}
	put_u16 :: proc(out: []u8, w: ^int, v: int) {
		endian.put_u16(out[w^:], .Little, u16(v))
		w^ += 2
	}

	put_id(out, &w, "RIFF")
	put_u32(out, &w, total - 8)
	put_id(out, &w, "WAVE")

	put_id(out, &w, "fmt ")
	put_u32(out, &w, fmt_size)
	put_u16(out, &w, is_float ? 3 : 1)
	put_u16(out, &w, a.channels)
	put_u32(out, &w, a.sample_rate)
	put_u32(out, &w, a.sample_rate * a.channels * width)
	put_u16(out, &w, a.channels * width)
	put_u16(out, &w, width * 8)
	if is_float {
		put_u16(out, &w, 0) // cbSize
		put_id(out, &w, "fact")
		put_u32(out, &w, 4)
		put_u32(out, &w, frames)
	}

	if info_size > 0 {
		put_id(out, &w, "LIST")
		put_u32(out, &w, info_size)
		put_id(out, &w, "INFO")
		for &e in a.info {
			// the size counts the terminating zero and the pad byte, as libsndfile writes it
			n := len(e.value) + 1
			n += n & 1
			copy(out[w:], e.id[:])
			w += 4
			put_u32(out, &w, n)
			copy(out[w:], e.value)
			w += n // zero and pad byte are already zero
		}
	}

	put_id(out, &w, "data")
	put_u32(out, &w, data_size)
	for x in a.samples {
		switch format {
		case .PCM16:
			endian.put_u16(out[w:], .Little, u16(i16(quantize(x, 32768))))
		case .PCM24:
			v := u32(i32(quantize(x, 8388608)))
			out[w] = u8(v)
			out[w + 1] = u8(v >> 8)
			out[w + 2] = u8(v >> 16)
		case .PCM32:
			endian.put_u32(out[w:], .Little, u32(i32(quantize(x, 2147483648))))
		case .Float32:
			endian.put_u32(out[w:], .Little, transmute(u32)f32(x))
		}
		w += width
	}
	return out
}

// Writes `a` as a WAV file (see wav_encode).
wav_write :: proc(path: string, a: Audio, format: Sample_Format) -> Wav_Error {
	bytes := wav_encode(a, format, context.temp_allocator)
	defer delete(bytes, context.temp_allocator)
	if os.write_entire_file(path, bytes) != nil {
		return .File_Write_Failed
	}
	return .None
}

sample_width :: proc(format: Sample_Format) -> int {
	switch format {
	case .PCM16:
		return 2
	case .PCM24:
		return 3
	case .PCM32, .Float32:
		return 4
	}
	return 0
}

// Rounds x * scale to the nearest integer (ties to even) and clips it to
// [-scale, scale - 1].
@(private)
quantize :: proc(x, scale: f64) -> i64 {
	v := round_half_even(x * scale)
	return i64(clamp(v, -scale, scale - 1))
}

round_half_even :: proc(x: f64) -> f64 {
	r := math.floor(x + 0.5)
	if r - x == 0.5 && math.mod(r, 2) != 0 {
		r -= 1
	}
	return r
}

@(private)
parse_info :: proc(body: []u8, info: ^[dynamic]Info_Entry, allocator := context.allocator) {
	pos := 0
	for pos + 8 <= len(body) {
		size := int(u32le(body[pos + 4:]))
		end := min(pos + 8 + size, len(body))
		value := body[pos + 8:end]
		for len(value) > 0 && value[len(value) - 1] == 0 {
			value = value[:len(value) - 1]
		}
		e := Info_Entry{value = clone_string(string(value), allocator)}
		copy(e.id[:], body[pos:pos + 4])
		append(info, e)
		pos += 8 + size + (size & 1)
	}
}

@(private)
u16le :: #force_inline proc(b: []u8) -> u16 {
	return u16(b[0]) | u16(b[1]) << 8
}

@(private)
u32le :: #force_inline proc(b: []u8) -> u32 {
	return u32(b[0]) | u32(b[1]) << 8 | u32(b[2]) << 16 | u32(b[3]) << 24
}

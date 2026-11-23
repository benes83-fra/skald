/*
Audio buffers and the pure-Odin audio tools: WAV reading and writing,
downmixing, resampling, loudness measurement and normalisation, and
silence trimming and splitting.

Samples are float64 at full scale ±1 and interleaved by frame
(`samples[frame * channels + channel]`), so every PCM bit depth up to 32 bits
converts exactly in both directions. FLAC and MP3 decoding lives in the
separate package `skald/audio_decode`, because it links miniaudio.
*/
package audio

import "base:runtime"

// How samples are stored in a file: the bit depth a decoder found, and the
// encoding the WAV writer uses.
Sample_Format :: enum u8 {
	PCM16,
	PCM24,
	PCM32,
	Float32,
}

// One entry of a WAV file's LIST/INFO chunk, for example `INAM` (title),
// `IART` (artist), `ICMT` (comment) or `ISFT` (software).
Info_Entry :: struct {
	id:    [4]u8,
	value: string,
}

Audio :: struct {
	samples:     []f64, // frames * channels values, interleaved by frame
	channels:    int,
	sample_rate: int,
	format:      Sample_Format, // encoding of the source file; PCM16 for computed audio
	info:        [dynamic]Info_Entry,
	allocator:   runtime.Allocator,
}

// A silent buffer of `frames` frames.
audio_make :: proc(frames, channels, sample_rate: int, allocator := context.allocator) -> Audio {
	return Audio {
		samples = make([]f64, frames * channels, allocator),
		channels = channels,
		sample_rate = sample_rate,
		format = .PCM16,
		info = make([dynamic]Info_Entry, allocator),
		allocator = allocator,
	}
}

audio_destroy :: proc(a: ^Audio) {
	context.allocator = a.allocator
	delete(a.samples)
	for e in a.info {
		delete(e.value)
	}
	delete(a.info)
	a^ = {}
}

frame_count :: proc(a: Audio) -> int {
	return a.channels > 0 ? len(a.samples) / a.channels : 0
}

duration_seconds :: proc(a: Audio) -> f64 {
	return a.sample_rate > 0 ? f64(frame_count(a)) / f64(a.sample_rate) : 0
}

// A copy with the same format and metadata.
audio_clone :: proc(a: Audio, allocator := context.allocator) -> Audio {
	out := audio_make(frame_count(a), a.channels, a.sample_rate, allocator)
	copy(out.samples, a.samples)
	out.format = a.format
	copy_info(&out, a)
	return out
}

// Frames [start, end) as a new buffer with the same format and metadata.
// The range is clamped to the buffer.
audio_slice :: proc(a: Audio, start, end: int, allocator := context.allocator) -> Audio {
	n := frame_count(a)
	s := clamp(start, 0, n)
	e := clamp(end, s, n)
	out := audio_make(e - s, a.channels, a.sample_rate, allocator)
	copy(out.samples, a.samples[s * a.channels:e * a.channels])
	out.format = a.format
	copy_info(&out, a)
	return out
}

// One channel as a plain slice.
channel_samples :: proc(a: Audio, channel: int, allocator := context.allocator) -> []f64 {
	n := frame_count(a)
	out := make([]f64, n, allocator)
	for i in 0 ..< n {
		out[i] = a.samples[i * a.channels + channel]
	}
	return out
}

// Mono by averaging the channels (as librosa.to_mono does). A mono input is copied.
downmix :: proc(a: Audio, allocator := context.allocator) -> Audio {
	n := frame_count(a)
	out := audio_make(n, 1, a.sample_rate, allocator)
	out.format = a.format
	copy_info(&out, a)
	inv := 1.0 / f64(a.channels)
	for i in 0 ..< n {
		s := 0.0
		for c in 0 ..< a.channels {
			s += a.samples[i * a.channels + c]
		}
		out.samples[i] = a.channels == 1 ? s : s * inv
	}
	return out
}

// The value of an INFO entry such as "INAM"; the string belongs to `a`.
info_get :: proc(a: Audio, id: string) -> (value: string, found: bool) {
	if len(id) != 4 {
		return "", false
	}
	for &e in a.info {
		if string(e.id[:]) == id {
			return e.value, true
		}
	}
	return "", false
}

// Sets (or replaces) an INFO entry; `id` must be four ASCII characters.
info_set :: proc(a: ^Audio, id: string, value: string) -> bool {
	if len(id) != 4 {
		return false
	}
	context.allocator = a.allocator
	if a.info == nil {
		a.info = make([dynamic]Info_Entry, a.allocator)
	}
	v := clone_string(value, a.allocator)
	for &e in a.info {
		if string(e.id[:]) == id {
			delete(e.value)
			e.value = v
			return true
		}
	}
	e := Info_Entry{value = v}
	copy(e.id[:], id)
	append(&a.info, e)
	return true
}

@(private)
copy_info :: proc(dst: ^Audio, src: Audio) {
	for e in src.info {
		append(&dst.info, Info_Entry{id = e.id, value = clone_string(e.value, dst.allocator)})
	}
}

@(private)
clone_string :: proc(s: string, allocator: runtime.Allocator) -> string {
	b := make([]u8, len(s), allocator)
	copy(b, s)
	return string(b)
}

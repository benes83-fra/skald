package data

import audio "../audio"
import audio_decode "../audio_decode"
import "core:path/filepath"
import "core:slice"
import "core:strings"

// Reads an audio file as mono samples at `rate`.
load_mono :: proc(path: string, rate: int, allocator := context.allocator) -> (x: []f64, ok: bool) {
	a := audio_decode.load(path, context.temp_allocator) or_return
	if a.channels > 1 {a = audio.downmix(a, context.temp_allocator)}
	if a.sample_rate != rate {
		a = audio.resample(a, rate, context.temp_allocator) or_return
	}
	x = make([]f64, len(a.samples), allocator)
	copy(x, a.samples)
	return x, len(x) > 0
}

// The audio files (.wav, .flac, .mp3) under a folder, at any depth, sorted.
Audio_Files :: struct {
	paths: []string,
}

audio_files :: proc(dir: string) -> (f: Audio_Files, ok: bool) {
	list := make([dynamic]string)
	walk :: proc(dir: string, list: ^[dynamic]string) {
		for e in dir_entries(dir, context.temp_allocator) {
			if e.is_dir {
				walk(e.path, list)
				continue
			}
			ext := strings.to_lower(filepath.ext(e.path), context.temp_allocator)
			if ext == ".wav" || ext == ".flac" || ext == ".mp3" {append(list, strings.clone(e.path))}
		}
	}
	walk(dir, &list)
	slice.sort(list[:])
	return {paths = list[:]}, len(list) > 0
}

audio_files_destroy :: proc(f: ^Audio_Files) {
	for p in f.paths {delete(p)}
	delete(f.paths)
	f^ = {}
}

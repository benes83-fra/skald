package data

import "core:os"
import "core:path/filepath"
import "core:slice"
import "core:strings"

// One utterance of a dataset as found on disk, before preparation.
Source :: struct {
	id:      string, // unique within the dataset, for example LJ001-0001
	speaker: string,
	audio:   string, // path relative to the dataset folder
	text:    string, // the transcript as the dataset gives it
}

// A dataset's utterances, sorted by id; the strings belong to the list.
Source_List :: struct {
	dir:     string, // the dataset folder the audio paths are relative to
	sources: [dynamic]Source,
	arena:   [dynamic]string, // every allocated string
}

source_list_destroy :: proc(l: ^Source_List) {
	for s in l.arena {
		delete(s)
	}
	delete(l.arena)
	delete(l.sources)
	delete(l.dir)
	l^ = {}
}

@(private)
own :: proc(l: ^Source_List, s: string) -> string {
	c := strings.clone(s)
	append(&l.arena, c)
	return c
}

@(private)
sort_sources :: proc(l: ^Source_List) {
	slice.sort_by(l.sources[:], proc(a, b: Source) -> bool {return a.id < b.id})
}

// LJSpeech 1.1 (<dir>/metadata.csv and <dir>/wavs/<id>.wav): 13,100 clips of
// one speaker ("LJ"). The transcript is the third column of metadata.csv
// (numbers, ordinals and money already written out), or the second where the
// third is empty.
list_ljspeech :: proc(dir: string) -> (l: Source_List, ok: bool) {
	meta_path, _ := filepath.join({dir, "metadata.csv"}, context.temp_allocator)
	bytes, err := os.read_entire_file(meta_path, context.temp_allocator)
	if err != nil {
		return {}, false
	}
	defer delete(bytes, context.temp_allocator)
	l.dir = strings.clone(dir)
	rest := string(bytes)
	for line in strings.split_lines_iterator(&rest) {
		cols := strings.split(strings.trim_right(line, "\r"), "|", context.temp_allocator)
		defer delete(cols, context.temp_allocator)
		if len(cols) < 2 || len(cols[0]) == 0 {
			continue
		}
		text := len(cols) >= 3 && len(strings.trim_space(cols[2])) > 0 ? cols[2] : cols[1]
		wav := strings.concatenate({"wavs/", cols[0], ".wav"}, context.temp_allocator)
		append(&l.sources, Source{id = own(&l, cols[0]), speaker = "LJ", audio = own(&l, wav), text = own(&l, text)})
	}
	sort_sources(&l)
	return l, len(l.sources) > 0
}

// VCTK 0.92 (<dir>/wav48_silence_trimmed/<speaker>/<id>_<mic>.flac and
// <dir>/txt/<speaker>/<id>.txt): 110 speakers at 48 kHz. `mic` is "mic1" or
// "mic2"; utterances without a transcript (all of p315, some others) are left
// out.
list_vctk :: proc(dir: string, mic := "mic1") -> (l: Source_List, ok: bool) {
	wav_root, _ := filepath.join({dir, "wav48_silence_trimmed"}, context.temp_allocator)
	speakers, err := os.read_all_directory_by_path(wav_root, context.temp_allocator)
	if err != nil {
		return {}, false
	}
	defer os.file_info_slice_delete(speakers, context.temp_allocator)
	l.dir = strings.clone(dir)
	suffix := strings.concatenate({"_", mic, ".flac"}, context.temp_allocator)
	for sp in speakers {
		if sp.type != .Directory {
			continue
		}
		files, ferr := os.read_all_directory_by_path(sp.fullpath, context.temp_allocator)
		if ferr != nil {
			continue
		}
		defer os.file_info_slice_delete(files, context.temp_allocator)
		for f in files {
			if !strings.has_suffix(f.name, suffix) {
				continue
			}
			id := f.name[:len(f.name) - len(suffix)]
			txt_rel := strings.concatenate({"txt/", sp.name, "/", id, ".txt"}, context.temp_allocator)
			txt_path, _ := filepath.join({dir, txt_rel}, context.temp_allocator)
			text, terr := os.read_entire_file(txt_path, context.temp_allocator)
			if terr != nil {
				continue
			}
			audio_rel := strings.concatenate({"wav48_silence_trimmed/", sp.name, "/", f.name}, context.temp_allocator)
			append(&l.sources, Source{id = own(&l, id), speaker = own(&l, sp.name), audio = own(&l, audio_rel), text = own(&l, strings.trim_space(string(text)))})
		}
	}
	sort_sources(&l)
	return l, len(l.sources) > 0
}

// A LibriTTS-R subset (<dir>/<speaker>/<chapter>/<id>.wav with
// <id>.normalized.txt), for example <root>/LibriTTS_R/train-clean-100: 24 kHz
// audio, the speaker is the first folder level.
list_libritts_r :: proc(dir: string) -> (l: Source_List, ok: bool) {
	l.dir = strings.clone(dir)
	add_libritts_r(&l, dir, "") or_return
	sort_sources(&l)
	return l, len(l.sources) > 0
}

// Several LibriTTS-R subsets of the folder `root` (<root>/<subset>/...) as one
// list, for example train-clean-100 and train-clean-360: the audio paths are
// relative to `root` and start with the subset's name. Utterance ids and
// speakers are unique across LibriTTS-R's subsets. False if a subset is
// missing or holds no utterances.
list_libritts_r_subsets :: proc(root: string, subsets: []string) -> (l: Source_List, ok: bool) {
	l.dir = strings.clone(root)
	for sub in subsets {
		dir, _ := filepath.join({root, sub}, context.temp_allocator)
		before := len(l.sources)
		if !add_libritts_r(&l, dir, sub) || len(l.sources) == before {
			source_list_destroy(&l)
			return {}, false
		}
	}
	sort_sources(&l)
	return l, len(l.sources) > 0
}

// Adds the utterances of the LibriTTS-R subset folder `dir` to `l`, with
// `prefix` + "/" in front of the audio paths when it is not empty.
@(private)
add_libritts_r :: proc(l: ^Source_List, dir, prefix: string) -> bool {
	if !os.is_dir(dir) {
		return false
	}
	lead := len(prefix) > 0 ? strings.concatenate({prefix, "/"}, context.temp_allocator) : ""
	for sp in dir_entries(dir, context.temp_allocator) {
		if !sp.is_dir {
			continue
		}
		for ch in dir_entries(sp.path, context.temp_allocator) {
			if !ch.is_dir {
				continue
			}
			for f in dir_entries(ch.path, context.temp_allocator) {
				name := filepath.base(f.path)
				if f.is_dir || !strings.has_suffix(name, ".wav") {
					continue
				}
				id := name[:len(name) - len(".wav")]
				txt_path, _ := filepath.join({ch.path, strings.concatenate({id, ".normalized.txt"}, context.temp_allocator)}, context.temp_allocator)
				text, terr := os.read_entire_file(txt_path, context.temp_allocator)
				if terr != nil {
					continue
				}
				audio_rel := strings.concatenate({lead, filepath.base(sp.path), "/", filepath.base(ch.path), "/", name}, context.temp_allocator)
				append(&l.sources, Source{id = own(l, id), speaker = own(l, filepath.base(sp.path)), audio = own(l, audio_rel), text = own(l, strings.trim_space(string(text)))})
			}
		}
	}
	return true
}

// The user's own recordings: every .wav, .flac or .mp3 file in `dir` that
// has a transcript beside it (same name, .txt), all of one speaker.
list_user_recordings :: proc(dir: string, speaker: string) -> (l: Source_List, ok: bool) {
	files, err := os.read_all_directory_by_path(dir, context.temp_allocator)
	if err != nil {
		return {}, false
	}
	defer os.file_info_slice_delete(files, context.temp_allocator)
	l.dir = strings.clone(dir)
	spk := own(&l, speaker)
	for f in files {
		if f.type != .Regular {
			continue
		}
		ext := strings.to_lower(filepath.ext(f.name), context.temp_allocator)
		if ext != ".wav" && ext != ".flac" && ext != ".mp3" {
			continue
		}
		id := f.name[:len(f.name) - len(ext)]
		txt_path, _ := filepath.join({dir, strings.concatenate({id, ".txt"}, context.temp_allocator)}, context.temp_allocator)
		text, terr := os.read_entire_file(txt_path, context.temp_allocator)
		if terr != nil {
			continue
		}
		append(&l.sources, Source{id = own(&l, id), speaker = spk, audio = own(&l, f.name), text = own(&l, strings.trim_space(string(text)))})
	}
	sort_sources(&l)
	return l, len(l.sources) > 0
}

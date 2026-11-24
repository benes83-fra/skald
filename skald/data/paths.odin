/*
Datasets: where they live on disk, their preparation into a feature store,
and batching for training (guide: docs/data_guide.md).

All datasets sit under one data root: the folder named by the environment
variable SKALD_DATA, or `data` in the working directory when it is unset.
Datasets are large, so the root is best kept outside synced folders
(OneDrive, Dropbox, iCloud). Expected layout, as the archives unpack:

    <root>/LJSpeech-1.1/metadata.csv, wavs/<id>.wav
    <root>/VCTK-Corpus-0.92/txt/, wav48_silence_trimmed/
    <root>/LibriTTS_R/dev-clean/<speaker>/<chapter>/<utterance>.wav
    <root>/cmudict/cmudict.dict        (cmusphinx/cmudict, with its LICENSE)

Prepared datasets go to <root>/prepared/<name>.
*/
package data

import "core:os"
import "core:path/filepath"

DATA_ROOT_ENV :: "SKALD_DATA"

// The data root (see the package comment). The string is allocated.
data_root :: proc(allocator := context.allocator) -> string {
	if v, found := os.lookup_env(DATA_ROOT_ENV, allocator); found && len(v) > 0 {
		return v
	}
	return clone(DEFAULT_DATA_ROOT, allocator)
}

DEFAULT_DATA_ROOT :: "data"

// <root>/LibriTTS_R/<subset> (subset as in the archive names: "dev-clean",
// "train-clean-100", ...), and whether that folder exists.
libritts_r_dir :: proc(subset: string, allocator := context.allocator) -> (dir: string, ok: bool) {
	root := data_root(context.temp_allocator)
	defer delete(root, context.temp_allocator)
	dir, _ = filepath.join({root, "LibriTTS_R", subset}, allocator)
	return dir, os.is_dir(dir)
}

// <root>/LJSpeech-1.1, and whether that folder exists.
ljspeech_dir :: proc(allocator := context.allocator) -> (dir: string, ok: bool) {
	return root_dir({"LJSpeech-1.1"}, allocator)
}

// <root>/VCTK-Corpus-0.92, and whether that folder exists.
vctk_dir :: proc(allocator := context.allocator) -> (dir: string, ok: bool) {
	return root_dir({"VCTK-Corpus-0.92"}, allocator)
}

// <root>/prepared/<name>, the default output folder of a preparation, and
// whether it exists.
prepared_dir :: proc(name: string, allocator := context.allocator) -> (dir: string, ok: bool) {
	return root_dir({"prepared", name}, allocator)
}

@(private)
root_dir :: proc(parts: []string, allocator := context.allocator) -> (dir: string, ok: bool) {
	root := data_root(context.temp_allocator)
	defer delete(root, context.temp_allocator)
	all := make([dynamic]string, context.temp_allocator)
	defer delete(all)
	append(&all, root)
	append(&all, ..parts)
	dir, _ = filepath.join(all[:], allocator)
	return dir, os.is_dir(dir)
}

// <root>/cmudict/cmudict.dict, and whether that file exists.
cmudict_path :: proc(allocator := context.allocator) -> (path: string, ok: bool) {
	root := data_root(context.temp_allocator)
	defer delete(root, context.temp_allocator)
	path, _ = filepath.join({root, "cmudict", "cmudict.dict"}, allocator)
	return path, os.exists(path)
}

@(private)
clone :: proc(s: string, allocator := context.allocator) -> string {
	b := make([]u8, len(s), allocator)
	copy(b, s)
	return string(b)
}

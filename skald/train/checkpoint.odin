package train

import "core:os"
import "core:path/filepath"

// Moves `tmp` over `path`, replacing it in one step (a rename on the same
// volume), so a reader never sees a half-written file. False if the rename
// fails; `tmp` is then removed.
replace_file :: proc(tmp, path: string) -> bool {
	if os.rename(tmp, path) != nil {
		os.remove(tmp)
		return false
	}
	return true
}

// `<dir>/<name>`, allocated.
run_file :: proc(dir, name: string, allocator := context.allocator) -> string {
	p, _ := filepath.join({dir, name}, allocator)
	return p
}

// Creates the run folder (and its parents) if needed.
make_run_dir :: proc(dir: string) -> bool {
	return os.make_directory_all(dir) == nil || os.is_dir(dir)
}

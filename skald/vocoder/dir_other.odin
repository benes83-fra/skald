#+build !windows
package vocoder

import "core:os"

// One entry of a folder: its path and whether it is a folder to descend into.
@(private)
Dir_Entry :: struct {
	path:   string,
	is_dir: bool,
}

// The entries of a folder, unordered; none if it cannot be read.
@(private)
dir_entries :: proc(dir: string, allocator := context.allocator) -> []Dir_Entry {
	list := make([dynamic]Dir_Entry, allocator)
	entries, err := os.read_all_directory_by_path(dir, context.temp_allocator)
	if err != nil {return list[:]}
	for e in entries {
		append(&list, Dir_Entry{clone(e.fullpath, allocator), e.type == .Directory})
	}
	return list[:]
}

@(private = "file")
clone :: proc(s: string, allocator := context.allocator) -> string {
	b := make([]u8, len(s), allocator)
	copy(b, s)
	return string(b)
}

#+build windows
package vocoder

import "core:os"
import win32 "core:sys/windows"

// One entry of a folder: its path (the folder's absolute path + separator +
// name, as core:os writes it) and whether it is a folder to descend into (not a symbolic link
// or mount point).
@(private)
Dir_Entry :: struct {
	path:   string,
	is_dir: bool,
}

// The entries of a folder, without "." and "..", unordered; none if it
// cannot be read. Only the names FindFirstFileW / FindNextFileW return are
// used: core:os opens every entry to read its file id, which over the
// 33,000 files of train-clean-100 takes minutes instead of a second.
@(private)
dir_entries :: proc(dir: string, allocator := context.allocator) -> []Dir_Entry {
	list := make([dynamic]Dir_Entry, allocator)
	dir := os.get_absolute_path(dir, context.temp_allocator) or_else dir
	sep := len(dir) > 0 && (dir[len(dir) - 1] == '/' || dir[len(dir) - 1] == '\\') ? "" : "\\"
	pattern := win32.utf8_to_wstring(concat(dir, sep, "*"), context.temp_allocator)
	fd: win32.WIN32_FIND_DATAW
	h := win32.FindFirstFileW(pattern, &fd)
	if h == win32.INVALID_HANDLE_VALUE {return list[:]}
	defer win32.FindClose(h)
	for {
		name, err := win32.wstring_to_utf8(win32.wstring(raw_data(fd.cFileName[:])), -1, context.temp_allocator)
		if err == nil && name != "." && name != ".." {
			link := fd.dwFileAttributes & win32.FILE_ATTRIBUTE_REPARSE_POINT != 0 && (fd.dwReserved0 == win32.IO_REPARSE_TAG_SYMLINK || fd.dwReserved0 == win32.IO_REPARSE_TAG_MOUNT_POINT)
			is_dir := !link && fd.dwFileAttributes & win32.FILE_ATTRIBUTE_DIRECTORY != 0
			append(&list, Dir_Entry{concat(dir, sep, name, allocator = allocator), is_dir})
		}
		if !win32.FindNextFileW(h, &fd) {break}
	}
	return list[:]
}

@(private = "file")
concat :: proc(parts: ..string, allocator := context.temp_allocator) -> string {
	n := 0
	for p in parts {n += len(p)}
	b := make([]u8, n, allocator)
	i := 0
	for p in parts {i += copy(b[i:], p)}
	return string(b)
}

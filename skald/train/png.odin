package train

import "core:hash"
import "core:os"

// Writes an 8-bit grayscale PNG (pixels row-major, top row first) with
// uncompressed deflate blocks: plain to write, readable by any viewer. For
// plots such as alignments; through a temporary file and a rename.
write_gray_png :: proc(path: string, pixels: []u8, width, height: int) -> bool {
	assert(len(pixels) == width * height && width > 0 && height > 0)
	raw := make([dynamic]u8, 0, height * (width + 1), context.temp_allocator)
	defer delete(raw)
	for y in 0 ..< height {
		append(&raw, 0) // filter: none
		append(&raw, ..pixels[y * width:(y + 1) * width])
	}
	z := make([dynamic]u8, context.temp_allocator)
	defer delete(z)
	append(&z, 0x78, 0x01)
	for at := 0; at < len(raw); at += 65535 {
		n := min(65535, len(raw) - at)
		append(&z, at + n == len(raw) ? 1 : 0, u8(n), u8(n >> 8), u8(~n), u8(~n >> 8))
		append(&z, ..raw[at:at + n])
	}
	be32(&z, hash.adler32(raw[:]))

	out := make([dynamic]u8, context.temp_allocator)
	defer delete(out)
	append(&out, 0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a)
	ihdr: [13]u8
	put_be32(ihdr[0:], u32(width))
	put_be32(ihdr[4:], u32(height))
	ihdr[8], ihdr[9] = 8, 0 // 8 bits, grayscale
	chunk(&out, "IHDR", ihdr[:])
	chunk(&out, "IDAT", z[:])
	chunk(&out, "IEND", nil)

	tmp_path := concat_tmp(path)
	if os.write_entire_file(tmp_path, out[:]) != nil {
		return false
	}
	return replace_file(tmp_path, path)
}

@(private = "file")
concat_tmp :: proc(path: string) -> string {
	b := make([]u8, len(path) + 4, context.temp_allocator)
	copy(b, path)
	copy(b[len(path):], ".tmp")
	return string(b)
}

@(private = "file")
chunk :: proc(out: ^[dynamic]u8, kind: string, body: []u8) {
	be32(out, u32(len(body)))
	start := len(out)
	append(out, ..transmute([]u8)kind)
	append(out, ..body)
	be32(out, hash.crc32(out[start:]))
}

@(private = "file")
be32 :: proc(out: ^[dynamic]u8, v: u32) {
	append(out, u8(v >> 24), u8(v >> 16), u8(v >> 8), u8(v))
}

@(private = "file")
put_be32 :: proc(b: []u8, v: u32) {
	b[0], b[1], b[2], b[3] = u8(v >> 24), u8(v >> 16), u8(v >> 8), u8(v)
}

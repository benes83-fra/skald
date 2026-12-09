package data

import "core:fmt"
import "core:os"
import "core:path/filepath"
import "core:strings"

// Prompts for the recording mode (`skald record`): sentences to read aloud,
// each with an id that names its recording (<id>.wav and <id>.txt, the layout
// list_user_recordings reads).
Prompt :: struct {
	id, text: string,
}

Prompt_List :: struct {
	prompts: [dynamic]Prompt,
	arena:   [dynamic]string, // every allocated string
}

prompt_list_destroy :: proc(l: ^Prompt_List) {
	for s in l.arena {delete(s)}
	delete(l.arena)
	delete(l.prompts)
	l^ = {}
}

// <root>/cmu_arctic/cmuarctic.data, the CMU ARCTIC prompt list (1,132
// phonetically balanced sentences from out-of-copyright Project Gutenberg
// texts, festvox.org/cmu_arctic), and whether it exists.
arctic_prompts_path :: proc(allocator := context.allocator) -> (path: string, ok: bool) {
	dir, _ := root_dir({"cmu_arctic"}, context.temp_allocator)
	path, _ = filepath.join({dir, "cmuarctic.data"}, allocator)
	return path, os.is_file(path)
}

// Reads a prompt file in either of two forms, told apart by the first
// non-empty line:
//
//     ( arctic_a0001 "Author of the danger trail, Philip Steels, etc." )   Festival (CMU ARCTIC)
//     Author of the danger trail, Philip Steels, etc.                       one sentence per line
//
// Plain sentences get the ids prompt_0001, prompt_0002, ... in file order.
// Empty lines are skipped. False if the file cannot be read, holds no prompt,
// or a Festival line is malformed.
read_prompts :: proc(path: string) -> (l: Prompt_List, ok: bool) {
	bytes, err := os.read_entire_file(path, context.temp_allocator)
	if err != nil {
		return {}, false
	}
	return parse_prompts(string(bytes))
}

// read_prompts on the text of a prompt file.
parse_prompts :: proc(src: string) -> (l: Prompt_List, ok: bool) {
	rest := src
	festival := false
	decided := false
	n := 0
	own :: proc(l: ^Prompt_List, s: string) -> string {
		c := strings.clone(s)
		append(&l.arena, c)
		return c
	}
	for line in strings.split_lines_iterator(&rest) {
		ln := strings.trim_space(line)
		if len(ln) == 0 {continue}
		if !decided {
			festival = strings.has_prefix(ln, "(")
			decided = true
		}
		if !festival {
			n += 1
			append(&l.prompts, Prompt{id = own(&l, fmt.tprintf("prompt_%04d", n)), text = own(&l, ln)})
			continue
		}
		// ( id "text" )
		if !strings.has_prefix(ln, "(") || !strings.has_suffix(ln, ")") {
			prompt_list_destroy(&l)
			return {}, false
		}
		inner := strings.trim_space(ln[1:len(ln) - 1])
		sp := strings.index_any(inner, " \t")
		if sp <= 0 {
			prompt_list_destroy(&l)
			return {}, false
		}
		id := inner[:sp]
		quoted := strings.trim_space(inner[sp:])
		if len(quoted) < 2 || quoted[0] != '"' || quoted[len(quoted) - 1] != '"' {
			prompt_list_destroy(&l)
			return {}, false
		}
		append(&l.prompts, Prompt{id = own(&l, id), text = own(&l, quoted[1:len(quoted) - 1])})
	}
	if len(l.prompts) == 0 {
		prompt_list_destroy(&l)
		return {}, false
	}
	return l, true
}

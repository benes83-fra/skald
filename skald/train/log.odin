/*
Training infrastructure shared by skald's models: run logs and timing.
(Checkpoints of parameters with their optimizer state come from wotan.)
*/
package train

import "core:fmt"
import "core:os"
import "core:strings"
import "core:time"

// A training log: one CSV row per logged step in `<dir>/log.csv`, appended
// across restarts, plus a line on stdout unless `quiet`.
Run_Log :: struct {
	file:    ^os.File,
	columns: []string,
	start:   time.Tick,
	quiet:   bool,
}

// Opens (or creates) `<dir>/log.csv`, creating `dir` if needed, and writes
// the header if the file is new. An existing log with other columns (a run
// started before columns were added) is first rewritten with `columns`:
// values move to their column by name, and columns a row lacks stay empty.
// False if the folder or file cannot be made or rewritten.
run_log_open :: proc(dir: string, columns: []string, quiet := false) -> (log: Run_Log, ok: bool) {
	if os.make_directory_all(dir) != nil && !os.is_dir(dir) {
		return {}, false
	}
	path := strings.concatenate({dir, "/log.csv"}, context.temp_allocator)
	defer delete(path, context.temp_allocator)
	is_new := !os.exists(path)
	if !is_new && !run_log_migrate(path, columns) {
		return {}, false
	}
	f, err := os.open(path, {.Write, .Create, .Append})
	if err != nil {
		return {}, false
	}
	log = Run_Log {
		file    = f,
		columns = columns,
		start   = time.tick_now(),
		quiet   = quiet,
	}
	if is_new {
		os.write_string(f, strings.join(columns, ",", context.temp_allocator))
		os.write_string(f, "\n")
	}
	return log, true
}

@(private = "file")
run_log_migrate :: proc(path: string, columns: []string) -> bool {
	text, err := os.read_entire_file(path, context.temp_allocator)
	if err != nil {
		return false
	}
	header := strings.join(columns, ",", context.temp_allocator)
	lines := strings.split_lines(string(text), context.temp_allocator)
	if len(lines) == 0 || strings.trim_right(lines[0], "\r") == header {
		return true
	}
	old := strings.split(strings.trim_right(lines[0], "\r"), ",", context.temp_allocator)
	from := make([]int, len(columns), context.temp_allocator) // old index of each column, or -1
	for c, i in columns {
		from[i] = -1
		for o, j in old {if o == c {from[i] = j}}
	}
	b := strings.builder_make(context.temp_allocator)
	strings.write_string(&b, header)
	strings.write_byte(&b, '\n')
	for line in lines[1:] {
		line := strings.trim_right(line, "\r")
		if len(line) == 0 {continue}
		values := strings.split(line, ",", context.temp_allocator)
		for j, i in from {
			if i > 0 {strings.write_byte(&b, ',')}
			if j >= 0 && j < len(values) {strings.write_string(&b, values[j])}
		}
		strings.write_byte(&b, '\n')
	}
	tmp := strings.concatenate({path, ".tmp"}, context.temp_allocator)
	if os.write_entire_file(tmp, b.buf[:]) != nil {
		return false
	}
	return replace_file(tmp, path)
}

run_log_close :: proc(log: ^Run_Log) {
	if log.file != nil {
		os.close(log.file)
	}
	log^ = {}
}

// Writes one row: the values in column order (numbers with full precision),
// flushed so a crash keeps everything logged so far.
run_log_row :: proc(log: ^Run_Log, values: ..f64) {
	b := strings.builder_make(context.temp_allocator)
	defer strings.builder_destroy(&b)
	for v, i in values {
		if i > 0 {
			strings.write_byte(&b, ',')
		}
		fmt.sbprintf(&b, "%.17g", v)
	}
	strings.write_byte(&b, '\n')
	os.write_string(log.file, strings.to_string(b))
	os.flush(log.file)
	if !log.quiet {
		fmt.printf("[%7.1f s]", elapsed_seconds(log^))
		for v, i in values {
			name := i < len(log.columns) ? log.columns[i] : "?"
			fmt.printf(" %s %.6g", name, v)
		}
		fmt.println()
	}
}

// Seconds since the log was opened.
elapsed_seconds :: proc(log: Run_Log) -> f64 {
	return time.duration_seconds(time.tick_since(log.start))
}

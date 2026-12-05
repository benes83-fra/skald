package speaker

import data "../data"
import dsp "../dsp"
import train "../train"
import "base:runtime"
import "core:fmt"
import "core:os"
import "core:path/filepath"
import "core:slice"
import "core:strconv"
import "core:strings"
import "core:sync"
import "core:thread"
import "core:time"

/*
A feature cache holds the encoder's log-mels of every utterance of a corpus,
so training reads windows instead of decoding audio. It is a folder:

    mels.bin     "SKALDSP1", then per utterance its log-mel as f32
                 [frames * n_mels], frames-major, little-endian
    index.tsv    "# " and the settings line, a line of column names, then
                 one row per utterance: speaker, chapter, id, frames, offset
                 (byte offset of its log-mel in mels.bin)

The speaker is the first folder level below the corpus folder and the
chapter (the recording session) the second, as in LibriTTS-R
(<speaker>/<chapter>/<id>.wav); files directly in a speaker's folder have an
empty chapter. Both files are written to temporary names and renamed, the
index last, so a cache whose index exists is complete.
*/

#assert(ODIN_ENDIAN == .Little)

CACHE_MAGIC :: "SKALDSP1"
CACHE_COLUMNS :: "speaker\tchapter\tid\tframes\toffset"

// The settings line of the features (stored in index.tsv and compared when
// a cache is reused).
features_line :: proc(cfg: Encoder_Config, allocator := context.allocator) -> string {
	return fmt.aprintf(
		"skald-speaker-features 1 sample_rate=%d n_fft=%d win_length=%d hop=%d n_mels=%d mel_floor=%v level_db=%v",
		cfg.sample_rate,
		cfg.n_fft,
		cfg.win_length,
		cfg.hop,
		cfg.n_mels,
		cfg.mel_floor,
		cfg.level_db,
		allocator = allocator,
	)
}

Cache_Utterance :: struct {
	speaker: int, // index into Cache.speakers
	chapter: string,
	id:      string,
	frames:  int,
	offset:  i64,
}

Cache :: struct {
	dir:        string,
	settings:   string,
	n_mels:     int,
	speakers:   []string, // sorted
	utterances: []Cache_Utterance, // in the order of index.tsv
	by_speaker: [][]int, // utterance indices of each speaker
	file:       ^os.File, // mels.bin
	text:       []u8, // index.tsv (the strings point into it)
}

Cache_Report :: struct {
	files:      int, // audio files found
	utterances: int, // in the cache
	skipped:    int, // unreadable, too short or silent
	speakers:   int,
	frames:     int,
	reused:     bool, // the cache existed with the same settings
	seconds:    f64,
}

@(private)
Cache_Work :: struct {
	paths: []string,
	cfg:   Encoder_Config,
	next:  int, // atomic
	mels:  [][]f32,
}

@(private)
cache_worker :: proc(p: rawptr) {
	w := (^Cache_Work)(p)
	defer runtime.default_temp_allocator_destroy(auto_cast context.temp_allocator.data)
	for {
		i := sync.atomic_add(&w.next, 1)
		if i >= len(w.paths) {
			break
		}
		if m, ok := utterance_mel_file(w.paths[i], w.cfg, context.temp_allocator); ok && m.frames > 0 {
			out := make([]f32, len(m.data))
			for v, j in m.data {out[j] = f32(v)}
			w.mels[i] = out
		}
		free_all(context.temp_allocator)
	}
}

// Where a file sits below the corpus folder: speaker, chapter, id (the file
// name without extension). False if it is not in a speaker's folder.
@(private)
file_place :: proc(root, path: string) -> (speaker, chapter, id: string, ok: bool) {
	rel := path
	if strings.has_prefix(path, root) {rel = path[len(root):]}
	rel = strings.trim_left(rel, "/\\")
	parts := strings.split_multi(rel, {"/", "\\"}, context.temp_allocator)
	if len(parts) < 2 {
		return
	}
	name := parts[len(parts) - 1]
	id = name[:len(name) - len(filepath.ext(name))]
	speaker = parts[0]
	if len(parts) >= 3 {chapter = parts[1]}
	return speaker, chapter, id, true
}

// Builds the feature cache of the audio below `audio_dir` in `out_dir`
// (reused if complete with the same settings), on `threads` threads (0: one
// per core).
cache_build :: proc(audio_dir, out_dir: string, cfg := ENCODER_BASE, threads := 0, progress := false) -> (report: Cache_Report, ok: bool) {
	start := time.tick_now()
	settings := features_line(cfg, context.temp_allocator)
	index_path := train.run_file(out_dir, "index.tsv", context.temp_allocator)
	if os.exists(index_path) {
		if c, cok := cache_open(out_dir); cok {
			same := c.settings == settings
			if same {report = cache_report(&c)}
			cache_close(&c)
			if same {
				report.reused = true
				report.seconds = time.duration_seconds(time.tick_since(start))
				return report, true
			}
		}
	}
	files := data.audio_files(audio_dir) or_return
	defer data.audio_files_destroy(&files)
	report.files = len(files.paths)
	if !train.make_run_dir(out_dir) {
		return report, false
	}
	root := os.get_absolute_path(audio_dir, context.temp_allocator) or_else audio_dir

	mels_path := train.run_file(out_dir, "mels.bin", context.temp_allocator)
	mels_tmp := strings.concatenate({mels_path, ".tmp"}, context.temp_allocator)
	f, ferr := os.create(mels_tmp)
	if ferr != nil {
		return report, false
	}
	index := strings.builder_make()
	defer strings.builder_destroy(&index)
	fmt.sbprintf(&index, "# %s\n%s\n", settings, CACHE_COLUMNS)
	_, werr := os.write(f, transmute([]u8)string(CACHE_MAGIC))
	write_ok := werr == nil
	offset := i64(len(CACHE_MAGIC))

	CHUNK :: 1024
	n_threads := threads > 0 ? threads : max(os.get_processor_core_count(), 1)
	for lo := 0; lo < len(files.paths) && write_ok; lo += CHUNK {
		hi := min(lo + CHUNK, len(files.paths))
		w := Cache_Work {
			paths = files.paths[lo:hi],
			cfg   = cfg,
			mels  = make([][]f32, hi - lo),
		}
		ts := make([]^thread.Thread, min(n_threads, hi - lo))
		for &th in ts {th = thread.create_and_start_with_data(&w, cache_worker, context)}
		for th in ts {
			thread.join(th)
			thread.destroy(th)
		}
		delete(ts)
		for m, i in w.mels {
			spk, chapter, id, pok := file_place(root, w.paths[i])
			if m == nil || !pok {
				report.skipped += 1
				continue
			}
			if _, err := os.write(f, slice.to_bytes(m)); err != nil {
				write_ok = false
				break
			}
			frames := len(m) / cfg.n_mels
			fmt.sbprintf(&index, "%s\t%s\t%s\t%d\t%d\n", spk, chapter, id, frames, offset)
			offset += i64(len(m) * size_of(f32))
			report.utterances += 1
			report.frames += frames
		}
		for m in w.mels {delete(m)}
		delete(w.mels)
		if progress {
			fmt.printfln("%d / %d files, %d utterances, %.0f s", hi, len(files.paths), report.utterances, time.duration_seconds(time.tick_since(start)))
		}
	}
	os.close(f)
	if !write_ok || report.utterances == 0 {
		os.remove(mels_tmp)
		return report, false
	}
	index_tmp := strings.concatenate({index_path, ".tmp"}, context.temp_allocator)
	if os.write_entire_file(index_tmp, index.buf[:]) != nil {
		os.remove(mels_tmp)
		return report, false
	}
	if !train.replace_file(mels_tmp, mels_path) || !train.replace_file(index_tmp, index_path) {
		return report, false
	}
	c := cache_open(out_dir) or_return
	report.speakers = len(c.speakers)
	cache_close(&c)
	report.seconds = time.duration_seconds(time.tick_since(start))
	return report, true
}

@(private)
cache_report :: proc(c: ^Cache) -> (r: Cache_Report) {
	r.utterances, r.files = len(c.utterances), len(c.utterances)
	r.speakers = len(c.speakers)
	for u in c.utterances {r.frames += u.frames}
	return
}

// Opens a complete feature cache (index.tsv and mels.bin of `dir`).
cache_open :: proc(dir: string) -> (c: Cache, ok: bool) {
	text, err := os.read_entire_file(train.run_file(dir, "index.tsv", context.temp_allocator), context.allocator)
	if err != nil {
		return {}, false
	}
	c.text = text
	c.dir = strings.clone(dir)
	defer if !ok {cache_close(&c)}
	rest := string(text)
	head, _ := strings.split_lines_iterator(&rest)
	cols, _ := strings.split_lines_iterator(&rest)
	if !strings.has_prefix(head, "# ") || cols != CACHE_COLUMNS {
		return c, false
	}
	c.settings = head[2:]
	c.n_mels = settings_int(c.settings, "n_mels")
	if c.n_mels <= 0 {
		return c, false
	}
	utts := make([dynamic]Cache_Utterance)
	names := make([dynamic]string, context.temp_allocator) // each utterance's speaker
	for line in strings.split_lines_iterator(&rest) {
		f := strings.split(line, "\t", context.temp_allocator)
		if len(f) != 5 {
			delete(utts)
			return c, false
		}
		frames, fok := strconv.parse_int(f[3])
		offset, ook := strconv.parse_i64(f[4])
		if !fok || !ook || frames <= 0 {
			delete(utts)
			return c, false
		}
		append(&names, f[0])
		append(&utts, Cache_Utterance{chapter = f[1], id = f[2], frames = frames, offset = offset})
	}
	c.utterances = utts[:]
	uniq := slice.clone(names[:], context.temp_allocator)
	slice.sort(uniq)
	uniq = slice.unique(uniq)
	c.speakers = make([]string, len(uniq))
	copy(c.speakers, uniq)
	counts := make([]int, len(c.speakers), context.temp_allocator)
	for &u, i in c.utterances {
		u.speaker, _ = slice.binary_search(c.speakers, names[i])
		counts[u.speaker] += 1
	}
	c.by_speaker = make([][]int, len(c.speakers))
	for &b, i in c.by_speaker {b = make([]int, counts[i])}
	fill := make([]int, len(c.speakers), context.temp_allocator)
	for u, i in c.utterances {
		c.by_speaker[u.speaker][fill[u.speaker]] = i
		fill[u.speaker] += 1
	}
	ferr: os.Error
	c.file, ferr = os.open(train.run_file(dir, "mels.bin", context.temp_allocator))
	if ferr != nil {
		c.file = nil
		return c, false
	}
	magic: [8]u8
	if n, rerr := os.read_full(c.file, magic[:]); rerr != nil || n != 8 || string(magic[:]) != CACHE_MAGIC {
		return c, false
	}
	return c, true
}

cache_close :: proc(c: ^Cache) {
	if c.file != nil {os.close(c.file)}
	for b in c.by_speaker {delete(b)}
	delete(c.by_speaker)
	delete(c.speakers)
	delete(c.utterances)
	delete(c.text)
	delete(c.dir)
	c^ = {}
}

// Reads frames [start, start + len(out) / n_mels) of utterance i into `out`.
cache_read :: proc(c: ^Cache, i, start: int, out: []f32) -> bool {
	u := c.utterances[i]
	n := len(out) / c.n_mels
	if start < 0 || start + n > u.frames {
		return false
	}
	buf := slice.to_bytes(out)
	got, err := os.read_at(c.file, buf, u.offset + i64(start * c.n_mels * size_of(f32)))
	return err == nil && got == len(buf)
}

// The log-mel of utterance i (all frames), as float64.
cache_mel :: proc(c: ^Cache, i: int, allocator := context.allocator) -> (m: dsp.Mel_Spectrogram, ok: bool) {
	u := c.utterances[i]
	buf := make([]f32, u.frames * c.n_mels, context.temp_allocator)
	cache_read(c, i, 0, buf) or_return
	m = {data = make([]f64, len(buf), allocator), frames = u.frames, n_mels = c.n_mels, allocator = allocator}
	for v, j in buf {m.data[j] = f64(v)}
	return m, true
}

// The value of `key=` in a settings line (0 if absent).
@(private)
settings_int :: proc(settings, key: string) -> int {
	for f in strings.fields(settings, context.temp_allocator) {
		if strings.has_prefix(f, key) && len(f) > len(key) && f[len(key)] == '=' {
			v, _ := strconv.parse_int(f[len(key) + 1:])
			return v
		}
	}
	return 0
}

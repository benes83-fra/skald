package data

import audio_decode "../audio_decode"
import text "../text"
import train "../train"
import "base:runtime"
import "core:fmt"
import "core:os"
import "core:path/filepath"
import "core:slice"
import "core:strings"
import "core:sync"
import "core:thread"
import "core:time"

// Settings of a preparation run.
Prepare_Config :: struct {
	features:   Feature_Config,
	shard_size: int, // utterances per shard file
	threads:    int, // worker threads for the audio features; 0: one per core
	limit:      int, // > 0: only the first `limit` utterances (by id)
	stop_after: int, // > 0: return after writing this many new shards (to test resuming)
	fresh:      bool, // remove an earlier preparation in the folder first
	progress:   bool, // print a line per shard
}

PREPARE_DEFAULT :: Prepare_Config {
	features   = FEATURES_24K,
	shard_size = 256,
}

Prepare_Report :: struct {
	utterances:      int, // in the source list (after `limit`)
	prepared:        int, // with status ok
	skipped_audio:   int,
	skipped_text:    int,
	g2p_words:       int, // distinct words pronounced by the G2P model
	hours:           f64, // of prepared (trimmed) audio
	shards:          int,
	shards_reused:   int, // found complete from an earlier run
	complete:        bool, // false when stopped by `stop_after`
	seconds:         f64,
}

// Prepares the utterances of `list` into a feature store in `out_dir` (see
// store.odin): text to symbols through `fe` (words outside its lexicon are
// pronounced by fe.g2p in advance, in alphabetical batches), audio to
// features (feature_signal, compute_features) on several threads. Shards
// complete from an earlier run with the same settings and utterances are
// kept, so an interrupted preparation resumes where it stopped and ends with
// the same files. False if the folder cannot be written or holds a
// preparation with other settings (use `fresh`).
prepare :: proc(list: ^Source_List, out_dir: string, fe: text.Frontend, cfg := PREPARE_DEFAULT) -> (report: Prepare_Report, ok: bool) {
	start_time := time.tick_now()
	if !feature_config_valid(cfg.features) || cfg.shard_size < 1 || !train.make_run_dir(out_dir) {
		return {}, false
	}
	if cfg.fresh {
		remove_preparation(out_dir)
	}
	settings := feature_config_line(cfg.features, context.temp_allocator)
	defer delete(settings, context.temp_allocator)
	sources := list.sources[:]
	if cfg.limit > 0 && cfg.limit < len(sources) {
		sources = sources[:cfg.limit]
	}
	report.utterances = len(sources)

	// text: pronounce the unknown words once, then convert every transcript
	extra := text.lexicon_make()
	defer text.lexicon_destroy(&extra)
	report.g2p_words = pronounce_unknown(fe, &extra, sources)
	lex_fe := text.Frontend{lexicon = fe.lexicon, extra = &extra}
	symbols := make([][]u8, len(sources))
	texts := make([]string, len(sources))
	text_ok := make([]bool, len(sources))
	defer {
		delete(text_ok)
		for s in symbols {
			delete(s)
		}
		delete(symbols)
		for s in texts {
			delete(s)
		}
		delete(texts)
	}
	for src, i in sources {
		r, rok := text.text_to_symbols(lex_fe, src.text)
		if !rok || len(r.symbols) == 0 {
			if rok {
				text.front_result_destroy(&r)
			}
			texts[i] = text.normalize(src.text)
			continue
		}
		text_ok[i] = true
		symbols[i] = make([]u8, len(r.symbols))
		for s, j in r.symbols {
			symbols[i][j] = u8(s)
		}
		texts[i] = strings.clone(r.text)
		text.front_result_destroy(&r)
	}

	n_shards := (len(sources) + cfg.shard_size - 1) / cfg.shard_size
	report.shards = n_shards
	written := 0
	for sh in 0 ..< n_shards {
		lo, hi := sh * cfg.shard_size, min((sh + 1) * cfg.shard_size, len(sources))
		path := train.run_file(out_dir, shard_name(sh, context.temp_allocator), context.temp_allocator)
		switch shard_matches(path, settings, sources[lo:hi]) {
		case .Yes:
			report.shards_reused += 1
			continue
		case .Other_Settings:
			return report, false
		case .No:
		}
		if cfg.stop_after > 0 && written == cfg.stop_after {
			report.seconds = time.duration_seconds(time.tick_since(start_time))
			return report, true
		}
		shard_start := time.tick_now()
		if !prepare_shard(list.dir, sources[lo:hi], symbols[lo:hi], texts[lo:hi], text_ok[lo:hi], path, settings, cfg) {
			return report, false
		}
		written += 1
		if cfg.progress {
			fmt.printfln("shard %d/%d: %d utterances in %.1f s", sh + 1, n_shards, hi - lo, time.duration_seconds(time.tick_since(shard_start)))
		}
	}
	if !write_manifest(out_dir, settings, n_shards) {
		return report, false
	}
	report.complete = true
	ds, dok := dataset_open(out_dir)
	if !dok {
		return report, false
	}
	report.prepared = len(ds.utterances)
	report.hours = dataset_hours(&ds)
	report.skipped_audio, report.skipped_text = ds.skipped[.Audio], ds.skipped[.Text]
	dataset_close(&ds)
	report.seconds = time.duration_seconds(time.tick_since(start_time))
	return report, true
}

// LJSpeech 1.1 from <root>/LJSpeech-1.1 (list_ljspeech).
prepare_ljspeech :: proc(out_dir: string, fe: text.Frontend, cfg := PREPARE_DEFAULT) -> (report: Prepare_Report, ok: bool) {
	dir, found := ljspeech_dir(context.temp_allocator)
	if !found {
		return {}, false
	}
	list := list_ljspeech(dir) or_return
	defer source_list_destroy(&list)
	return prepare(&list, out_dir, fe, cfg)
}

// VCTK 0.92 from <root>/VCTK-Corpus-0.92 (list_vctk).
prepare_vctk :: proc(out_dir: string, fe: text.Frontend, cfg := PREPARE_DEFAULT, mic := "mic1") -> (report: Prepare_Report, ok: bool) {
	dir, found := vctk_dir(context.temp_allocator)
	if !found {
		return {}, false
	}
	list := list_vctk(dir, mic) or_return
	defer source_list_destroy(&list)
	return prepare(&list, out_dir, fe, cfg)
}

// A LibriTTS-R subset from <root>/LibriTTS_R/<subset> (list_libritts_r).
prepare_libritts_r :: proc(subset: string, out_dir: string, fe: text.Frontend, cfg := PREPARE_DEFAULT) -> (report: Prepare_Report, ok: bool) {
	dir, found := libritts_r_dir(subset, context.temp_allocator)
	if !found {
		return {}, false
	}
	list := list_libritts_r(dir) or_return
	defer source_list_destroy(&list)
	return prepare(&list, out_dir, fe, cfg)
}

// Recordings with transcripts in `dir` (list_user_recordings).
prepare_user_recordings :: proc(dir, speaker: string, out_dir: string, fe: text.Frontend, cfg := PREPARE_DEFAULT) -> (report: Prepare_Report, ok: bool) {
	list := list_user_recordings(dir, speaker) or_return
	defer source_list_destroy(&list)
	return prepare(&list, out_dir, fe, cfg)
}

// Removes the manifest and shards of an earlier preparation.
remove_preparation :: proc(dir: string) {
	files, err := os.read_all_directory_by_path(dir, context.temp_allocator)
	if err != nil {
		return
	}
	defer os.file_info_slice_delete(files, context.temp_allocator)
	for f in files {
		if f.name == "manifest.tsv" || (strings.has_prefix(f.name, "shard_") && (strings.has_suffix(f.name, ".bin") || strings.has_suffix(f.name, ".bin.tmp"))) {
			os.remove(f.fullpath)
		}
	}
}

@(private)
Shard_Match :: enum u8 {
	No,
	Yes,
	Other_Settings,
}

// Whether the shard at `path` is complete for exactly these utterances.
@(private)
shard_matches :: proc(path, settings: string, sources: []Source) -> Shard_Match {
	if !os.exists(path) {
		return .No
	}
	got, rows, txt, _, ok := read_shard_header(path, context.temp_allocator)
	if !ok {
		return .No
	}
	defer {
		delete(rows)
		delete(txt, context.temp_allocator)
	}
	if got != settings {
		return .Other_Settings
	}
	if len(rows) != len(sources) {
		return .No
	}
	for r, i in rows {
		if r.id != sources[i].id || r.speaker != sources[i].speaker || r.audio != sources[i].audio {
			return .No
		}
	}
	return .Yes
}

// Collects the words of all transcripts that `fe`'s lexicon lacks, sorts
// them, pronounces them with fe.g2p in batches and adds them to `extra`.
// Returns how many were added (0 without a G2P model).
@(private)
pronounce_unknown :: proc(fe: text.Frontend, extra: ^text.Lexicon, sources: []Source) -> int {
	if fe.g2p == nil {
		return 0
	}
	seen := make(map[string]bool, allocator = context.temp_allocator)
	defer delete(seen)
	words := make([dynamic]string, context.temp_allocator)
	defer {
		for w in words {
			delete(w)
		}
		delete(words)
	}
	base := text.Frontend{lexicon = fe.lexicon}
	for src in sources {
		unk := text.unknown_words(base, src.text)
		defer delete(unk)
		for w in unk {
			if w in seen {
				delete(w)
				continue
			}
			seen[w] = true
			append(&words, w)
		}
	}
	slice.sort(words[:])
	added := 0
	BATCH :: 256
	for lo := 0; lo < len(words); lo += BATCH {
		chunk := words[lo:min(lo + BATCH, len(words))]
		preds := text.g2p_predict(fe.g2p, chunk)
		for p, i in preds {
			if text.lexicon_add(extra, chunk[i], p) {
				added += 1
			}
			delete(p)
		}
		delete(preds)
	}
	return added
}

@(private)
Shard_Work :: struct {
	dir:     string,
	sources: []Source,
	cfg:     Feature_Config,
	next:    int, // atomic
	feats:   []Features,
	spans:   []Feature_Span,
	ok:      []bool,
}

@(private)
shard_worker :: proc(data: rawptr) {
	w := (^Shard_Work)(data)
	defer runtime.default_temp_allocator_destroy(auto_cast context.temp_allocator.data)
	for {
		i := sync.atomic_add(&w.next, 1)
		if i >= len(w.sources) {
			break
		}
		w.ok[i] = utterance_features(w.dir, w.sources[i], w.cfg, &w.feats[i], &w.spans[i])
		free_all(context.temp_allocator)
	}
}

@(private)
utterance_features :: proc(dir: string, src: Source, cfg: Feature_Config, f: ^Features, span: ^Feature_Span) -> bool {
	path, _ := filepath.join({dir, src.audio}, context.temp_allocator)
	a, ok := audio_decode.load(path, context.temp_allocator)
	if !ok {
		return false
	}
	x, sp, xok := feature_signal(a, cfg, context.temp_allocator)
	span^ = sp
	if !xok {
		return false
	}
	f^, ok = compute_features(x, cfg)
	return ok
}

// Computes and writes one shard.
@(private)
prepare_shard :: proc(dir: string, sources: []Source, symbols: [][]u8, texts: []string, text_ok: []bool, path, settings: string, cfg: Prepare_Config) -> bool {
	n := len(sources)
	w := Shard_Work {
		dir     = dir,
		sources = sources,
		cfg     = cfg.features,
		feats   = make([]Features, n),
		spans   = make([]Feature_Span, n),
		ok      = make([]bool, n),
	}
	defer {
		for &f in w.feats {
			features_destroy(&f)
		}
		delete(w.feats)
		delete(w.spans)
		delete(w.ok)
	}
	n_threads := cfg.threads > 0 ? cfg.threads : max(os.get_processor_core_count(), 1)
	n_threads = min(n_threads, n)
	threads := make([]^thread.Thread, n_threads, context.temp_allocator)
	defer delete(threads, context.temp_allocator)
	for &t in threads {
		t = thread.create_and_start_with_data(&w, shard_worker, context)
	}
	for t in threads {
		thread.join(t)
		thread.destroy(t)
	}

	rows := make([]Utterance, n, context.temp_allocator)
	defer delete(rows, context.temp_allocator)
	offset: i64 = 0
	for src, i in sources {
		r := &rows[i]
		r.id, r.speaker, r.audio, r.text = src.id, src.speaker, src.audio, texts[i]
		r.trim_start, r.trim_end, r.samples = w.spans[i].trim_start, w.spans[i].trim_end, w.spans[i].samples
		switch {
		case !text_ok[i]:
			r.status = .Text
		case !w.ok[i]:
			r.status = .Audio
		case:
			f := &w.feats[i]
			delete(f.symbols, f.allocator)
			f.symbols = slice.clone(symbols[i], f.allocator)
			r.status = .Ok
			r.frames, r.n_symbols, r.offset = f.frames, len(f.symbols), offset
			offset += i64(record_size(f.frames, f.n_mels, len(f.symbols)))
			for t in 0 ..< f.frames {
				if f.f0[t] > 0 {
					v := f64(f.f0[t])
					r.voiced += 1
					r.f0_sum += v
					r.f0_sq += v * v
				}
				e := f64(f.energy[t])
				r.energy_sum += e
				r.energy_sq += e * e
			}
		}
	}
	return write_shard(path, settings, rows, w.feats)
}

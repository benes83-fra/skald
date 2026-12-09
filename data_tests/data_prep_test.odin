package main

import audio_decode "../skald/audio_decode"
import data "../skald/data"
import dsp "../skald/dsp"
import text "../skald/text"
import train "../skald/train"
import "base:runtime"
import "core:fmt"
import "core:os"
import "core:path/filepath"
import "core:slice"

// Loads CMUdict and the trained G2P model (<root>/runs/g2p/g2p.bin) for
// the preparation tests.
load_frontend :: proc(lex: ^text.Lexicon, m: ^text.G2P_Model) -> (fe: text.Frontend, ok: bool) {
	path, found := data.cmudict_path(context.temp_allocator)
	if !found {
		check(false, "cmudict.dict not found under the data root (see README, Data)")
		return {}, false
	}
	l, lok := text.load_cmudict(path)
	if !lok {
		check(false, "cmudict.dict does not parse")
		return {}, false
	}
	lex^ = l
	root := data.data_root(context.temp_allocator)
	model := train.run_file(root, "runs/g2p/g2p.bin", context.temp_allocator)
	g, _, gok := text.g2p_load(model)
	if !gok {
		check(false, "no G2P model at %s (skald g2p-train)", model)
		text.lexicon_destroy(lex)
		return {}, false
	}
	m^ = g
	return text.Frontend{lexicon = lex, g2p = m}, true
}

// Preparing the first utterances of LJSpeech: the stored features equal the
// S2 features computed again from the WAV files, a preparation stopped after
// one shard and resumed gives the same files as an uninterrupted one, and
// batches cover exactly the real frames. Then the full preparation in
// <root>/prepared/ljspeech (skald prepare ljspeech), if complete: every
// utterance accounted for, a sample of utterances equal to the S2 features.
ljspeech_prepare_test :: proc() {
	fmt.println("ljspeech_prepare_test: LJSpeech preparation, resuming, feature store against S2, batches")
	dir, found := data.ljspeech_dir(context.temp_allocator)
	if !found {
		check(false, "LJSpeech-1.1 not found under the data root (see README, Data)")
		return
	}
	list, lok := data.list_ljspeech(dir)
	defer data.source_list_destroy(&list)
	check(lok && len(list.sources) == 13100, "list_ljspeech: %d utterances, expected 13,100", len(list.sources))
	if !lok {
		return
	}
	check(list.sources[0].id == "LJ001-0001" && list.sources[0].speaker == "LJ", "first utterance %v", list.sources[0])

	lex: text.Lexicon
	m: text.G2P_Model
	fe, fok := load_frontend(&lex, &m)
	if !fok {
		return
	}
	defer {
		text.lexicon_destroy(&lex)
		text.g2p_model_free(&m)
	}

	tmp, terr := os.make_directory_temp("", "skald_ljspeech_*", context.allocator)
	if terr != nil {
		check(false, "cannot create a temporary folder")
		return
	}
	defer {
		os.remove_all(tmp)
		delete(tmp)
	}
	full := filepath.join({tmp, "full"}, context.temp_allocator) or_else ""
	resumed := filepath.join({tmp, "resumed"}, context.temp_allocator) or_else ""
	cfg := data.PREPARE_DEFAULT
	cfg.limit = 48
	cfg.shard_size = 16
	r, ok := data.prepare(&list, full, fe, cfg)
	check(ok && r.complete && r.prepared == 48, "prepare 48: ok %v, report %v", ok, r)
	cfg.stop_after = 1
	r1, ok1 := data.prepare(&list, resumed, fe, cfg)
	check(ok1 && !r1.complete, "stopped run: ok %v, complete %v", ok1, r1.complete)
	cfg.stop_after = 0
	r2, ok2 := data.prepare(&list, resumed, fe, cfg)
	check(ok2 && r2.complete && r2.shards_reused == 1, "resumed run: ok %v, reused %d of %d", ok2, r2.shards_reused, r2.shards)
	identical := true
	for name in ([]string{"manifest.tsv", "shard_00000.bin", "shard_00001.bin", "shard_00002.bin"}) {
		a, ea := os.read_entire_file(filepath.join({full, name}, context.temp_allocator) or_else "", context.temp_allocator)
		b, eb := os.read_entire_file(filepath.join({resumed, name}, context.temp_allocator) or_else "", context.temp_allocator)
		same := ea == nil && eb == nil && slice.equal(a, b)
		check(same, "%s differs between the uninterrupted and the resumed run", name)
		identical &&= same
	}

	ds, dok := data.dataset_open(full)
	check(dok, "dataset_open failed")
	if !dok {
		return
	}
	defer data.dataset_close(&ds)
	all := make([]int, len(ds.utterances), context.temp_allocator)
	for &v, i in all {
		v = i
	}
	frames := check_stored_features(&ds, dir, all)
	plan := data.epoch_batches(&ds, all, data.BATCH_DEFAULT, 0, context.temp_allocator)
	batches := 0
	for b in 0 ..< data.batch_count(plan) {
		batch, bok := data.batch_load(&ds, data.batch_indices(plan, b))
		check(bok, "batch_load failed")
		if bok {
			check_batch_masks(&ds, &batch)
			data.batch_destroy(&batch)
			batches += 1
		}
	}
	fmt.printfln("    48 utterances: %d frames equal to the S2 features; stopped and resumed run identical: %v; %d batches with exact masks", frames, identical, batches)

	// the full preparation
	pdir, pfound := data.prepared_dir("ljspeech", context.temp_allocator)
	pds, pok := data.dataset_open(pdir)
	if !pfound || !pok {
		check(false, "no complete preparation in %s (skald prepare ljspeech)", pdir)
		return
	}
	defer data.dataset_close(&pds)
	n := len(pds.utterances) + pds.skipped[.Audio] + pds.skipped[.Text]
	check(n == 13100 && len(pds.utterances) >= 13000, "full preparation: %d prepared, %v left out, %d in all", len(pds.utterances), pds.skipped, n)
	sample := make([dynamic]int, context.temp_allocator)
	for i := 0; i < len(pds.utterances); i += 997 {
		append(&sample, i)
	}
	pframes := check_stored_features(&pds, dir, sample[:])
	fmt.printfln("    full preparation: %d of 13,100 utterances, %.2f h; %d sampled utterances (%d frames) equal to the S2 features", len(pds.utterances), data.dataset_hours(&pds), len(sample), pframes)
}

// LibriTTS-R dev-clean: the listing finds every utterance with its speaker,
// a small multi-speaker preparation works, and the speaker split keeps
// speakers apart.
libritts_prepare_test :: proc() {
	fmt.println("libritts_prepare_test: LibriTTS-R dev-clean listing, preparation and speaker split")
	dir, found := data.libritts_r_dir("dev-clean", context.temp_allocator)
	if !found {
		check(false, "LibriTTS-R dev-clean not found under the data root (see README, Data)")
		return
	}
	list, lok := data.list_libritts_r(dir)
	defer data.source_list_destroy(&list)
	speakers := make(map[string]int, allocator = context.temp_allocator)
	for s in list.sources {
		speakers[s.speaker] += 1
	}
	check(lok && len(list.sources) > 5000 && len(speakers) == 40, "list_libritts_r: %d utterances, %d speakers", len(list.sources), len(speakers))
	if !lok {
		return
	}
	lex: text.Lexicon
	m: text.G2P_Model
	fe, fok := load_frontend(&lex, &m)
	if !fok {
		return
	}
	defer {
		text.lexicon_destroy(&lex)
		text.g2p_model_free(&m)
	}
	// every 100th utterance: many speakers, few utterances
	sub := data.Source_List{dir = list.dir}
	for i := 0; i < len(list.sources); i += 100 {
		append(&sub.sources, list.sources[i])
	}
	defer delete(sub.sources)
	tmp, terr := os.make_directory_temp("", "skald_libritts_*", context.allocator)
	if terr != nil {
		check(false, "cannot create a temporary folder")
		return
	}
	defer {
		os.remove_all(tmp)
		delete(tmp)
	}
	r, ok := data.prepare(&sub, tmp, fe, data.PREPARE_DEFAULT)
	check(ok && r.complete && r.prepared == len(sub.sources), "prepare %d: ok %v, report %v", len(sub.sources), ok, r)
	ds, dok := data.dataset_open(tmp)
	if !dok {
		check(false, "dataset_open failed")
		return
	}
	defer data.dataset_close(&ds)
	all := make([]int, len(ds.utterances), context.temp_allocator)
	for &v, i in all {
		v = i
	}
	frames := check_stored_features(&ds, list.dir, all)
	tr, va := data.dataset_split(&ds, .By_Speaker, 10, context.temp_allocator)
	val_speakers := make(map[int]bool, allocator = context.temp_allocator)
	for i in va {
		val_speakers[ds.utterances[i].speaker_index] = true
	}
	apart := true
	for i in tr {
		apart &&= ds.utterances[i].speaker_index not_in val_speakers
	}
	check(apart && len(va) > 0, "speaker split: %d validation utterances, speakers apart %v", len(va), apart)
	fmt.printfln("    %d utterances of %d speakers prepared, %d frames equal to the S2 features; speaker split %d/%d utterances, %d validation speakers", len(ds.utterances), len(ds.speakers), frames, len(tr), len(va), len(val_speakers))
}

// VCTK 0.92: the listing finds the 44,283 mic1 utterances of 109 speakers
// that have a transcript (counted by a Python walk of the corpus folders),
// and the full preparation in <root>/prepared/vctk (skald prepare vctk)
// accounts for all of them; a sample of its utterances, decoded from the
// 48 kHz FLAC files, equals the S2 features.
vctk_prepare_test :: proc() {
	fmt.println("vctk_prepare_test: VCTK listing and full preparation")
	dir, found := data.vctk_dir(context.temp_allocator)
	if !found {
		check(false, "VCTK 0.92 not found under the data root (see README, Data)")
		return
	}
	list, lok := data.list_vctk(dir)
	defer data.source_list_destroy(&list)
	speakers := make(map[string]int, allocator = context.temp_allocator)
	for src in list.sources {speakers[src.speaker] += 1}
	check(lok && len(list.sources) == 44283 && len(speakers) == 109, "list_vctk: %d utterances, %d speakers (the corpus has 44,283 and 109)", len(list.sources), len(speakers))
	pdir, pfound := data.prepared_dir("vctk", context.temp_allocator)
	pds, pok := data.dataset_open(pdir)
	if !pfound || !pok {
		check(false, "no complete preparation in %s (skald prepare vctk)", pdir)
		return
	}
	defer data.dataset_close(&pds)
	n := len(pds.utterances) + pds.skipped[.Audio] + pds.skipped[.Text]
	check(n == 44283 && len(pds.utterances) >= 44000, "full preparation: %d prepared, %v left out, %d in all", len(pds.utterances), pds.skipped, n)
	sample := make([dynamic]int, context.temp_allocator)
	for i := 0; i < len(pds.utterances); i += 997 {append(&sample, i)}
	frames := check_stored_features(&pds, dir, sample[:])
	fmt.printfln("    %d utterances of %d speakers listed; full preparation: %d prepared, %.2f h; %d sampled utterances (%d frames) equal to the S2 features", len(list.sources), len(speakers), len(pds.utterances), data.dataset_hours(&pds), len(sample), frames)
}

// Recomputes the features of the utterances `indices` from their audio
// (feature_signal, then dsp.log_mel_spectrogram, frame_energy and pyin) and
// checks the store holds exactly these values. Returns the frames compared.
check_stored_features :: proc(ds: ^data.Dataset, src_dir: string, indices: []int) -> int {
	frames := 0
	for i in indices {
		runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
		u := ds.utterances[i]
		f, fok := data.read_features(ds, i, context.temp_allocator)
		path := filepath.join({src_dir, u.audio}, context.temp_allocator) or_else ""
		a, aok := audio_decode.load(path, context.temp_allocator) // WAV, FLAC or MP3
		if !fok || !aok {
			check(false, "%s: cannot read the features or the audio", u.id)
			continue
		}
		x, span, xok := data.feature_signal(a, data.FEATURES_24K, context.temp_allocator)
		if !xok || span.trim_start != u.trim_start || span.trim_end != u.trim_end {
			check(false, "%s: trimmed span %v, manifest %d..%d", u.id, span, u.trim_start, u.trim_end)
			continue
		}
		mel := dsp.log_mel_spectrogram(x, dsp.MEL_24K, context.temp_allocator)
		s := dsp.stft(x, dsp.STFT_24K, context.temp_allocator)
		energy := dsp.frame_energy(s, context.temp_allocator)
		pitch, _ := dsp.pyin(x, dsp.F0_24K, allocator = context.temp_allocator)
		same := mel.frames == f.frames && len(pitch.f0) == f.frames && len(energy) == f.frames
		if same {
			for v, j in mel.data {
				same &&= f.mel[j] == f32(v)
			}
			for t in 0 ..< f.frames {
				same &&= f.energy[t] == f32(energy[t])
				same &&= f.f0[t] == (pitch.voiced[t] ? f32(pitch.f0[t]) : 0)
			}
		}
		check(same, "%s: stored features differ from the S2 features", u.id)
		frames += f.frames
	}
	return frames
}

// The masks of a batch are 1 exactly on the real frames and symbols, the
// values there are the stored ones, and the padding is 0.
check_batch_masks :: proc(ds: ^data.Dataset, b: ^data.Batch) {
	T, S, M := b.frames, b.n_symbols, b.n_mels
	mask_sum, real := 0, 0
	for i, k in b.utterances {
		f, ok := data.read_features(ds, i, context.temp_allocator)
		if !ok {
			check(false, "read_features failed")
			return
		}
		real += f.frames
		good := b.frame_lengths[k] == f.frames && b.symbol_lengths[k] == len(f.symbols)
		for t in 0 ..< T {
			r := t < f.frames
			good &&= b.frame_mask[k * T + t] == (r ? 1 : 0)
			mask_sum += int(b.frame_mask[k * T + t])
			good &&= b.f0[k * T + t] == (r ? f.f0[t] : 0) && b.energy[k * T + t] == (r ? f.energy[t] : 0)
			for mm in 0 ..< M {
				good &&= b.mel[(k * T + t) * M + mm] == (r ? f.mel[t * M + mm] : 0)
			}
		}
		for j in 0 ..< S {
			r := j < len(f.symbols)
			good &&= b.symbol_mask[k * S + j] == (r ? 1 : 0) && b.symbols[k * S + j] == (r ? i32(f.symbols[j]) : 0)
		}
		check(good, "batch row %d (%s): masks, values or padding wrong", k, ds.utterances[i].id)
	}
	check(mask_sum == real, "frame mask sums to %d, real frames %d", mask_sum, real)
}

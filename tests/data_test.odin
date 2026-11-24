package main

import audio "../skald/audio"
import data "../skald/data"
import dsp "../skald/dsp"
import text "../skald/text"
import "core:fmt"
import "core:math"
import "core:os"
import "core:path/filepath"
import "core:slice"

// A small lexicon for the generated recordings.
DATA_TEST_LEXICON :: `hello HH AH0 L OW1
world W ER1 L D
the DH AH0
quick K W IH1 K
fox F AA1 K S
`

// Generated recordings for the preparation tests: harmonic tones with a
// gliding pitch between stretches of near-silence, at different rates and
// channel counts. The last but one is too short to prepare (less than one
// FFT window), the last has a word outside the lexicon.
Gen_Recording :: struct {
	name:     string,
	rate:     int,
	channels: int,
	seconds:  f64,
	f0:       f64,
	text:     string,
}

GEN_RECORDINGS := [?]Gen_Recording {
	{"a01", 22050, 1, 1.2, 120, "Hello world."},
	{"a02", 24000, 1, 0.7, 210, "The quick fox!"},
	{"a03", 48000, 2, 1.9, 160, "hello, the world"},
	{"a04", 16000, 1, 0.9, 95, "Quick, quick."},
	{"a05", 44100, 1, 2.4, 260, "the fox; the world"},
	{"a06", 24000, 1, 0.01, 150, "hello"},
	{"a07", 24000, 1, 1.0, 140, "hello zyzzyva"},
}

write_recordings :: proc(dir: string) -> bool {
	for g, k in GEN_RECORDINGS {
		n := int(g.seconds * f64(g.rate))
		pad := g.seconds < 0.05 ? 0 : g.rate / 5 // 0.2 s of near-silence on both sides
		a := audio.audio_make(n + 2 * pad, g.channels, g.rate)
		defer audio.audio_destroy(&a)
		phase := 0.0
		for i in 0 ..< n + 2 * pad {
			v := 1e-4 * math.sin(f64(i) * 0.37 + f64(k)) // faint noise floor
			if i >= pad && i < pad + n {
				tt := f64(i - pad) / f64(g.rate)
				f := g.f0 * (1 + 0.15 * tt / g.seconds)
				phase += 2 * math.PI * f / f64(g.rate)
				v += 0.3 * math.sin(phase) + 0.15 * math.sin(2 * phase) + 0.08 * math.sin(3 * phase)
			}
			for c in 0 ..< g.channels {
				a.samples[i * g.channels + c] = v * (c == 0 ? 1 : 0.8)
			}
		}
		wav := filepath.join({dir, fmt.tprintf("%s.wav", g.name)}, context.temp_allocator) or_else ""
		txt := filepath.join({dir, fmt.tprintf("%s.txt", g.name)}, context.temp_allocator) or_else ""
		if audio.wav_write(wav, a, .PCM16) != .None || os.write_entire_file(txt, g.text) != nil {
			return false
		}
	}
	return true
}

// Preparation of generated recordings: the stored features equal the S2
// features computed again from the audio; an interrupted preparation resumes
// to the same files; batches cover exactly the real frames; splits and
// epoch plans behave.
data_pipeline_test :: proc() {
	fmt.println("data_pipeline_test: preparation, feature store, resuming, batches and splits")
	tmp, terr := os.make_directory_temp("", "skald_data_test_*", context.allocator)
	if terr != nil {
		check(false, "cannot create a temporary folder")
		return
	}
	defer {
		os.remove_all(tmp)
		delete(tmp)
	}
	src := filepath.join({tmp, "src"}, context.temp_allocator) or_else ""
	full := filepath.join({tmp, "full"}, context.temp_allocator) or_else ""
	resumed := filepath.join({tmp, "resumed"}, context.temp_allocator) or_else ""
	os.make_directory(src)
	if !write_recordings(src) {
		check(false, "cannot write the generated recordings")
		return
	}
	lex, lok := text.parse_cmudict(DATA_TEST_LEXICON)
	check(lok, "test lexicon does not parse")
	defer text.lexicon_destroy(&lex)
	fe := text.Frontend{lexicon = &lex}

	cfg := data.PREPARE_DEFAULT
	cfg.shard_size = 2
	cfg.threads = 3
	r, ok := data.prepare_user_recordings(src, "tester", full, fe, cfg)
	check(ok && r.complete, "prepare failed")
	check(r.utterances == 7 && r.prepared == 5 && r.skipped_audio == 1 && r.skipped_text == 1, "report %v", r)
	check(r.shards == 4 && r.shards_reused == 0, "shards %d, reused %d", r.shards, r.shards_reused)

	// interrupted after one shard, then resumed: the same files
	cfg.stop_after = 1
	r1, ok1 := data.prepare_user_recordings(src, "tester", resumed, fe, cfg)
	check(ok1 && !r1.complete, "the stopped run should report incomplete")
	check(!os.exists(filepath.join({resumed, "manifest.tsv"}, context.temp_allocator) or_else ""), "a stopped run wrote the manifest")
	cfg.stop_after = 0
	cfg.threads = 1
	r2, ok2 := data.prepare_user_recordings(src, "tester", resumed, fe, cfg)
	check(ok2 && r2.complete && r2.shards_reused == 1, "resume: ok %v, reused %d", ok2, r2.shards_reused)
	for name in ([]string{"manifest.tsv", "shard_00000.bin", "shard_00001.bin", "shard_00002.bin", "shard_00003.bin"}) {
		a, ea := os.read_entire_file(filepath.join({full, name}, context.temp_allocator) or_else "", context.temp_allocator)
		b, eb := os.read_entire_file(filepath.join({resumed, name}, context.temp_allocator) or_else "", context.temp_allocator)
		check(ea == nil && eb == nil && slice.equal(a, b), "%s differs between the full and the resumed run", name)
	}
	// other settings in the same folder are refused
	cfg.features.trim.top_db = 30
	_, ok3 := data.prepare_user_recordings(src, "tester", resumed, fe, cfg)
	check(!ok3, "a preparation with other settings was accepted")
	cfg.features = data.FEATURES_24K

	ds, dok := data.dataset_open(full)
	check(dok, "dataset_open failed")
	if !dok {
		return
	}
	defer data.dataset_close(&ds)
	check(len(ds.utterances) == 5 && len(ds.speakers) == 1 && ds.speakers[0] == "tester", "dataset: %d utterances, speakers %v", len(ds.utterances), ds.speakers)
	check(ds.skipped[.Audio] == 1 && ds.skipped[.Text] == 1, "skipped %v", ds.skipped)

	// the store equals the features computed again
	for u, i in ds.utterances {
		f, fok := data.read_features(&ds, i)
		check(fok, "%s: read_features failed", u.id)
		if !fok {
			continue
		}
		defer data.features_destroy(&f)
		path := filepath.join({src, u.audio}, context.temp_allocator) or_else ""
		a, err := audio.wav_read(path, context.temp_allocator)
		check(err == .None, "%s: cannot read", u.id)
		x, span, xok := data.feature_signal(a, data.FEATURES_24K, context.temp_allocator)
		check(xok && span.trim_start == u.trim_start && span.trim_end == u.trim_end && span.samples == u.samples, "%s: span %v, manifest %d..%d of %d", u.id, span, u.trim_start, u.trim_end, u.samples)
		check(u.trim_start > 0 && u.trim_end < u.samples, "%s: nothing trimmed (%d..%d of %d)", u.id, u.trim_start, u.trim_end, u.samples)
		mel := dsp.log_mel_spectrogram(x, dsp.MEL_24K, context.temp_allocator)
		s := dsp.stft(x, dsp.STFT_24K, context.temp_allocator)
		energy := dsp.frame_energy(s, context.temp_allocator)
		pitch, _ := dsp.pyin(x, dsp.F0_24K, allocator = context.temp_allocator)
		same := mel.frames == f.frames && len(pitch.f0) == f.frames
		for v, j in mel.data {
			same &&= f.mel[j] == f32(v)
		}
		voiced := 0
		for t in 0 ..< min(f.frames, len(pitch.f0)) {
			same &&= f.energy[t] == f32(energy[t])
			same &&= f.f0[t] == (pitch.voiced[t] ? f32(pitch.f0[t]) : 0)
			voiced += pitch.voiced[t] ? 1 : 0
		}
		check(same, "%s: stored features differ from log_mel_spectrogram/frame_energy/pyin", u.id)
		check(voiced > f.frames / 2 && voiced == u.voiced, "%s: %d of %d frames voiced, manifest %d", u.id, voiced, f.frames, u.voiced)
		transcript := ""
		for g in GEN_RECORDINGS {
			if g.name == u.id {
				transcript = g.text
			}
		}
		r, _ := text.text_to_symbols(fe, transcript, context.temp_allocator)
		same_sym := len(r.symbols) == len(f.symbols)
		for v, j in r.symbols {
			same_sym &&= j < len(f.symbols) && int(f.symbols[j]) == v
		}
		check(same_sym && u.text == r.text, "%s: symbols or text differ from text_to_symbols", u.id)
	}

	total_frames, total_voiced := 0, 0
	for u in ds.utterances {
		total_frames += u.frames
		total_voiced += u.voiced
	}
	// batches: every utterance once, masks exactly on the real frames
	all := make([]int, len(ds.utterances), context.temp_allocator)
	for &v, i in all {
		v = i
	}
	bcfg := data.BATCH_DEFAULT
	bcfg.max_frames = 400
	bcfg.max_size = 2
	bcfg.bucket = 2
	plan := data.epoch_batches(&ds, all, bcfg, 0)
	defer data.batch_plan_destroy(&plan)
	plan_again := data.epoch_batches(&ds, all, bcfg, 0)
	defer data.batch_plan_destroy(&plan_again)
	check(slice.equal(plan.order, plan_again.order) && slice.equal(plan.starts, plan_again.starts), "the same epoch gives other batches")
	sorted := slice.clone(plan.order, context.temp_allocator)
	slice.sort(sorted)
	check(slice.equal(sorted, all), "epoch covers %v, want each utterance once", plan.order)
	for b in 0 ..< data.batch_count(plan) {
		idx := data.batch_indices(plan, b)
		longest := 0
		for i in idx {
			longest = max(longest, ds.utterances[i].frames)
		}
		check(len(idx) <= bcfg.max_size && (len(idx) == 1 || len(idx) * longest <= bcfg.max_frames), "batch %d: %d utterances, longest %d", b, len(idx), longest)
		batch, bok := data.batch_load(&ds, idx)
		check(bok, "batch_load failed")
		if !bok {
			continue
		}
		defer data.batch_destroy(&batch)
		check_batch(&ds, &batch)
	}
	fmt.printfln(
		"    %d of %d prepared (%d too short, %d with an unknown word), %d frames (%d voiced) equal to the S2 features; resumed run identical; %d batches checked",
		r.prepared,
		r.utterances,
		r.skipped_audio,
		r.skipped_text,
		total_frames,
		total_voiced,
		data.batch_count(plan),
	)
}

// The masks of a batch cover exactly the real frames and symbols, the values
// there equal the stored features, and the padding is zero.
check_batch :: proc(ds: ^data.Dataset, b: ^data.Batch) {
	T, S, M := b.frames, b.n_symbols, b.n_mels
	mask_sum, frame_sum := 0, 0
	for i, k in b.utterances {
		f, ok := data.read_features(ds, i, context.temp_allocator)
		if !ok {
			check(false, "read_features failed")
			return
		}
		frame_sum += f.frames
		check(b.frame_lengths[k] == f.frames && b.symbol_lengths[k] == len(f.symbols), "lengths of row %d", k)
		good := true
		for t in 0 ..< T {
			real := t < f.frames
			good &&= b.frame_mask[k * T + t] == (real ? 1 : 0)
			mask_sum += int(b.frame_mask[k * T + t])
			good &&= b.f0[k * T + t] == (real ? f.f0[t] : 0) && b.energy[k * T + t] == (real ? f.energy[t] : 0)
			for m in 0 ..< M {
				good &&= b.mel[(k * T + t) * M + m] == (real ? f.mel[t * M + m] : 0)
			}
		}
		for j in 0 ..< S {
			real := j < len(f.symbols)
			good &&= b.symbol_mask[k * S + j] == (real ? 1 : 0)
			good &&= b.symbols[k * S + j] == (real ? i32(f.symbols[j]) : text.SYMBOL_PAD)
		}
		check(good, "batch row %d (utterance %d): masks, values or padding wrong", k, i)
	}
	check(mask_sum == frame_sum, "frame mask sums to %d, real frames %d", mask_sum, frame_sum)
}

// Splits by utterance and by speaker, and epoch plans, on a manifest made up
// in memory (only names and lengths matter here).
data_split_test :: proc() {
	fmt.println("data_split_test: utterance and speaker splits, length-bucketed epochs")
	ds: data.Dataset
	ds.utterances = make([dynamic]data.Utterance, context.temp_allocator)
	for s in 0 ..< 40 {
		for k in 0 ..< 50 {
			append(&ds.utterances, data.Utterance{id = fmt.tprintf("s%02d_%03d", s, k), speaker = fmt.tprintf("s%02d", s), speaker_index = s, frames = 50 + (s * 37 + k * 91) % 700})
		}
	}
	n := len(ds.utterances)
	tr, va := data.dataset_split(&ds, .By_Utterance, 5, context.temp_allocator)
	check(len(tr) + len(va) == n && len(va) > n / 40 && len(va) < n / 10, "utterance split: %d validation of %d", len(va), n)
	tr2, va2 := data.dataset_split(&ds, .By_Speaker, 10, context.temp_allocator)
	in_val := make([]bool, 40, context.temp_allocator)
	for i in va2 {
		in_val[ds.utterances[i].speaker_index] = true
	}
	disjoint := true
	for i in tr2 {
		disjoint &&= !in_val[ds.utterances[i].speaker_index]
	}
	check(disjoint && len(va2) > 0 && len(va2) % 50 == 0, "speaker split: %d validation utterances, disjoint %v", len(va2), disjoint)

	cfg := data.BATCH_DEFAULT
	cfg.max_frames = 4000
	cfg.max_size = 16
	cfg.bucket = 8
	cfg.max_utt_frames = 700
	cfg.min_frames = 60
	p0 := data.epoch_batches(&ds, tr[:], cfg, 0, context.temp_allocator)
	p1 := data.epoch_batches(&ds, tr[:], cfg, 1, context.temp_allocator)
	kept := 0
	for i in tr {
		f := ds.utterances[i].frames
		kept += f >= 60 && f <= 700 ? 1 : 0
	}
	check(len(p0.order) == kept && len(p1.order) == kept, "epochs keep %d and %d of %d utterances", len(p0.order), len(p1.order), kept)
	check(!slice.equal(p0.order, p1.order), "two epochs give the same order")
	padded, real := 0, 0
	for b in 0 ..< data.batch_count(p0) {
		idx := data.batch_indices(p0, b)
		longest := 0
		for i in idx {
			longest = max(longest, ds.utterances[i].frames)
			real += ds.utterances[i].frames
		}
		padded += len(idx) * longest
		check(len(idx) <= cfg.max_size && len(idx) * longest <= cfg.max_frames, "batch %d: %d x %d frames", b, len(idx), longest)
	}
	// bucketing keeps padding low: less than 10 % of the padded frames
	pad_share := 100 * f64(padded - real) / f64(max(padded, 1))
	check(padded > 0 && pad_share < 10, "padding is %.1f %% of the batch frames", pad_share)
	fmt.printfln("    utterance split %d/%d, speaker split %d/%d (disjoint); epoch of %d batches, %.1f %% padding", len(tr), len(va), len(tr2), len(va2), data.batch_count(p0), pad_share)
}

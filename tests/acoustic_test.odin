package main

import nn "../wotan/wotan/nn"
import t "../wotan/wotan/tensor"
import acoustic "../skald/acoustic"
import data "../skald/data"
import text "../skald/text"
import train "../skald/train"
import common "common"
import "core:fmt"
import "core:math"
import "core:math/rand"
import "core:os"
import "core:path/filepath"

// Reference values: tests/common/acoustic_parity.odin.

// The alignment prior against the reference (which matches scipy's
// beta-binomial), and MAS against the reference durations (which equal a
// brute-force search) on random log scores.
acoustic_align_test :: proc() {
	fmt.println("acoustic_align_test: alignment prior and monotonic alignment search against the reference")
	prior := acoustic.alignment_log_prior(12, 5, allocator = context.temp_allocator)
	worst := 0.0
	for v, i in prior {worst = max(worst, abs(v - common.REF_PRIOR_12_5[i]))}
	check(worst < 1e-12, "prior differs by %.2e", worst)
	shapes := [5][2]int{{6, 3}, {8, 4}, {9, 5}, {7, 7}, {10, 2}}
	at, dat := 0, 0
	same := true
	for sh in shapes {
		T, S := sh[0], sh[1]
		dur := acoustic.monotonic_alignment(common.REF_MAS_SCORES[at:at + T * S], T, S, context.temp_allocator)
		for d, j in dur {same &&= d == common.REF_MAS_DURATIONS[dat + j]}
		at += T * S
		dat += S
	}
	check(same, "MAS durations differ from the reference")
	fmt.printfln("    prior within %.1e of the reference; MAS equal on %d cases", worst, len(shapes))
}

// The acoustic model against a PyTorch copy with the same weights: the MAS
// durations, every loss term, every gradient, and 40 Adam steps.
acoustic_parity_test :: proc() {
	fmt.println("acoustic_parity_test: acoustic model against PyTorch (losses, durations, gradients, 40 Adam steps)")
	acoustic_parity_check(false, common.REF_ACOUSTIC_DURATIONS[:], common.REF_ACOUSTIC_LOSSES[:], common.REF_ACOUSTIC_GRADS[:], common.REF_ACOUSTIC_TRAIN[:])
}

// The multi-speaker model (speaker projection and conditional layer norms)
// against `acoustic_ref.py --speakers`.
acoustic_speaker_parity_test :: proc() {
	fmt.println("acoustic_speaker_parity_test: multi-speaker acoustic model against PyTorch (losses, durations, gradients, 40 Adam steps)")
	acoustic_parity_check(true, common.REF_ACOUSTIC_SPK_DURATIONS[:], common.REF_ACOUSTIC_SPK_LOSSES[:], common.REF_ACOUSTIC_SPK_GRADS[:], common.REF_ACOUSTIC_SPK_TRAIN[:])
}

// Adaptation against `acoustic_ref.py --adapt`: in each mode the gradients
// of the trained parameters (the voice and the mode's layers) and 40 Adam
// steps over them, with every other parameter frozen and unchanged.
acoustic_adapt_parity_test :: proc() {
	fmt.println("acoustic_adapt_parity_test: adaptation (embedding, cln, decoder) against PyTorch (gradients, 40 Adam steps, frozen parameters unchanged)")
	Ref :: struct {
		mode:         acoustic.Adapt_Mode,
		grads, train: []f64,
	}
	refs := [3]Ref {
		{.Embedding, common.REF_ADAPT_EMBEDDING_GRADS[:], common.REF_ADAPT_EMBEDDING_TRAIN[:]},
		{.Cond_Norm, common.REF_ADAPT_CLN_GRADS[:], common.REF_ADAPT_CLN_TRAIN[:]},
		{.Decoder, common.REF_ADAPT_DECODER_GRADS[:], common.REF_ADAPT_DECODER_TRAIN[:]},
	}
	for ref in refs {
		r := common.acoustic_parity_adapt_run(ref.mode)
		defer delete(r.grads)
		name := acoustic.ADAPT_MODE_NAMES[ref.mode]
		check(len(r.grads) == len(ref.grads), "%s: %d gradient values, reference %d", name, len(r.grads), len(ref.grads))
		worst_grad := 0.0
		for i in 0 ..< min(len(r.grads), len(ref.grads)) {
			scale := i % 2 == 0 ? max(abs(ref.grads[i]) + math.sqrt(ref.grads[i + 1]), 1e-6) : max(ref.grads[i], 1e-12)
			d := abs(r.grads[i] - ref.grads[i]) / scale
			if d > 1e-9 {
				check(false, "%s: gradient value %d (trained parameter %d): %.15g, torch %.15g", name, i, i / 2, r.grads[i], ref.grads[i])
			}
			worst_grad = max(worst_grad, d)
		}
		worst_train := 0.0
		for v, i in r.train {worst_train = max(worst_train, abs(v - ref.train[i]) / abs(ref.train[i]))}
		check(worst_train < 1e-9, "%s: training losses differ by %.2e (relative)", name, worst_train)
		check(r.frozen_changed == 0, "%s: %d frozen parameters changed", name, r.frozen_changed)
		fmt.printfln(
			"    %s: %d trained parameters, gradients within %.1e, 40 training losses within %.1e (relative), %.4f -> %.4f; frozen unchanged",
			name,
			r.trained,
			worst_grad,
			worst_train,
			r.train[0],
			r.train[len(r.train) - 1],
		)
	}
}

@(private = "file")
acoustic_parity_check :: proc(speakers: bool, ref_dur: []int, ref_losses, ref_grads, ref_train: []f64) {
	m := common.acoustic_parity_model(speakers)
	defer acoustic.acoustic_model_free(&m)
	r := common.acoustic_parity_run(&m)
	defer delete(r.durations)
	defer delete(r.grads)
	same_dur := len(r.durations) == len(ref_dur)
	for d, i in r.durations {same_dur &&= i < len(ref_dur) && d == ref_dur[i]}
	check(same_dur, "durations %v, reference %v", r.durations, ref_dur)
	names := [8]string{"mel", "postnet", "duration", "pitch", "energy", "forward_sum", "bin", "total"}
	worst_loss := 0.0
	for v, i in r.losses {
		d := abs(v - ref_losses[i]) / max(abs(ref_losses[i]), 1e-300)
		check(d < 1e-12, "%s loss %.15g, torch %.15g", names[i], v, ref_losses[i])
		worst_loss = max(worst_loss, d)
	}
	check(len(r.grads) == len(ref_grads), "%d gradient sums, reference %d", len(r.grads), len(ref_grads))
	// each sum relative to the parameter's gradient norm (some sums cancel to
	// rounding level), each sum of squares relative to itself, with a floor:
	// the attention key biases have an exactly zero gradient (a constant added
	// to every key leaves the softmax unchanged), so theirs is rounding noise
	worst_grad := 0.0
	for i in 0 ..< min(len(r.grads), len(ref_grads)) {
		scale := i % 2 == 0 ? max(abs(ref_grads[i]) + math.sqrt(ref_grads[i + 1]), 1e-6) : max(ref_grads[i], 1e-12)
		d := abs(r.grads[i] - ref_grads[i]) / scale
		if d > 1e-9 {
			check(false, "gradient value %d (parameter %d): %.15g, torch %.15g", i, i / 2, r.grads[i], ref_grads[i])
		}
		worst_grad = max(worst_grad, d)
	}
	worst_train := 0.0
	for v, i in r.train {
		worst_train = max(worst_train, abs(v - ref_train[i]) / abs(ref_train[i]))
	}
	check(worst_train < 1e-9, "training losses differ by %.2e (relative)", worst_train)
	fmt.printfln(
		"    %d parameters; durations equal; losses within %.1e, gradients within %.1e, 40 training losses within %.1e (relative); %.4f -> %.4f",
		len(r.grads) / 2,
		worst_loss,
		worst_grad,
		worst_train,
		r.train[0],
		r.train[len(r.train) - 1],
	)
}

// Training resumed from a checkpoint repeats the uninterrupted run: a small
// model (with dropout) trained 6 steps on the generated recordings of
// data_test.odin, against 3 steps, a checkpoint, and 3 more after loading it.
// Once without speakers, once as a multi-speaker model with speaker
// embeddings from a file beside the dataset (one utterance left without an
// embedding, so training leaves it out).
acoustic_resume_test :: proc() {
	fmt.println("acoustic_resume_test: acoustic training resumed from a checkpoint repeats the uninterrupted run (single and multi-speaker)")
	tmp, terr := os.make_directory_temp("", "skald_acoustic_test_*", context.allocator)
	if terr != nil {
		check(false, "cannot create a temporary folder")
		return
	}
	defer {
		os.remove_all(tmp)
		delete(tmp)
	}
	src := filepath.join({tmp, "src"}, context.temp_allocator) or_else ""
	prep := filepath.join({tmp, "prep"}, context.temp_allocator) or_else ""
	os.make_directory(src)
	if !write_recordings(src) {
		check(false, "cannot write the generated recordings")
		return
	}
	lex, _ := text.parse_cmudict(DATA_TEST_LEXICON)
	defer text.lexicon_destroy(&lex)
	_, pok := data.prepare_user_recordings(src, "tester", prep, text.Frontend{lexicon = &lex})
	ds, dok := data.dataset_open(prep)
	check(pok && dok, "preparing the generated recordings failed")
	if !dok {return}
	defer data.dataset_close(&ds)

	cfg := common.ACOUSTIC_TINY
	cfg.n_mels = 100
	cfg.dropout, cfg.pred_dropout, cfg.postnet_dropout = 0.1, 0.1, 0.1
	tcfg := acoustic.ACOUSTIC_TRAIN_DEFAULT
	tcfg.steps = 6
	tcfg.checkpoint_every = 3
	tcfg.max_frames = 400
	tcfg.max_size = 2
	tcfg.bin_start, tcfg.bin_ramp = 2, 2
	tcfg.log_every = 1000
	prev := t.set_dropout_masks(.Counter)
	defer t.set_dropout_masks(prev)

	run :: proc(cfg: acoustic.Acoustic_Config, tcfg: acoustic.Train_Config, ds: ^data.Dataset, dir: string, resume_from: string, st: acoustic.Speaker_Table) -> [dynamic]f64 {
		opt := nn.adam_new(1e-3, 0.9, 0.98, 1e-9)
		defer nn.adam_free(&opt)
		m: acoustic.Acoustic_Model
		start := 0
		if resume_from != "" {
			ok: bool
			m, start, ok = acoustic.acoustic_load(resume_from, &opt)
			check(ok && start == 3, "loading the checkpoint: ok %v, step %d", ok, start)
		} else {
			rand.reset(tcfg.seed)
			m = acoustic.acoustic_model_new(cfg)
			m.f0_mean, m.f0_std, m.energy_mean, m.energy_std = 150, 30, 20, 10
			ps := acoustic.acoustic_parameters(&m, context.temp_allocator)
			for p in ps {nn.adam_add_param(&opt, p)}
		}
		defer acoustic.acoustic_model_free(&m)
		log, _ := train.run_log_open(dir, acoustic.ACOUSTIC_LOG_COLUMNS, quiet = true)
		defer train.run_log_close(&log)
		_, ok := acoustic.acoustic_train(&m, &opt, ds, tcfg, &log, dir, start, st)
		check(ok, "acoustic_train failed in %s", dir)
		out := make([dynamic]f64)
		ps := acoustic.acoustic_parameters(&m, context.temp_allocator)
		for p in ps {append(&out, ..p.data.data)}
		return out
	}

	// the embeddings file: every utterance but the last, 4 values each
	SPK_DIM :: 4
	ids := make([dynamic]string, context.temp_allocator)
	values := make([dynamic]f32, context.temp_allocator)
	for u, i in ds.utterances[:len(ds.utterances) - 1] {
		append(&ids, u.id)
		for j in 0 ..< SPK_DIM {append(&values, f32(0.5 * math.cos(0.7 * f64(j) + 1.1 * f64(i))))}
	}
	emb_path := data.embeddings_path(prep, context.temp_allocator)
	wok := data.embeddings_write(emb_path, "skald-embeddings 1 dim=4 model=test", SPK_DIM, ids[:], values[:])
	emb, rok := data.embeddings_read(emb_path)
	same_file := wok && rok && emb.dim == SPK_DIM && emb.note == "skald-embeddings 1 dim=4 model=test" && len(emb.ids) == len(ids)
	if same_file {
		for id, i in ids {same_file &&= emb.ids[i] == id && emb.index[id] == i}
		for v, i in values {same_file &&= emb.values[i] == v}
	}
	check(same_file, "the embeddings file does not read back as written (write %v, read %v)", wok, rok)
	if !rok {return}
	defer data.embeddings_destroy(&emb)
	st := acoustic.speaker_table_make(&emb, &ds)
	defer acoustic.speaker_table_destroy(&st)
	tr, va := acoustic.acoustic_split(&ds, tcfg, context.temp_allocator, st.rows)
	all_tr, all_va := acoustic.acoustic_split(&ds, tcfg, context.temp_allocator)
	check(len(tr) + len(va) == len(all_tr) + len(all_va) - 1 && st.rows[len(ds.utterances) - 1] == -1, "the utterance without an embedding is not left out")

	for multi in ([]bool{false, true}) {
		mcfg := cfg
		table: acoustic.Speaker_Table
		if multi {
			mcfg.speaker_dim = SPK_DIM
			table = st
		}
		name := multi ? "multi" : "single"
		full_dir := filepath.join({tmp, name, "full"}, context.temp_allocator) or_else ""
		half_dir := filepath.join({tmp, name, "half"}, context.temp_allocator) or_else ""
		full := run(mcfg, tcfg, &ds, full_dir, "", table)
		defer delete(full)
		half_cfg := tcfg
		half_cfg.steps = 3
		first := run(mcfg, half_cfg, &ds, half_dir, "", table)
		delete(first)
		resumed := run(mcfg, tcfg, &ds, half_dir, filepath.join({half_dir, "checkpoint.bin"}, context.temp_allocator) or_else "", table)
		defer delete(resumed)
		differ := len(full) != len(resumed) ? -1 : 0
		if differ == 0 {
			for v, i in full {differ += v != resumed[i] ? 1 : 0}
		}
		check(differ == 0, "%s-speaker: %d of %d parameter values differ between the uninterrupted and the resumed run", name, differ, len(full))
		fmt.printfln("    %s-speaker: %d utterances, 6 steps with a checkpoint at step 3: resumed run identical (%d of %d parameter values differ)", name, multi ? len(tr) + len(va) : len(all_tr) + len(all_va), differ, len(full))
	}
	fmt.println("    embeddings file read back as written; the utterance without an embedding is left out")
}

// A multi-speaker model started from a single-speaker model (acoustic_init_from)
// computes what that model computes, for any speaker embedding: the speaker
// layers start neutral. A model of another size is refused.
acoustic_warm_start_test :: proc() {
	fmt.println("acoustic_warm_start_test: a multi-speaker model started from a single-speaker model computes the same")
	tmp, terr := os.make_directory_temp("", "skald_acoustic_test_*", context.allocator)
	if terr != nil {
		check(false, "cannot create a temporary folder")
		return
	}
	defer {
		os.remove_all(tmp)
		delete(tmp)
	}
	single := common.acoustic_parity_model()
	defer acoustic.acoustic_model_free(&single)
	path := filepath.join({tmp, "single.bin"}, context.temp_allocator) or_else ""
	check(acoustic.acoustic_save(&single, path), "cannot save the single-speaker model")

	cfg := common.ACOUSTIC_TINY
	cfg.speaker_dim = common.ACOUSTIC_PARITY_SPEAKER_DIM
	rand.reset(7)
	multi := acoustic.acoustic_model_new(cfg)
	defer acoustic.acoustic_model_free(&multi)
	multi.f0_mean, multi.f0_std, multi.energy_mean, multi.energy_std = single.f0_mean, single.f0_std, single.energy_mean, single.energy_std
	check(acoustic.acoustic_init_from(&multi, path), "acoustic_init_from failed")

	losses :: proc(m: ^acoustic.Acoustic_Model, speakers: []f64) -> (out: [8]f64) {
		db := common.acoustic_parity_batch(context.temp_allocator)
		ab := acoustic.acoustic_batch_make(&db, m.cfg, false, speakers)
		defer acoustic.acoustic_batch_free(&ab)
		scope: t.Graph_Scope
		defer t.graph_scope_destroy(&scope)
		t.graph_begin(&scope, no_grad = true)
		L := acoustic.acoustic_forward(m, &ab, common.ACOUSTIC_PARITY_WEIGHTS, false, &scope, context.temp_allocator)
		terms := [8]^t.Tensor{L.mel, L.postnet, L.duration, L.pitch, L.energy, L.forward_sum, L.bin, L.total}
		for x, i in terms {out[i] = t.tensor_item(x)}
		t.graph_end(&scope)
		return
	}
	want := losses(&single, nil)
	got := losses(&multi, common.acoustic_parity_speakers(context.temp_allocator))
	worst := 0.0
	for v, i in want {worst = max(worst, abs(got[i] - v))}
	check(worst == 0, "the warm-started model's losses differ by %.2e", worst)

	syms := []int{8, 20, 1, 31, 45}
	a, aok := acoustic.synthesize(&single, syms, allocator = context.temp_allocator)
	b, bok := acoustic.synthesize(&multi, syms, speaker = []f64{0.3, -0.8, 0.5}, allocator = context.temp_allocator)
	_, nok := acoustic.synthesize(&multi, syms, allocator = context.temp_allocator)
	same := aok && bok && len(a.mel.data) == len(b.mel.data)
	if same {for v, i in a.mel.data {same &&= v == b.mel.data[i]}}
	check(same, "the warm-started model synthesises differently")
	check(!nok, "a multi-speaker model synthesised without a speaker embedding")

	other := common.ACOUSTIC_TINY
	other.d_ff, other.speaker_dim = 32, 3
	wrong := acoustic.acoustic_model_new(other)
	defer acoustic.acoustic_model_free(&wrong)
	check(!acoustic.acoustic_init_from(&wrong, path), "a model of another size was started from the file")
	fmt.printfln("    losses equal (largest difference %.1e), synthesis equal, other sizes refused", worst)
}

// An adapted model (with a voice) computes what the multi-speaker model
// computes with the voice as every utterance's speaker embedding, synthesises
// in its voice without one, and its file round trip is exact (voice
// included); a model file without a voice loads without one.
acoustic_voice_file_test :: proc() {
	fmt.println("acoustic_voice_file_test: an adapted model speaks in its voice, and its file keeps it")
	tmp, terr := os.make_directory_temp("", "skald_acoustic_test_*", context.allocator)
	if terr != nil {
		check(false, "cannot create a temporary folder")
		return
	}
	defer {
		os.remove_all(tmp)
		delete(tmp)
	}
	base := common.acoustic_parity_model(true)
	defer acoustic.acoustic_model_free(&base)
	voice := common.acoustic_parity_voice(context.temp_allocator)
	adapted := common.acoustic_parity_model(true)
	defer acoustic.acoustic_model_free(&adapted)
	check(acoustic.acoustic_set_voice(&adapted, voice), "acoustic_set_voice failed")
	check(!acoustic.acoustic_set_voice(&adapted, voice[:2]), "a voice of the wrong length was accepted")

	losses :: proc(m: ^acoustic.Acoustic_Model, speakers: []f64) -> (out: [8]f64) {
		db := common.acoustic_parity_batch(context.temp_allocator)
		ab := acoustic.acoustic_batch_make(&db, m.cfg, false, speakers)
		defer acoustic.acoustic_batch_free(&ab)
		scope: t.Graph_Scope
		defer t.graph_scope_destroy(&scope)
		t.graph_begin(&scope, no_grad = true)
		L := acoustic.acoustic_forward(m, &ab, common.ACOUSTIC_PARITY_WEIGHTS, false, &scope, context.temp_allocator)
		terms := [8]^t.Tensor{L.mel, L.postnet, L.duration, L.pitch, L.energy, L.forward_sum, L.bin, L.total}
		for x, i in terms {out[i] = t.tensor_item(x)}
		t.graph_end(&scope)
		return
	}
	both := make([]f64, 2 * len(voice), context.temp_allocator)
	copy(both, voice)
	copy(both[len(voice):], voice)
	want := losses(&base, both)
	got := losses(&adapted, nil)
	worst := 0.0
	for v, i in want {worst = max(worst, abs(got[i] - v))}
	check(worst == 0, "the adapted model's losses differ from the base model with its voice by %.2e", worst)

	syms := []int{8, 20, 1, 31, 45}
	a, aok := acoustic.synthesize(&base, syms, speaker = voice, allocator = context.temp_allocator)
	b, bok := acoustic.synthesize(&adapted, syms, allocator = context.temp_allocator)
	same_syn := aok && bok && len(a.mel.data) == len(b.mel.data)
	if same_syn {for v, i in a.mel.data {same_syn &&= v == b.mel.data[i]}}
	check(same_syn, "the adapted model does not synthesise in its voice")

	path := filepath.join({tmp, "adapted.bin"}, context.temp_allocator) or_else ""
	base_path := filepath.join({tmp, "base.bin"}, context.temp_allocator) or_else ""
	check(acoustic.acoustic_save(&adapted, path, nil, 42), "cannot save the adapted model")
	check(acoustic.acoustic_save(&base, base_path), "cannot save the base model")
	info, iok := acoustic.acoustic_file_info(path)
	binfo, bok2 := acoustic.acoustic_file_info(base_path)
	check(iok && info.voice && info.step == 42 && bok2 && !binfo.voice, "file info: adapted ok %v voice %v step %d; base ok %v voice %v", iok, info.voice, info.step, bok2, binfo.voice)
	loaded, _, lok := acoustic.acoustic_load(path)
	defer acoustic.acoustic_model_free(&loaded)
	loaded_base, _, lbok := acoustic.acoustic_load(base_path)
	defer acoustic.acoustic_model_free(&loaded_base)
	differ := -1
	if lok {
		pa := acoustic.acoustic_parameters(&adapted, context.temp_allocator)
		pl := acoustic.acoustic_parameters(&loaded, context.temp_allocator)
		differ = len(pa) == len(pl) ? 0 : -1
		if differ == 0 {
			for p, i in pa {for v, j in p.data.data {differ += v != pl[i].data.data[j] ? 1 : 0}}
		}
	}
	check(differ == 0, "the loaded adapted model differs (%d values; -1: not loaded or other parameter count)", differ)
	check(lbok && loaded_base.voice == nil, "the base model loaded with a voice")
	check(!acoustic.acoustic_init_from(&adapted, base_path), "an adapted model was warm-started")
	fmt.printfln("    losses equal to the base model with the voice (largest difference %.1e), synthesis equal, file round trip exact", worst)
}

// Adaptation on the generated recordings: the speaker split is disjoint and
// fills the requested minutes; two runs give identical parameters and saved
// models; frozen parameters stay unchanged; the saved model is the one with
// the lowest dev mel L1 and loads with its voice.
acoustic_adapt_test :: proc() {
	fmt.println("acoustic_adapt_test: adaptation on generated recordings is reproducible and trains only its parameters")
	tmp, terr := os.make_directory_temp("", "skald_acoustic_test_*", context.allocator)
	if terr != nil {
		check(false, "cannot create a temporary folder")
		return
	}
	defer {
		os.remove_all(tmp)
		delete(tmp)
	}
	src := filepath.join({tmp, "src"}, context.temp_allocator) or_else ""
	prep := filepath.join({tmp, "prep"}, context.temp_allocator) or_else ""
	os.make_directory(src)
	if !write_recordings(src) {
		check(false, "cannot write the generated recordings")
		return
	}
	lex, _ := text.parse_cmudict(DATA_TEST_LEXICON)
	defer text.lexicon_destroy(&lex)
	_, pok := data.prepare_user_recordings(src, "tester", prep, text.Frontend{lexicon = &lex})
	ds, dok := data.dataset_open(prep)
	check(pok && dok, "preparing the generated recordings failed")
	if !dok {return}
	defer data.dataset_close(&ds)

	tr, dev, test, sok := acoustic.adapt_split(&ds, "tester", 1, 1, 100, context.temp_allocator)
	check(sok && len(test) == 1 && len(dev) == 1 && len(tr) == len(ds.utterances) - 2, "split of %d utterances: ok %v, train %d, dev %d, test %d", len(ds.utterances), sok, len(tr), len(dev), len(test))
	seen := make(map[int]int, context.temp_allocator)
	for i in tr {seen[i] += 1}
	for i in dev {seen[i] += 1}
	for i in test {seen[i] += 1}
	disjoint := true
	for _, n in seen {disjoint &&= n == 1}
	check(disjoint, "the adaptation split overlaps")
	one, _, _, _ := acoustic.adapt_split(&ds, "tester", 1, 1, 0.001, context.temp_allocator)
	check(len(one) == 1 && len(tr) > 0 && one[0] == tr[0], "a split of 0.001 minutes should hold the first training utterance alone, holds %d", len(one))
	_, _, _, nok := acoustic.adapt_split(&ds, "nobody", 1, 1, 10, context.temp_allocator)
	check(!nok, "a split of a missing speaker succeeded")
	if !sok {return}

	cfg := common.ACOUSTIC_TINY
	cfg.n_mels = 100
	cfg.speaker_dim = 4
	cfg.dropout, cfg.pred_dropout, cfg.postnet_dropout = 0.1, 0.1, 0.1
	acfg := acoustic.adapt_default(.Cond_Norm)
	acfg.steps = 4
	acfg.eval_every = 2
	acfg.eval_synth = 1
	acfg.max_frames = 400
	acfg.max_size = 2
	acfg.warmup_steps = 1
	prev := t.set_dropout_masks(.Counter)
	defer t.set_dropout_masks(prev)

	Run :: struct {
		params, saved: [dynamic]f64,
		frozen_changed: int,
		result:         acoustic.Adapt_Result,
		saved_voice:    bool,
	}
	run :: proc(cfg: acoustic.Acoustic_Config, acfg: acoustic.Adapt_Config, ds: ^data.Dataset, tr, dev: []int, dir: string) -> (r: Run) {
		rand.reset(3)
		m := acoustic.acoustic_model_new(cfg)
		defer acoustic.acoustic_model_free(&m)
		m.f0_mean, m.f0_std, m.energy_mean, m.energy_std = 150, 30, 20, 10
		// speaker layers away from their neutral start, as after training
		for &c in m.cond {
			for &v, j in c.scale1.weights.data.data {v = 0.1 * math.sin(f64(j))}
		}
		check(acoustic.acoustic_set_voice(&m, []f64{0.5, -0.5, 0.5, 0.5}), "acoustic_set_voice failed")
		opt := nn.adam_new(acfg.learning_rate, 0.9, 0.98, 1e-9)
		defer nn.adam_free(&opt)
		check(acoustic.acoustic_adapt_setup(&m, &opt, acfg.mode), "acoustic_adapt_setup failed")
		ps := acoustic.acoustic_parameters(&m, context.temp_allocator)
		before := make([dynamic]f64, context.temp_allocator)
		for p in ps {append(&before, ..p.data.data)}
		os.make_directory(dir)
		log, _ := train.run_log_open(dir, acoustic.ADAPT_LOG_COLUMNS, quiet = true)
		defer train.run_log_close(&log)
		out := filepath.join({dir, "acoustic.bin"}, context.temp_allocator) or_else ""
		ok: bool
		r.result, ok = acoustic.acoustic_adapt(&m, &opt, ds, tr, dev, acfg, &log, dir, out)
		check(ok && r.result.steps == acfg.steps, "acoustic_adapt failed (ok %v, %d steps)", ok, r.result.steps)
		at := 0
		for p in ps {
			if !p.requires_grad {
				for v, j in p.data.data {
					if v != before[at + j] {
						r.frozen_changed += 1
						break
					}
				}
			}
			at += len(p.data.data)
			append(&r.params, ..p.data.data)
		}
		saved, _, sok := acoustic.acoustic_load(out)
		defer acoustic.acoustic_model_free(&saved)
		r.saved_voice = sok && saved.voice != nil
		if sok {
			for p in acoustic.acoustic_parameters(&saved, context.temp_allocator) {append(&r.saved, ..p.data.data)}
		}
		return
	}
	a := run(cfg, acfg, &ds, tr, dev, filepath.join({tmp, "a"}, context.temp_allocator) or_else "")
	defer delete(a.params)
	defer delete(a.saved)
	b := run(cfg, acfg, &ds, tr, dev, filepath.join({tmp, "b"}, context.temp_allocator) or_else "")
	defer delete(b.params)
	defer delete(b.saved)
	differ := len(a.params) == len(b.params) && len(a.saved) == len(b.saved) ? 0 : -1
	if differ == 0 {
		for v, i in a.params {differ += v != b.params[i] ? 1 : 0}
		for v, i in a.saved {differ += v != b.saved[i] ? 1 : 0}
	}
	check(differ == 0, "two adaptation runs differ in %d values (-1: in size)", differ)
	check(a.frozen_changed == 0, "%d frozen parameters changed", a.frozen_changed)
	check(a.saved_voice, "the saved adapted model does not load with its voice")
	r := a.result
	best_ok := r.best_dev_mel > 0 && r.best_dev_mel <= r.start_dev_mel && (r.best_step == 0 || r.best_step == 2 || r.best_step == 4)
	check(best_ok, "best dev mel %.4f at step %d, start %.4f", r.best_dev_mel, r.best_step, r.start_dev_mel)
	fmt.printfln("    split %d/%d/%d; 4 steps twice: identical (%d values differ); frozen unchanged; dev mel %.4f -> best %.4f at step %d", len(tr), len(dev), len(test), differ, r.start_dev_mel, r.best_dev_mel, r.best_step)
}

// Resetting the pitch predictor gives it new random weights (the same for
// the same seed) and clears its Adam state, and leaves every other parameter
// and its Adam state untouched.
acoustic_pitch_reset_test :: proc() {
	fmt.println("acoustic_pitch_reset_test: the pitch predictor reset touches only the pitch predictor")
	m := common.acoustic_parity_model()
	defer acoustic.acoustic_model_free(&m)
	opt := nn.adam_new(1e-3, 0.9, 0.98, 1e-9)
	defer nn.adam_free(&opt)
	ps := acoustic.acoustic_parameters(&m, context.temp_allocator)
	for p in ps {nn.adam_add_param(&opt, p)}
	// optimizer state as after some training
	for p, i in ps {
		for &v, j in opt.moment_1[i] {v = 0.01 * f64(j + 1)}
		for &v, j in opt.moment_2[i] {v = 0.001 * f64(j + i + 1)}
		opt.steps[i] = 7
	}
	pitch := make([dynamic]^t.Tensor, context.temp_allocator)
	acoustic.predictor_parameters(&pitch, &m.pitch)
	is_pitch :: proc(p: ^t.Tensor, pitch: []^t.Tensor) -> bool {
		for q in pitch {if q == p {return true}}
		return false
	}
	before := make([dynamic]f64, context.temp_allocator)
	for p in ps {append(&before, ..p.data.data)}

	rand.reset(11)
	ok := acoustic.acoustic_reset_pitch_predictor(&m, &opt)
	check(ok, "acoustic_reset_pitch_predictor failed")
	m2 := common.acoustic_parity_model()
	defer acoustic.acoustic_model_free(&m2)
	rand.reset(11)
	check(acoustic.acoustic_reset_pitch_predictor(&m2), "reset without an optimizer failed")
	expected := make([dynamic]^t.Tensor, context.temp_allocator)
	acoustic.predictor_parameters(&expected, &m2.pitch)

	same_new, other_changed, state_wrong, unchanged := true, 0, 0, 0
	for p, k in pitch {
		for v, j in p.data.data {same_new &&= v == expected[k].data.data[j]}
	}
	at := 0
	for p, i in ps {
		if is_pitch(p, pitch[:]) {
			// the parity model's closed-form values are neither random nor 0 or 1
			for v, j in p.data.data {unchanged += v == before[at + j] ? 1 : 0}
			for v in opt.moment_1[i] {state_wrong += v != 0 ? 1 : 0}
			for v in opt.moment_2[i] {state_wrong += v != 0 ? 1 : 0}
			state_wrong += opt.steps[i] != 0 ? 1 : 0
		} else {
			for v, j in p.data.data {other_changed += v != before[at + j] ? 1 : 0}
			for v, j in opt.moment_1[i] {state_wrong += v != 0.01 * f64(j + 1) ? 1 : 0}
			for v, j in opt.moment_2[i] {state_wrong += v != 0.001 * f64(j + i + 1) ? 1 : 0}
			state_wrong += opt.steps[i] != 7 ? 1 : 0
		}
		at += len(p.data.data)
	}
	check(same_new, "two resets with the same seed give different pitch predictors")
	check(unchanged == 0, "%d pitch predictor values kept their old value", unchanged)
	check(other_changed == 0, "%d values of other parameters changed", other_changed)
	check(state_wrong == 0, "%d Adam state values wrong after the reset", state_wrong)

	// an optimizer that does not hold the parameters is refused
	other := nn.adam_new(1e-3)
	defer nn.adam_free(&other)
	check(!acoustic.acoustic_reset_pitch_predictor(&m, &other), "reset accepted an optimizer without the model's parameters")
	fmt.printfln("    %d pitch predictor tensors renewed; other parameters and their Adam state unchanged", len(pitch))
}

// The pitch-fit forward pass (acoustic_fit_pitch) gives the same pitch loss
// as the full forward pass without dropout, and gradients only to the pitch
// predictor: the rest of the model stays frozen.
acoustic_pitch_fit_test :: proc() {
	fmt.println("acoustic_pitch_fit_test: the pitch-fit loss equals the pitch term and trains only the pitch predictor")
	m := common.acoustic_parity_model()
	defer acoustic.acoustic_model_free(&m)
	db := common.acoustic_parity_batch(context.temp_allocator)
	ab := acoustic.acoustic_batch_make(&db, m.cfg, false)
	defer acoustic.acoustic_batch_free(&ab)
	scope: t.Graph_Scope
	defer t.graph_scope_destroy(&scope)

	t.graph_begin(&scope, no_grad = true)
	full := t.tensor_item(acoustic.acoustic_forward(&m, &ab, common.ACOUSTIC_PARITY_WEIGHTS, false, &scope, context.temp_allocator).pitch)
	t.graph_end(&scope)

	ps := acoustic.acoustic_parameters(&m, context.temp_allocator)
	pitch := make([dynamic]^t.Tensor, context.temp_allocator)
	acoustic.predictor_parameters(&pitch, &m.pitch)
	opt := nn.adam_new(1e-3)
	defer nn.adam_free(&opt)
	for p in ps {nn.adam_add_param(&opt, p)}
	nn.adam_zero_grad(&opt)
	t.graph_begin(&scope)
	L := acoustic.pitch_fit_forward(&m, &ab, false, context.temp_allocator)
	fit := t.tensor_item(L)
	t.tensor_backward(L)
	t.graph_end(&scope)
	check(abs(fit - full) <= 1e-12 * abs(full), "pitch-fit loss %v, full forward pitch term %v", fit, full)

	pitch_grad, other_grad := 0.0, 0.0
	for p in ps {
		is_pitch := false
		for q in pitch {is_pitch ||= q == p}
		g := t.tensor_grad_values(p)
		s := 0.0
		for v in g {s += abs(v)}
		if is_pitch {pitch_grad += s} else {other_grad += s}
	}
	check(pitch_grad > 0, "the pitch predictor got no gradient")
	check(other_grad == 0, "other parameters got gradients (sum of |g| %v)", other_grad)
	fmt.printfln("    loss %.6f (full forward %.6f); pitch predictor |g| %.3g, other parameters |g| %v", fit, full, pitch_grad, other_grad)
}

// A freshly initialised base model's encoder output must depend on the
// symbols, not only on the positions. With symbol embeddings much weaker than
// the positional encoding the encoder learns from the positions alone, every
// predictor then gives the same value for every symbol, and synthesis from
// text is unintelligible. Measure: at each position, the spread of the
// encoder output over random symbol sequences relative to its size (0: the
// same vector for every sequence). wotan's default embeddings,
// Uniform(+-1/sqrt(d)), give 0.02; N(0, 1) embeddings give 0.42.
acoustic_encoder_symbols_test :: proc() {
	fmt.println("acoustic_encoder_symbols_test: a new model's encoder output depends on the symbols")
	rand.reset(1)
	m := acoustic.acoustic_model_new()
	defer acoustic.acoustic_model_free(&m)
	N :: 24 // sequences
	S :: 40 // symbols each
	d := m.cfg.d_model
	outs := make([][]f64, N, context.temp_allocator)
	ids := make([]f64, S, context.temp_allocator)
	ones := make([]f64, S, context.temp_allocator)
	for &v in ones {v = 1}
	scope: t.Graph_Scope
	for n in 0 ..< N {
		for &v in ids {v = f64(1 + rand.int_max(text.SYMBOL_COUNT - 1))}
		it := acoustic.konst_new(ids, {1, S, 1, 1}, 1, S)
		mt := acoustic.konst_new(ones, {1, S, 1, 1}, 1, S)
		t.graph_begin(&scope, no_grad = true)
		x := nn.positional_encoding_forward(&m.pos, nn.embedding_layer_forward(&m.embed, it))
		for &b in m.encoder {x = acoustic.fft_block_forward(&b, x, mt, 0, false)}
		outs[n] = make([]f64, S * d, context.temp_allocator)
		copy(outs[n], t.tensor_values(x))
		t.graph_end(&scope)
		t.tensor_free(it)
		t.tensor_free(mt)
	}
	dev, size := 0.0, 0.0
	for i in 0 ..< S * d {
		mean := 0.0
		for n in 0 ..< N {mean += outs[n][i]}
		mean /= N
		for n in 0 ..< N {
			dev += (outs[n][i] - mean) * (outs[n][i] - mean)
			size += outs[n][i] * outs[n][i]
		}
	}
	spread := math.sqrt(dev / size)
	check(spread > 0.3, "encoder output spread over symbol sequences %.3f, expected > 0.3", spread)
	fmt.printfln("    encoder output spread over %d random symbol sequences: %.3f of its size", N, spread)
}

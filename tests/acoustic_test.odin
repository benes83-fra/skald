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
	m := common.acoustic_parity_model()
	defer acoustic.acoustic_model_free(&m)
	r := common.acoustic_parity_run(&m)
	defer delete(r.durations)
	defer delete(r.grads)
	same_dur := len(r.durations) == len(common.REF_ACOUSTIC_DURATIONS)
	for d, i in r.durations {same_dur &&= i < len(common.REF_ACOUSTIC_DURATIONS) && d == common.REF_ACOUSTIC_DURATIONS[i]}
	check(same_dur, "durations %v, reference %v", r.durations, common.REF_ACOUSTIC_DURATIONS)
	names := [8]string{"mel", "postnet", "duration", "pitch", "energy", "forward_sum", "bin", "total"}
	worst_loss := 0.0
	for v, i in r.losses {
		d := abs(v - common.REF_ACOUSTIC_LOSSES[i]) / max(abs(common.REF_ACOUSTIC_LOSSES[i]), 1e-300)
		check(d < 1e-12, "%s loss %.15g, torch %.15g", names[i], v, common.REF_ACOUSTIC_LOSSES[i])
		worst_loss = max(worst_loss, d)
	}
	check(len(r.grads) == len(common.REF_ACOUSTIC_GRADS), "%d gradient sums, reference %d", len(r.grads), len(common.REF_ACOUSTIC_GRADS))
	// each sum relative to the parameter's gradient norm (some sums cancel to
	// rounding level), each sum of squares relative to itself, with a floor:
	// the attention key biases have an exactly zero gradient (a constant added
	// to every key leaves the softmax unchanged), so theirs is rounding noise
	worst_grad := 0.0
	for i in 0 ..< min(len(r.grads), len(common.REF_ACOUSTIC_GRADS)) {
		scale := i % 2 == 0 ? max(abs(common.REF_ACOUSTIC_GRADS[i]) + math.sqrt(common.REF_ACOUSTIC_GRADS[i + 1]), 1e-6) : max(common.REF_ACOUSTIC_GRADS[i], 1e-12)
		d := abs(r.grads[i] - common.REF_ACOUSTIC_GRADS[i]) / scale
		if d > 1e-9 {
			check(false, "gradient value %d (parameter %d): %.15g, torch %.15g", i, i / 2, r.grads[i], common.REF_ACOUSTIC_GRADS[i])
		}
		worst_grad = max(worst_grad, d)
	}
	worst_train := 0.0
	for v, i in r.train {
		worst_train = max(worst_train, abs(v - common.REF_ACOUSTIC_TRAIN[i]) / abs(common.REF_ACOUSTIC_TRAIN[i]))
	}
	check(worst_train < 1e-9, "training losses differ by %.2e (relative)", worst_train)
	fmt.printfln(
		"    durations equal; losses within %.1e, gradients within %.1e, 40 training losses within %.1e (relative); %.4f -> %.4f",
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
acoustic_resume_test :: proc() {
	fmt.println("acoustic_resume_test: acoustic training resumed from a checkpoint repeats the uninterrupted run")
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

	run :: proc(cfg: acoustic.Acoustic_Config, tcfg: acoustic.Train_Config, ds: ^data.Dataset, dir: string, resume_from: string) -> [dynamic]f64 {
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
		_, ok := acoustic.acoustic_train(&m, &opt, ds, tcfg, &log, dir, start)
		check(ok, "acoustic_train failed in %s", dir)
		out := make([dynamic]f64)
		ps := acoustic.acoustic_parameters(&m, context.temp_allocator)
		for p in ps {append(&out, ..p.data.data)}
		return out
	}
	full_dir := filepath.join({tmp, "full"}, context.temp_allocator) or_else ""
	half_dir := filepath.join({tmp, "half"}, context.temp_allocator) or_else ""
	full := run(cfg, tcfg, &ds, full_dir, "")
	defer delete(full)
	half_cfg := tcfg
	half_cfg.steps = 3
	first := run(cfg, half_cfg, &ds, half_dir, "")
	delete(first)
	resumed := run(cfg, tcfg, &ds, half_dir, filepath.join({half_dir, "checkpoint.bin"}, context.temp_allocator) or_else "")
	defer delete(resumed)
	differ := len(full) != len(resumed) ? -1 : 0
	if differ == 0 {
		for v, i in full {differ += v != resumed[i] ? 1 : 0}
	}
	check(differ == 0, "%d of %d parameter values differ between the uninterrupted and the resumed run", differ, len(full))
	fmt.printfln("    %d utterances, 6 steps with a checkpoint at step 3: resumed run identical (%d of %d parameter values differ)", len(ds.utterances), differ, len(full))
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

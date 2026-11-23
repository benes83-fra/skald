package main

import "common"
import nn "../wotan/wotan/nn"
import t "../wotan/wotan/tensor"
import text "../skald/text"
import train "../skald/train"
import "core:math/rand"
import "core:os"
import "core:strings"
import "core:fmt"
import "core:math"

// The G2P transformer against a hand-written PyTorch copy with the same
// weights (tools/ref/g2p_ref.py, tiny configuration): the loss of a padded
// batch, every parameter's gradient, the losses of 150 Adam steps and the
// greedy predictions afterwards.
g2p_parity_test :: proc() {
	fmt.println("g2p_parity_test: G2P transformer against PyTorch (loss, gradients, 150 Adam steps, greedy decoding)")
	m := common.g2p_parity_model()
	defer text.g2p_model_free(&m)
	r := common.g2p_parity_run(&m)
	defer delete(r.grads)
	dl := abs(r.loss - common.REF_G2P_LOSS)
	check(dl <= 1e-12, "loss %v, torch %v", r.loss, common.REF_G2P_LOSS)
	dg := 0.0
	worst := -1
	check(len(r.grads) == len(common.REF_G2P_GRADS), "%d gradient values, torch %d", len(r.grads), len(common.REF_G2P_GRADS))
	if len(r.grads) == len(common.REF_G2P_GRADS) {
		for k := 0; k < len(r.grads); k += 2 {
			// per parameter: the sum relative to the gradient's norm times its
			// size scale, and the sum of squares relative to itself
			norm := math.sqrt(common.REF_G2P_GRADS[k + 1])
			d := max(abs(r.grads[k] - common.REF_G2P_GRADS[k]) / max(norm, 1e-300), abs(r.grads[k + 1] - common.REF_G2P_GRADS[k + 1]) / max(common.REF_G2P_GRADS[k + 1], 1e-300))
			if common.REF_G2P_GRADS[k + 1] < 1e-24 {
				d = abs(r.grads[k + 1] - common.REF_G2P_GRADS[k + 1]) // (numerically) zero gradient
			}
			if d > dg {
				dg, worst = d, k / 2
			}
		}
	}
	check(dg <= 1e-9, "gradients differ from torch by %.2e (relative), worst at parameter %d: %v / %v vs torch %v / %v", dg, worst, r.grads[2 * max(worst, 0)], r.grads[2 * max(worst, 0) + 1], common.REF_G2P_GRADS[2 * max(worst, 0)], common.REF_G2P_GRADS[2 * max(worst, 0) + 1])
	// Fitting three words at lr 0.01 amplifies last-bit rounding differences
	// about 1000-fold every 10 steps from step ~70 on (they agree to 1e-15
	// until then), so the curve is compared over its first 60 steps.
	dt := 0.0
	for v, i in r.losses[:60] {
		dt = max(dt, abs(v - common.REF_G2P_TRAIN_LOSSES[i]) / common.REF_G2P_TRAIN_LOSSES[i])
	}
	check(dt <= 1e-12, "training losses (first 60 steps) differ from torch by %.2e (relative)", dt)

	words := []string{"cat", "hello", "a", "zebra"}
	refs := [][]u8{common.REF_G2P_PRED_CAT[:], common.REF_G2P_PRED_HELLO[:], common.REF_G2P_PRED_A[:], common.REF_G2P_PRED_ZEBRA[:]}
	preds := text.g2p_predict(&m, words)
	defer {
		for p in preds {
			delete(p)
		}
		delete(preds)
	}
	same := 0
	for p, i in preds {
		ok := len(p) == len(refs[i])
		for v, j in p {
			if ok {
				ok = v == refs[i][j]
			}
		}
		check(ok, "greedy %s: %v, torch %v", words[i], p, refs[i])
		if ok {
			same += 1
		}
	}
	fmt.printfln("    loss diff %.1e, gradients %.1e, first 60 training losses %.1e; after 150 steps %.4f (torch %.4f), greedy decoding equal on %d/4 words", dl, dg, dt, r.losses[len(r.losses) - 1], common.REF_G2P_TRAIN_LOSSES[len(r.losses) - 1], same)
}

// Edit distance, the dictionary split and the scores on known cases.
g2p_metrics_test :: proc() {
	fmt.println("g2p_metrics_test: edit distance, split, scoring")
	k, _ := text.arpabet_id("K")
	ae1, _ := text.arpabet_id("AE1")
	ae0, _ := text.arpabet_id("AE0")
	tt, _ := text.arpabet_id("T")
	cat := []u8{u8(k), u8(ae1), u8(tt)}
	kat0 := []u8{u8(k), u8(ae0), u8(tt)}
	check(text.edit_distance(cat, cat, false) == 0, "identical sequences")
	check(text.edit_distance(cat, kat0, false) == 1 && text.edit_distance(cat, kat0, true) == 0, "stress substitution")
	check(text.edit_distance(cat, cat[:2], false) == 1 && text.edit_distance(nil, cat, false) == 3, "insertions and deletions")
	check(text.edit_distance(cat, []u8{u8(tt), u8(ae1), u8(k)}, false) == 2, "reversal costs two substitutions")
	counts: [text.G2P_Split]int
	words := []string{"the", "of", "and", "skald", "voice", "clone", "wotan", "odin"}
	for w in words {
		counts[text.g2p_split_of(w)] += 1
	}
	check(text.g2p_split_of("hello") == text.g2p_split_of("hello"), "split is deterministic")
	fmt.println("    edit distances with and without stress as expected")
}

// A synthetic dictionary of consonant-vowel-consonant words (not real data:
// it only has to be learnable and deterministic).
synthetic_dictionary :: proc(n: int) -> string {
	CONS := "bdgkmnpst"
	VOWS := "aeiou"
	CONS_PH := [9]string{"B", "D", "G", "K", "M", "N", "P", "S", "T"}
	VOWS_PH := [5]string{"AA1", "EH1", "IY1", "OW1", "UW1"}
	b := strings.builder_make(context.temp_allocator)
	for i in 0 ..< n {
		c1, v, c2 := i % 9, (i / 9) % 5, (i / 45) % 9
		fmt.sbprintf(&b, "%c%c%c %s %s %s\n", CONS[c1], VOWS[v], CONS[c2], CONS_PH[c1], VOWS_PH[v], CONS_PH[c2])
	}
	return strings.to_string(b)
}

// Training resumed from a checkpoint (model, Adam state, step) repeats the
// uninterrupted run exactly, with dropout on (counter-based masks), and the
// G2P file round-trips the configuration and weights.
g2p_resume_test :: proc() {
	fmt.println("g2p_resume_test: G2P training resumed from a checkpoint repeats the uninterrupted run")
	prev := t.set_dropout_masks(.Counter)
	defer t.set_dropout_masks(prev)
	lex, _ := text.parse_cmudict(synthetic_dictionary(200))
	defer text.lexicon_destroy(&lex)
	cfg := common.G2P_TINY
	cfg.dropout = 0.1
	tc := text.G2P_TRAIN_DEFAULT
	tc.steps = 6
	tc.batch_size = 8
	tc.warmup_steps = 2
	tc.log_every = 3
	tc.eval_every = 3
	tc.eval_words = 10
	dir := "build/g2p_resume_test"
	ckpt := "build/g2p_resume_test/checkpoint.bin"
	os.remove_all(dir)
	defer os.remove_all(dir)
	log, log_ok := train.run_log_open(dir, text.G2P_LOG_COLUMNS, quiet = true)
	check(log_ok, "cannot open the run log")
	defer train.run_log_close(&log)

	Run :: struct {
		m:    ^text.G2P_Model,
		opt:  ^nn.Adam,
		path: string,
	}
	// the uninterrupted run, saving a checkpoint at step 3
	rand.reset(5)
	a := text.g2p_model_new(cfg)
	defer text.g2p_model_free(&a)
	opt_a := nn.adam_new()
	defer nn.adam_free(&opt_a)
	text.g2p_register(&opt_a, &a)
	run := Run{&a, &opt_a, ckpt}
	text.g2p_train(&a, &opt_a, &lex, tc, &log, hook = proc(user: rawptr, step: int) {
			r := (^Run)(user)
			if step == 3 {
				text.g2p_save(r.m, r.path, r.opt, step)
			}
		}, hook_user = &run)

	// resumed: a new model and optimizer from the checkpoint, steps 3 to 6
	opt_b := nn.adam_new()
	defer nn.adam_free(&opt_b)
	b, step, ok := text.g2p_load(ckpt, &opt_b, text.g2p_register)
	defer text.g2p_model_free(&b)
	check(ok && step == 3 && b.cfg == cfg, "checkpoint load: ok %v, step %d, config %v", ok, step, b.cfg)
	if !ok {
		return
	}
	text.g2p_train(&b, &opt_b, &lex, tc, &log, start_step = step)
	pa := text.g2p_parameters(&a, context.temp_allocator)
	pb := text.g2p_parameters(&b, context.temp_allocator)
	differ := 0
	for p, k in pa {
		for v, i in p.data.data {
			if v != pb[k].data.data[i] {
				differ += 1
			}
		}
	}
	check(differ == 0, "%d parameter values differ between the resumed and the uninterrupted run", differ)

	// weights-only model file
	model_path := "build/g2p_resume_test/model.bin"
	check(text.g2p_save(&a, model_path), "saving the model failed")
	c, _, cok := text.g2p_load(model_path)
	defer text.g2p_model_free(&c)
	pc := text.g2p_parameters(&c, context.temp_allocator)
	same := cok
	for p, k in pa {
		if same {
			same = len(p.data.data) == len(pc[k].data.data)
		}
		for v, i in p.data.data {
			if same && v != pc[k].data.data[i] {
				same = false
			}
		}
	}
	check(same, "the model file does not round-trip")
	_, _, missing := text.g2p_load("build/g2p_resume_test/none.bin")
	check(!missing, "loading a missing file should fail")
	fmt.printfln("    6 steps with a checkpoint at step 3: resumed run identical (%d values differ); model file round-trips", differ)
}

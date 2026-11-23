package text

import nn "../../wotan/wotan/nn"
import optim "../../wotan/wotan/optimize"
import t "../../wotan/wotan/tensor"
import train "../train"
import "core:math/rand"
import "core:mem/virtual"

// Which part of the dictionary a word belongs to. The split is by word (all
// pronunciations of a word stay together) and fixed: the FNV-1a hash of the
// lowercase word modulo 100 puts 5 % in Test, 2 % in Dev and the rest in Train.
G2P_Split :: enum u8 {
	Train,
	Dev,
	Test,
}

g2p_split_of :: proc(word: string) -> G2P_Split {
	h: u32 = 2166136261
	for c in transmute([]u8)word {
		h ~= u32(c)
		h *= 16777619
	}
	switch h % 100 {
	case 0 ..< 5:
		return .Test
	case 5 ..< 7:
		return .Dev
	}
	return .Train
}

// The lexicon's word indices (into lex.words) of one split.
g2p_split_words :: proc(lex: ^Lexicon, split: G2P_Split, allocator := context.allocator) -> [dynamic]int {
	out := make([dynamic]int, allocator)
	for w, i in lex.words {
		if g2p_split_of(w) == split && len(w) <= G2P_MAX_LEN {
			append(&out, i)
		}
	}
	return out
}

// Training examples: one per pronunciation of each training word, as
// indices into lex.prons, with the word index alongside.
G2P_Examples :: struct {
	word: [dynamic]int,
	pron: [dynamic]int,
}

g2p_examples :: proc(lex: ^Lexicon, split: G2P_Split, allocator := context.allocator) -> G2P_Examples {
	ex := G2P_Examples {
		word = make([dynamic]int, allocator),
		pron = make([dynamic]int, allocator),
	}
	words := g2p_split_words(lex, split, context.temp_allocator)
	defer delete(words)
	for wi in words {
		e := lex.entries[lex.words[wi]]
		for k in 0 ..< int(e.count) {
			p := int(e.first) + k
			if lex.prons[p].length <= G2P_MAX_LEN {
				append(&ex.word, wi)
				append(&ex.pron, p)
			}
		}
	}
	return ex
}

g2p_examples_free :: proc(ex: ^G2P_Examples) {
	delete(ex.word)
	delete(ex.pron)
}

// Phoneme and word error rates over a set of words, each against the
// closest of its reference pronunciations: PER = summed edit distance /
// summed reference length; WER = share of words that match no reference.
// The `_nostress` values compare base phonemes (stress digits removed).
G2P_Scores :: struct {
	words:                     int,
	per, wer:                  f64,
	per_nostress, wer_nostress: f64,
}

// Greedy predictions for the words of a split (all, or the first max_words
// in hash order), scored against the lexicon.
g2p_evaluate :: proc(m: ^G2P_Model, lex: ^Lexicon, split: G2P_Split, max_words := 0, batch_size := 256) -> G2P_Scores {
	words := g2p_split_words(lex, split)
	defer delete(words)
	n := max_words > 0 ? min(max_words, len(words)) : len(words)
	edits, ref_len, wrong := 0, 0, 0
	edits_ns, ref_len_ns, wrong_ns := 0, 0, 0
	batch := make([]string, batch_size)
	defer delete(batch)
	// per-batch temporaries live in a private arena, reset after each batch
	scratch: virtual.Arena
	_ = virtual.arena_init_growing(&scratch)
	defer virtual.arena_destroy(&scratch)
	context.temp_allocator = virtual.arena_allocator(&scratch)
	for start := 0; start < n; start += batch_size {
		count := min(batch_size, n - start)
		for i in 0 ..< count {
			batch[i] = lex.words[words[start + i]]
		}
		preds := g2p_predict(m, batch[:count], context.temp_allocator)
		defer {
			for p in preds {
				delete(p, context.temp_allocator)
			}
			delete(preds, context.temp_allocator)
		}
		for i in 0 ..< count {
			e := lex.entries[batch[i]]
			best, best_len := max(int), 0
			best_ns, best_len_ns := max(int), 0
			for k in 0 ..< int(e.count) {
				ref := lexicon_pron(lex, int(e.first) + k)
				d := edit_distance(preds[i], ref, false)
				if d < best {
					best, best_len = d, len(ref)
				}
				d_ns := edit_distance(preds[i], ref, true)
				if d_ns < best_ns {
					best_ns, best_len_ns = d_ns, len(ref)
				}
			}
			edits += best
			ref_len += best_len
			edits_ns += best_ns
			ref_len_ns += best_len_ns
			if best > 0 {
				wrong += 1
			}
			if best_ns > 0 {
				wrong_ns += 1
			}
		}
		virtual.arena_free_all(&scratch)
	}
	return G2P_Scores {
		words = n,
		per = f64(edits) / f64(max(ref_len, 1)),
		wer = f64(wrong) / f64(max(n, 1)),
		per_nostress = f64(edits_ns) / f64(max(ref_len_ns, 1)),
		wer_nostress = f64(wrong_ns) / f64(max(n, 1)),
	}
}

// Levenshtein distance between two ARPAbet sequences (unit costs), on base
// phonemes if `ignore_stress`.
edit_distance :: proc(a, b: []u8, ignore_stress: bool) -> int {
	prev := make([]int, len(b) + 1, context.temp_allocator)
	defer delete(prev, context.temp_allocator)
	cur := make([]int, len(b) + 1, context.temp_allocator)
	defer delete(cur, context.temp_allocator)
	for j in 0 ..= len(b) {
		prev[j] = j
	}
	for i in 1 ..= len(a) {
		cur[0] = i
		for j in 1 ..= len(b) {
			x, y := int(a[i - 1]), int(b[j - 1])
			same := ignore_stress ? arpabet_base(x) == arpabet_base(y) : x == y
			cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (same ? 0 : 1))
		}
		prev, cur = cur, prev
	}
	return prev[len(b)]
}

G2P_Train_Config :: struct {
	steps:        int,
	batch_size:   int,
	peak_lr:      f64,
	final_lr:     f64,
	warmup_steps: int,
	clip_norm:    f64,
	log_every:    int,
	eval_every:   int, // greedy decoding of `eval_words` dev words
	eval_words:   int,
	seed:         u64,
}

G2P_TRAIN_DEFAULT :: G2P_Train_Config {
	steps        = 30000,
	batch_size   = 256,
	peak_lr      = 5e-4,
	final_lr     = 1e-5,
	warmup_steps = 2000,
	clip_norm    = 1.0,
	log_every    = 100,
	eval_every   = 2000,
	eval_words   = 1000,
	seed         = 1,
}

// Columns of the training log (see train.Run_Log).
G2P_LOG_COLUMNS := []string{"step", "epoch", "loss", "lr", "grad_norm", "dev_per", "dev_wer", "seconds"}

// Called after each evaluation (and at the end) with the step reached, for
// example to write a checkpoint.
G2P_Step_Hook :: #type proc(user: rawptr, step: int)

// Trains the model on the Train split with Adam (registered by the caller,
// who also moves the parameters to the GPU if wanted), a warmup-cosine
// learning rate, gradient clipping and dropout. Steps run from `start_step`
// to cfg.steps; the batches of each epoch come from a shuffle seeded with
// cfg.seed and the epoch number, so a run resumed at any step sees the same
// batches, and the random generator (dropout) is reseeded from the step:
// with checkpoints (g2p_save with the optimizer) the resumed run is
// identical to an uninterrupted one. Every cfg.log_every steps a row goes to `log` (loss averaged over
// the interval); every cfg.eval_every steps and at the end the dev scores
// are added and `hook` (if any) runs. Returns the last dev scores.
g2p_train :: proc(
	m: ^G2P_Model,
	opt: ^nn.Adam,
	lex: ^Lexicon,
	cfg: G2P_Train_Config,
	log: ^train.Run_Log,
	start_step := 0,
	hook: G2P_Step_Hook = nil,
	hook_user: rawptr = nil,
) -> G2P_Scores {
	ex := g2p_examples(lex, .Train)
	defer g2p_examples_free(&ex)
	n_ex := len(ex.word)
	per_epoch := max(n_ex / cfg.batch_size, 1)
	schedule := optim.lr_cosine(cfg.peak_lr, total_steps = cfg.steps, final_lr = cfg.final_lr, warmup_steps = cfg.warmup_steps)

	order := make([]int, n_ex)
	defer delete(order)
	shuffled_epoch := -1
	words := make([]string, cfg.batch_size)
	defer delete(words)
	prons := make([][]u8, cfg.batch_size)
	defer delete(prons)

	scope: t.Graph_Scope
	defer t.graph_scope_destroy(&scope)
	// per-step temporaries live in a private arena, reset after each step
	scratch: virtual.Arena
	_ = virtual.arena_init_growing(&scratch)
	defer virtual.arena_destroy(&scratch)
	context.temp_allocator = virtual.arena_allocator(&scratch)
	loss_sum, loss_count, norm_sum := 0.0, 0, 0.0
	scores: G2P_Scores
	for step in start_step ..< cfg.steps {
		epoch := step / per_epoch
		if epoch != shuffled_epoch {
			for i in 0 ..< n_ex {
				order[i] = i
			}
			state := rand.create(cfg.seed * 1000003 + u64(epoch))
			gen := rand.default_random_generator(&state)
			rand.shuffle(order, gen)
			shuffled_epoch = epoch
		}
		first := (step % per_epoch) * cfg.batch_size
		for i in 0 ..< cfg.batch_size {
			k := order[(first + i) % n_ex]
			words[i] = lex.words[ex.word[k]]
			prons[i] = lexicon_pron(lex, ex.pron[k])
		}
		batch := g2p_batch_make(words, prons)
		// dropout draws from a generator reseeded every step, so a run
		// resumed from a checkpoint repeats the uninterrupted one exactly
		rand.reset(cfg.seed * 7919 + u64(step) + 1)

		t.graph_begin(&scope)
		nn.adam_zero_grad(opt)
		loss := g2p_loss(m, &batch, true)
		t.tensor_backward(loss)
		loss_sum += t.tensor_item(loss)
		t.graph_end(&scope)
		g2p_batch_free(&batch)

		norm_sum += nn.clip_grad_norm(opt, cfg.clip_norm)
		opt.learning_rate = optim.lr_schedule_at(schedule, step)
		nn.adam_step(opt)
		loss_count += 1

		last := step + 1 == cfg.steps
		evaluate := (step + 1) % cfg.eval_every == 0 || last
		if evaluate {
			scores = g2p_evaluate(m, lex, .Dev, cfg.eval_words)
		}
		if (step + 1) % cfg.log_every == 0 || evaluate {
			dev_per := evaluate ? scores.per : -1
			dev_wer := evaluate ? scores.wer : -1
			train.run_log_row(log, f64(step + 1), f64(step + 1) / f64(per_epoch), loss_sum / f64(loss_count), opt.learning_rate, norm_sum / f64(loss_count), dev_per, dev_wer, train.elapsed_seconds(log^))
			loss_sum, loss_count, norm_sum = 0, 0, 0
		}
		if evaluate && hook != nil {
			hook(hook_user, step + 1)
		}
		virtual.arena_free_all(&scratch)
	}
	return scores
}

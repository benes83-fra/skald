package speaker

import gpu "../../wotan/wotan/gpu"
import nn "../../wotan/wotan/nn"
import t "../../wotan/wotan/tensor"
import data "../data"
import dsp "../dsp"
import train "../train"
import "core:mem/virtual"
import "core:time"

Train_Config :: struct {
	steps:            int, // total steps
	speakers:         int, // N speakers per batch
	utterances:       int, // M utterances of each (a batch is N·M windows)
	learning_rate:    f64,
	log_every:        int,
	checkpoint_every: int,
	eval_every:       int,
	eval_utterances:  int, // per held-out speaker at each validation (0: all)
	augment:          Augment_Config, // of the training windows (zero: none)
	max_seconds:      f64, // > 0: stop (with a checkpoint) after this long
	stop_step:        int, // > 0: stop (with a checkpoint) at this step
	seed:             u64,
}

// Real-Time-Voice-Cloning's batches (64 speakers × 10 utterances, Adam 1e-4)
// for at most 300,000 steps, with augmentation; validation every 5,000 steps
// on up to 16 utterances of each held-out speaker.
SPEAKER_TRAIN_DEFAULT :: Train_Config {
	steps            = 300_000,
	speakers         = 64,
	utterances       = 10,
	learning_rate    = LEARNING_RATE,
	log_every        = 100,
	checkpoint_every = 1000,
	eval_every       = 5000,
	eval_utterances  = 16,
	augment          = AUGMENT_DEFAULT,
	seed             = 1,
}

// Mixed into the step's seed for the augmentation draws.
AUGMENT_STREAM :: 0xa5a5_5a5a_c3c3_3c3c

SPEAKER_LOG_COLUMNS := []string{"step", "loss", "grad_norm", "sim_w", "sim_b", "val_eer", "val_eer_session", "seconds"}

// The training speakers of one or more feature caches: every speaker with at
// least `utterances` utterances of at least one window, and those
// utterances.
Speaker_Pool :: struct {
	caches:   []^Cache,
	speakers: [dynamic]Pool_Speaker,
}

Pool_Speaker :: struct {
	cache:      int,
	utterances: [dynamic]int, // indices into the cache's utterances
}

speaker_pool_make :: proc(caches: []^Cache, frames, utterances: int) -> (p: Speaker_Pool) {
	p.caches = caches
	p.speakers = make([dynamic]Pool_Speaker)
	for c, ci in caches {
		for us in c.by_speaker {
			s := Pool_Speaker {
				cache      = ci,
				utterances = make([dynamic]int),
			}
			for u in us {
				if c.utterances[u].frames >= frames {append(&s.utterances, u)}
			}
			if len(s.utterances) >= utterances {
				append(&p.speakers, s)
			} else {
				delete(s.utterances)
			}
		}
	}
	return
}

speaker_pool_destroy :: proc(p: ^Speaker_Pool) {
	for s in p.speakers {delete(s.utterances)}
	delete(p.speakers)
	p^ = {}
}

// The windows of one training step, [N·M, frames, n_mels] (speaker-major):
// N distinct speakers, M distinct utterances of each, a random window of
// each, all drawn from `r`. With an augmenter, each window then goes through
// augment_window with the draws of `ar` (the windows are the same as
// without).
batch_load :: proc(p: ^Speaker_Pool, cfg: Encoder_Config, N, M: int, r: ^data.Split_Mix, on_device: bool, aug: ^Augmenter = nil, ar: ^data.Split_Mix = nil) -> (x: ^t.Tensor, ok: bool) {
	T, F := cfg.frames, cfg.n_mels
	picks := partial_shuffle(r, len(p.speakers), N)
	buf := make([]f32, N * M * T * F, context.temp_allocator)
	for si, i in picks {
		s := p.speakers[si]
		c := p.caches[s.cache]
		for uj, j in partial_shuffle(r, len(s.utterances), M) {
			u := s.utterances[uj]
			start := int(data.split_mix_next(r) % u64(c.utterances[u].frames - T + 1))
			dst := buf[((i * M + j) * T) * F:][:T * F]
			if aug == nil {
				cache_read(c, u, start, dst) or_return
				continue
			}
			ctx := min(start, AUGMENT_CONTEXT)
			w := make([]f32, (ctx + T) * F, context.temp_allocator)
			cache_read(c, u, start - ctx, w) or_return
			L := make([]f64, len(w), context.temp_allocator)
			for v, k in w {L[k] = f64(v)}
			augment_window(aug, L, ctx, ar)
			for v, k in L[ctx * F:] {dst[k] = f32(v)}
		}
	}
	vals := make([]f64, len(buf), context.temp_allocator)
	for v, i in buf {vals[i] = f64(v)}
	c := Consts{}
	x = konst(&c, vals, {N * M, T, F, 1}, N * M * T, F)
	delete(c.list)
	if on_device {gpu.to_device(x)}
	return x, true
}

// k distinct indices of [0, n) (the first k of a Fisher-Yates shuffle).
@(private)
partial_shuffle :: proc(r: ^data.Split_Mix, n, k: int) -> []int {
	a := make([]int, n, context.temp_allocator)
	for &v, i in a {v = i}
	for i in 0 ..< min(k, n) {
		j := i + int(data.split_mix_next(r) % u64(n - i))
		a[i], a[j] = a[j], a[i]
	}
	return a[:min(k, n)]
}

// Held-out utterances for validation: up to `per_speaker` of each speaker of
// a cache (0: all), spread over the speaker's utterances, with their log-mels.
Validation_Set :: struct {
	mels:     []dsp.Mel_Spectrogram,
	speakers: []int,
	chapters: []string,
	ids:      []string,
}

validation_set_make :: proc(c: ^Cache, per_speaker: int) -> (vs: Validation_Set, ok: bool) {
	mels := make([dynamic]dsp.Mel_Spectrogram)
	spk := make([dynamic]int)
	chs := make([dynamic]string)
	ids := make([dynamic]string)
	for us, s in c.by_speaker {
		n := per_speaker > 0 ? min(per_speaker, len(us)) : len(us)
		for k in 0 ..< n {
			u := us[k * len(us) / n]
			m, mok := cache_mel(c, u)
			if !mok {
				vs = {mels[:], spk[:], chs[:], ids[:]}
				validation_set_free(&vs)
				return {}, false
			}
			append(&mels, m)
			append(&spk, s)
			append(&chs, c.utterances[u].chapter)
			append(&ids, c.utterances[u].id)
		}
	}
	return {mels[:], spk[:], chs[:], ids[:]}, true
}

validation_set_free :: proc(vs: ^Validation_Set) {
	for &m in vs.mels {dsp.mel_spectrogram_destroy(&m)}
	delete(vs.mels)
	delete(vs.speakers)
	delete(vs.chapters)
	delete(vs.ids)
	vs^ = {}
}

Scores :: struct {
	eer:         f64, // all target pairs
	eer_session: f64, // target pairs of different chapters only
}

// The equal error rates of the validation set's utterance embeddings.
validate :: proc(e: ^Encoder, vs: ^Validation_Set, scope: ^t.Graph_Scope = nil) -> (s: Scores) {
	emb := embed_utterances(e, vs.mels, scope, allocator = context.temp_allocator)
	all := pair_scores(emb, vs.speakers, vs.chapters, false)
	defer pair_scores_destroy(&all)
	s.eer, _ = eer(all.same[:], all.other[:])
	cross := pair_scores(emb, vs.speakers, vs.chapters, true)
	defer pair_scores_destroy(&cross)
	s.eer_session, _ = eer(cross.same[:], cross.other[:])
	return
}

Train_Result :: struct {
	step:    int,
	stopped: bool, // by the session limit before cfg.steps
	val:     Scores, // of the last validation (-1: none)
}

// Trains `e` (moved to the device by the caller) with `opt` from
// `start_step` on the speakers of `pool`, validating on `val`. Each step's
// speakers, utterances and windows come from cfg.seed and the step, so a
// resumed run repeats the uninterrupted one; so do the augmentations
// (cfg.augment), drawn from a second stream of the same seed and step. In
// `run_dir`: log.csv;
// checkpoint.bin (encoder and Adam state) every cfg.checkpoint_every steps,
// at a session stop and at the end; encoder.bin at each validation, and
// encoder_best.bin when a validation has the lowest equal error rate so far
// (a resumed run compares with the encoder_best.bin it finds).
speaker_train :: proc(e: ^Encoder, opt: ^nn.Adam, pool: ^Speaker_Pool, val: ^Validation_Set, cfg: Train_Config, log: ^train.Run_Log, run_dir: string, start_step := 0) -> (result: Train_Result, ok: bool) {
	if len(pool.speakers) < cfg.speakers || cfg.utterances < 2 {
		return {}, false
	}
	ckpt := train.run_file(run_dir, "checkpoint.bin", context.temp_allocator)
	model_path := train.run_file(run_dir, "encoder.bin", context.temp_allocator)
	best_path := train.run_file(run_dir, "encoder_best.bin", context.temp_allocator)
	best_eer := -1.0
	if start_step > 0 {
		if info, iok := encoder_file_info(best_path); iok && info.step <= start_step {
			best_eer = info.val_eer
		}
	}
	augment := cfg.augment.p > 0
	aug: Augmenter
	if augment {aug = augmenter_make(e.cfg, cfg.augment)}
	defer if augment {augmenter_destroy(&aug)}
	scope: t.Graph_Scope
	defer t.graph_scope_destroy(&scope)
	scratch: virtual.Arena
	_ = virtual.arena_init_growing(&scratch)
	defer virtual.arena_destroy(&scratch)
	session := time.tick_now()
	on_device := encoder_on_device(e)
	opt.learning_rate = cfg.learning_rate
	sums: [2]f64
	count := 0
	result.val = {-1, -1}
	step := start_step
	for step < cfg.steps {
		context.temp_allocator = virtual.arena_allocator(&scratch)
		r := data.Split_Mix{cfg.seed * 7919 + u64(step) + 1}
		ar := data.Split_Mix{(cfg.seed * 7919 + u64(step) + 1) ~ AUGMENT_STREAM}
		x, bok := batch_load(pool, e.cfg, cfg.speakers, cfg.utterances, &r, on_device, augment ? &aug : nil, &ar)
		if !bok {
			return result, false
		}
		s := encoder_step(e, opt, x, cfg.speakers, cfg.utterances, &scope)
		t.tensor_free(x)
		sums += {s.loss, s.grad_norm}
		count += 1
		step += 1

		evaluate := step % cfg.eval_every == 0 || step == cfg.steps
		if evaluate {
			result.val = validate(e, val, &scope)
			if !encoder_save(e, model_path, nil, step, result.val.eer) {
				return result, false
			}
			if best_eer < 0 || result.val.eer < best_eer {
				best_eer = result.val.eer
				if !encoder_save(e, best_path, nil, step, result.val.eer) {
					return result, false
				}
			}
		}
		stop := cfg.max_seconds > 0 && time.duration_seconds(time.tick_since(session)) >= cfg.max_seconds
		stop ||= cfg.stop_step > 0 && step >= cfg.stop_step
		if step % cfg.log_every == 0 || evaluate || stop || step == cfg.steps {
			n := f64(count)
			sc := evaluate ? result.val : Scores{-1, -1}
			w := t.tensor_values(e.sim_w)[0]
			b := t.tensor_values(e.sim_b)[0]
			train.run_log_row(log, f64(step), sums[0] / n, sums[1] / n, w, b, sc.eer, sc.eer_session, train.elapsed_seconds(log^))
			sums = {}
			count = 0
		}
		if step % cfg.checkpoint_every == 0 || stop || step == cfg.steps {
			if !encoder_save(e, ckpt, opt, step) {
				return result, false
			}
		}
		virtual.arena_free_all(&scratch)
		if stop && step < cfg.steps {
			result.stopped = true
			break
		}
	}
	result.step = step
	return result, true
}

// Loads a training checkpoint: the encoder and its Adam state.
speaker_checkpoint_load :: proc(path: string, lr := LEARNING_RATE) -> (e: Encoder, opt: nn.Adam, step: int, ok: bool) {
	opt = nn.adam_new(lr)
	e, step, ok = encoder_load(path, &opt)
	if !ok {
		nn.adam_free(&opt)
		return {}, {}, 0, false
	}
	return
}

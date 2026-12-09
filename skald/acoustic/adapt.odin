package acoustic

import nn "../../wotan/wotan/nn"
import t "../../wotan/wotan/tensor"
import data "../data"
import train "../train"
import "core:math/rand"
import "core:mem/virtual"
import "core:slice"
import "core:time"

// Cloning by adaptation: a trained multi-speaker model is fine-tuned on
// minutes of one target speaker's recordings. The model gets a voice
// (acoustic_set_voice), started from the mean speaker embedding of the
// recordings, and one of three sets of parameters trains while the rest stays
// frozen (requires_grad off, so it gets no gradient and costs no backward
// pass where nothing below it trains):
//
//     Embedding   the voice alone (speaker_dim values)
//     Cond_Norm   the voice, the speaker projection and the conditional layer
//                 norms (AdaSpeech's choice, about 1.6 M parameters at the base size)
//     Decoder     the above, the decoder blocks, the mel output layer and the
//                 postnet
//
// The aligner, the encoder and the variance predictors are frozen in every
// mode; the predictors still adapt through the voice and the projection that
// feeds them.
Adapt_Mode :: enum u8 {
	Embedding,
	Cond_Norm,
	Decoder,
}

ADAPT_MODE_NAMES := [Adapt_Mode]string {
	.Embedding = "embedding",
	.Cond_Norm = "cln",
	.Decoder   = "decoder",
}

Adapt_Config :: struct {
	mode:          Adapt_Mode,
	steps:         int,
	learning_rate: f64, // Adam, after a linear warmup
	warmup_steps:  int,
	max_frames:    int, // padded mel frames per batch
	max_size:      int, // utterances per batch
	clip_norm:     f64,
	eval_every:    int, // validation on the dev utterances (also at step 0)
	eval_synth:    int, // dev utterances synthesised and scored with MCD-DTW at each validation
	max_seconds:   f64, // > 0: stop after this long
	seed:          u64,
}

// The defaults of each mode. The fewer parameters train, the higher the
// learning rate they take. The step counts come from adapting VCTK speaker
// p227 (not in the benchmark) with 10 minutes of audio: the dev mel L1 was
// lowest at step 1,000 (embedding), 1,250 (cln) and 500 (decoder; the
// decoder overfits fastest). The saved model is the best on the dev set.
adapt_default :: proc(mode: Adapt_Mode) -> Adapt_Config {
	cfg := Adapt_Config {
		mode         = mode,
		steps        = 1000,
		warmup_steps = 100,
		max_frames   = 5000,
		max_size     = 16,
		clip_norm    = 1,
		eval_every   = 250,
		eval_synth   = 2,
		seed         = 1,
	}
	switch mode {
	case .Embedding:
		cfg.learning_rate = 2e-3
	case .Cond_Norm:
		cfg.learning_rate = 5e-4
		cfg.steps = 1500
	case .Decoder:
		cfg.learning_rate = 2e-4
	}
	return cfg
}

ADAPT_LOG_COLUMNS := []string{"step", "epoch", "loss", "mel", "postnet", "duration", "pitch", "energy", "lr", "grad_norm", "dev_mel", "dev_postnet", "dev_pitch", "dev_mcd", "best_dev_mel", "seconds"}

// The parameters `mode` trains, in acoustic_parameters order. The model must
// have a voice.
adapt_parameters :: proc(m: ^Acoustic_Model, mode: Adapt_Mode, allocator := context.allocator) -> [dynamic]^t.Tensor {
	ps := make([dynamic]^t.Tensor, allocator)
	lin :: proc(ps: ^[dynamic]^t.Tensor, x: ^nn.LinearLayer) {append(ps, x.weights, x.bias)}
	if mode == .Decoder {
		for &b in m.decoder {
			lin(&ps, &b.attn.q_proj)
			lin(&ps, &b.attn.k_proj)
			lin(&ps, &b.attn.v_proj)
			lin(&ps, &b.attn.out_proj)
			append(&ps, b.ln1.gamma, b.ln1.beta, b.conv1.weight, b.conv1.bias, b.conv2.weight, b.conv2.bias, b.ln2.gamma, b.ln2.beta)
		}
		lin(&ps, &m.mel_out)
		for &c in m.postnet {append(&ps, c.weight, c.bias)}
	}
	if mode == .Cond_Norm || mode == .Decoder {
		lin(&ps, &m.speaker_proj)
		for &c in m.cond {
			lin(&ps, &c.scale1)
			lin(&ps, &c.shift1)
			lin(&ps, &c.scale2)
			lin(&ps, &c.shift2)
		}
	}
	append(&ps, m.voice)
	return ps
}

// Gets an adapted model ready to train in `mode`: the parameters of the mode
// get gradients and are registered with `opt` (in acoustic_parameters order),
// every other parameter is frozen. False if the model has no voice. Call it
// before moving the model to the device.
acoustic_adapt_setup :: proc(m: ^Acoustic_Model, opt: ^nn.Adam, mode: Adapt_Mode) -> bool {
	if m.voice == nil {
		return false
	}
	trained := adapt_parameters(m, mode, context.temp_allocator)
	all := acoustic_parameters(m, context.temp_allocator)
	for p in all {
		_, found := slice.linear_search(trained[:], p)
		nn.tensor_set_requires_grad(p, found)
		if found {nn.adam_add_param(opt, p)}
	}
	return true
}

// The adaptation data of one speaker of a prepared dataset: its usable
// utterances (at least one frame per symbol, at most MAX_FRAMES) ordered by
// the FNV-1a hash of their ids, the first `n_test` held out for testing, the
// next `n_dev` for validation during adaptation, and from the rest as many as
// fill `minutes` of audio (the last one may go over) for training. The split
// depends only on the utterance ids. False if the speaker is missing or has
// too few utterances for the test and dev sets and at least one for training.
adapt_split :: proc(ds: ^data.Dataset, speaker: string, n_test, n_dev: int, minutes: f64, allocator := context.allocator) -> (train_idx, dev_idx, test_idx: []int, ok: bool) {
	utts := make([dynamic]int, context.temp_allocator)
	for u, i in ds.utterances {
		if u.speaker == speaker && u.frames >= u.n_symbols && u.frames <= MAX_FRAMES && u.n_symbols > 0 {
			append(&utts, i)
		}
	}
	if len(utts) < n_test + n_dev + 1 {
		return nil, nil, nil, false
	}
	Key :: struct {
		h:  u32,
		id: string,
		i:  int,
	}
	keys := make([]Key, len(utts), context.temp_allocator)
	for i, k in utts {keys[k] = {data.fnv1a(ds.utterances[i].id), ds.utterances[i].id, i}}
	slice.sort_by(keys, proc(a, b: Key) -> bool {return a.h < b.h || (a.h == b.h && a.id < b.id)})
	test_idx = make([]int, n_test, allocator)
	dev_idx = make([]int, n_dev, allocator)
	for k in 0 ..< n_test {test_idx[k] = keys[k].i}
	for k in 0 ..< n_dev {dev_idx[k] = keys[n_test + k].i}
	tr := make([dynamic]int, allocator)
	seconds := 0.0
	for k in n_test + n_dev ..< len(keys) {
		if seconds >= 60 * minutes {break}
		u := ds.utterances[keys[k].i]
		append(&tr, keys[k].i)
		seconds += f64(u.frames) * HOP_SECONDS
	}
	return tr[:], dev_idx, test_idx, true
}

// Seconds per mel frame (hop 256 at 24 kHz).
HOP_SECONDS :: 256.0 / 24000.0

Adapt_Result :: struct {
	steps:         int, // steps run
	start_dev_mel: f64, // dev mel L1 before adaptation
	best_step:     int, // step of the saved model
	best_dev_mel:  f64,
	seconds:       f64, // wall-clock time of the steps, validation excluded
	stopped:       bool, // stopped by cfg.max_seconds
}

// Adapts `m` (set up with acoustic_adapt_setup, moved to the device by the
// caller if wanted) to the utterances `train_idx` of `ds`, validating on
// `dev_idx` at step 0 and every cfg.eval_every steps (teacher-forced mel L1;
// cfg.eval_synth of them synthesised for MCD-DTW, the first written as a WAV)
// and saving the model to `out_path` whenever the dev mel L1 is the lowest so
// far. Batches come from data.epoch_batches and the random generator is
// reseeded every step, so a run is reproducible. In `run_dir`: the alignment
// plots and samples of the validations. `m` ends with the last parameters,
// not the best: load `out_path` for those.
acoustic_adapt :: proc(
	m: ^Acoustic_Model,
	opt: ^nn.Adam,
	ds: ^data.Dataset,
	train_idx, dev_idx: []int,
	cfg: Adapt_Config,
	log: ^train.Run_Log,
	run_dir, out_path: string,
) -> (result: Adapt_Result, ok: bool) {
	if m.voice == nil || len(train_idx) == 0 || len(dev_idx) == 0 {
		return {}, false
	}
	bcfg := data.BATCH_DEFAULT
	bcfg.max_frames = cfg.max_frames
	bcfg.max_size = cfg.max_size
	bcfg.seed = cfg.seed
	tcfg := ACOUSTIC_TRAIN_DEFAULT
	tcfg.eval_synth = cfg.eval_synth
	w := LOSS_WEIGHTS_DEFAULT
	w.bin = 1
	on_device := t.tensor_is_on_device(m.embed.weight)
	dev := slice.clone(dev_idx, context.temp_allocator)
	slice.sort(dev)

	scope: t.Graph_Scope
	defer t.graph_scope_destroy(&scope)
	scratch: virtual.Arena
	_ = virtual.arena_init_growing(&scratch)
	defer virtual.arena_destroy(&scratch)

	result.best_dev_mel = -1
	check :: proc(m: ^Acoustic_Model, ds: ^data.Dataset, dev: []int, bcfg: data.Batch_Config, tcfg: Train_Config, w: Loss_Weights, run_dir, out_path: string, step: int, scope: ^t.Graph_Scope, result: ^Adapt_Result) -> (v: Val_Scores, ok: bool) {
		v = validate(m, ds, {}, dev, bcfg, tcfg, w, run_dir, step, scope)
		if step == 0 {result.start_dev_mel = v.mel}
		if result.best_dev_mel < 0 || v.mel < result.best_dev_mel {
			result.best_dev_mel, result.best_step = v.mel, step
			if !acoustic_save(m, out_path, nil, step) {
				return v, false
			}
		}
		return v, true
	}
	context.temp_allocator = virtual.arena_allocator(&scratch)
	v0 := check(m, ds, dev, bcfg, tcfg, w, run_dir, out_path, 0, &scope, &result) or_return
	train.run_log_row(log, 0, 0, -1, -1, -1, -1, -1, -1, 0, -1, v0.mel, v0.postnet, v0.pitch, v0.mcd, result.best_dev_mel, train.elapsed_seconds(log^))
	virtual.arena_free_all(&scratch)

	epoch, base := 0, 0
	plan := data.epoch_batches(ds, train_idx, bcfg, 0)
	defer data.batch_plan_destroy(&plan)
	sums: [7]f64 // loss, mel, postnet, duration, pitch, energy, grad norm
	count := 0
	stepping: time.Duration
	step := 0
	for step < cfg.steps {
		context.temp_allocator = virtual.arena_allocator(&scratch)
		if step - base >= data.batch_count(plan) {
			base += data.batch_count(plan)
			epoch += 1
			data.batch_plan_destroy(&plan)
			plan = data.epoch_batches(ds, train_idx, bcfg, epoch)
		}
		tick := time.tick_now()
		ids := data.batch_indices(plan, step - base)
		db, bok := data.batch_load(ds, ids, context.temp_allocator)
		if !bok {
			return result, false
		}
		ab := acoustic_batch_make(&db, m.cfg, on_device)
		rand.reset(cfg.seed * 7919 + u64(step) + 1)
		t.graph_begin(&scope)
		nn.adam_zero_grad(opt)
		L := acoustic_forward(m, &ab, w, true, &scope, context.temp_allocator)
		t.tensor_backward(L.total)
		terms := [6]^t.Tensor{L.total, L.mel, L.postnet, L.duration, L.pitch, L.energy}
		for x, i in terms {sums[i] += t.tensor_item(x)}
		t.graph_end(&scope)
		acoustic_batch_free(&ab)
		sums[6] += nn.clip_grad_norm(opt, cfg.clip_norm)
		opt.learning_rate = cfg.learning_rate * min(1, f64(step + 1) / f64(max(cfg.warmup_steps, 1)))
		nn.adam_step(opt)
		stepping += time.tick_since(tick)
		count += 1
		step += 1

		stop := cfg.max_seconds > 0 && time.duration_seconds(stepping) >= cfg.max_seconds
		if step % cfg.eval_every == 0 || step == cfg.steps || stop {
			v := check(m, ds, dev, bcfg, tcfg, w, run_dir, out_path, step, &scope, &result) or_return
			n := f64(count)
			train.run_log_row(
				log,
				f64(step),
				f64(epoch) + f64(step - base) / f64(max(data.batch_count(plan), 1)),
				sums[0] / n,
				sums[1] / n,
				sums[2] / n,
				sums[3] / n,
				sums[4] / n,
				sums[5] / n,
				opt.learning_rate,
				sums[6] / n,
				v.mel,
				v.postnet,
				v.pitch,
				v.mcd,
				result.best_dev_mel,
				train.elapsed_seconds(log^),
			)
			sums = {}
			count = 0
		}
		virtual.arena_free_all(&scratch)
		if stop && step < cfg.steps {
			result.stopped = true
			break
		}
	}
	result.steps = step
	result.seconds = time.duration_seconds(stepping)
	return result, true
}

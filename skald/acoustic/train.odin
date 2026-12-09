package acoustic

import nn "../../wotan/wotan/nn"
import t "../../wotan/wotan/tensor"
import audio "../audio"
import data "../data"
import dsp "../dsp"
import train "../train"
import "core:fmt"
import "core:math"
import "core:math/rand"
import "core:mem/virtual"
import "core:slice"
import "core:time"

Train_Config :: struct {
	steps:            int, // total steps (a run may stop earlier: session limit)
	max_frames:       int, // padded mel frames per batch (data.Batch_Config)
	max_size:         int, // utterances per batch
	warmup_steps:     int, // Noam schedule: lr = lr_scale · d^-0.5 · min(s^-0.5, s · warmup^-1.5)
	lr_scale:         f64,
	clip_norm:        f64,
	val_percent:      f64, // validation share (by utterance id)
	bin_start:        int, // binarisation loss: off before, then ramps to weight 1
	bin_ramp:         int,
	log_every:        int,
	checkpoint_every: int,
	eval_every:       int,
	eval_utterances:  int, // validation utterances scored with teacher forcing
	eval_synth:       int, // of those, synthesised and scored with MCD-DTW
	max_seconds:      f64, // > 0: stop (with a checkpoint) after this long
	seed:             u64,
}

// FastSpeech 2's Noam schedule (peak about 1e-3 at step 4000 for d 256),
// batches of at most 5,000 padded frames (S5), validation every 5,000 steps.
ACOUSTIC_TRAIN_DEFAULT :: Train_Config {
	steps            = 1_000_000,
	max_frames       = 5000,
	max_size         = 16,
	warmup_steps     = 4000,
	lr_scale         = 1,
	clip_norm        = 1,
	val_percent      = 2,
	bin_start        = 10000,
	bin_ramp         = 10000,
	log_every        = 100,
	checkpoint_every = 1000,
	eval_every       = 5000,
	eval_utterances  = 64,
	eval_synth       = 4,
	seed             = 1,
}

ACOUSTIC_LOG_COLUMNS := []string {
	"step",
	"epoch",
	"loss",
	"mel",
	"postnet",
	"duration",
	"pitch",
	"energy",
	"forward_sum",
	"bin",
	"lr",
	"grad_norm",
	"val_mel",
	"val_postnet",
	"val_forward_sum",
	"val_pitch",
	"val_mcd",
	"seconds",
}

noam_lr :: proc(cfg: Train_Config, d_model, step: int) -> f64 {
	s := f64(step + 1)
	return cfg.lr_scale / math.sqrt(f64(d_model)) * min(1 / math.sqrt(s), s * math.pow(f64(cfg.warmup_steps), -1.5))
}

bin_weight :: proc(cfg: Train_Config, step: int) -> f64 {
	if step < cfg.bin_start {return 0}
	return min(1, f64(step - cfg.bin_start + 1) / f64(max(cfg.bin_ramp, 1)))
}

// The speaker embeddings of a dataset's utterances for a multi-speaker
// model: `rows[i]` is the row of ds.utterances[i] in `emb`, or -1.
Speaker_Table :: struct {
	emb:  ^data.Embeddings,
	rows: []int,
}

speaker_table_make :: proc(emb: ^data.Embeddings, ds: ^data.Dataset, allocator := context.allocator) -> Speaker_Table {
	return {emb = emb, rows = data.embedding_rows(emb, ds, allocator)}
}

speaker_table_destroy :: proc(st: ^Speaker_Table, allocator := context.allocator) {
	delete(st.rows, allocator)
	st^ = {}
}

// The speaker embeddings of the utterances `idx` one after the other, for
// acoustic_batch_make; nil for a single-speaker model and an adapted model
// (it brings its own voice).
batch_speakers :: proc(m: ^Acoustic_Model, st: Speaker_Table, idx: []int, allocator := context.allocator) -> []f64 {
	D := m.cfg.speaker_dim
	if D <= 0 || m.voice != nil {return nil}
	out := make([]f64, len(idx) * D, allocator)
	for u, k in idx {
		for v, j in data.embedding_row(st.emb, st.rows[u]) {out[k * D + j] = f64(v)}
	}
	return out
}

// Whether the table fits the model: a multi-speaker model needs embeddings
// of its length; a single-speaker model none; an adapted model ignores them.
speaker_table_fits :: proc(m: ^Acoustic_Model, st: Speaker_Table) -> bool {
	if m.voice != nil {return true}
	if m.cfg.speaker_dim <= 0 {return st.emb == nil}
	return st.emb != nil && st.emb.dim == m.cfg.speaker_dim
}

// The training and validation utterances of a prepared dataset: the split by
// utterance id, keeping utterances with at least as many frames as symbols
// (the aligner needs one frame per symbol) and at most MAX_FRAMES, and with
// `rows` those that have a speaker embedding (rows[i] >= 0).
acoustic_split :: proc(ds: ^data.Dataset, cfg: Train_Config, allocator := context.allocator, rows: []int = nil) -> (train_idx, val_idx: [dynamic]int) {
	tr, va := data.dataset_split(ds, .By_Utterance, cfg.val_percent, context.temp_allocator)
	train_idx = make([dynamic]int, allocator)
	val_idx = make([dynamic]int, allocator)
	usable :: proc(u: data.Utterance) -> bool {return u.frames >= u.n_symbols && u.frames <= MAX_FRAMES && u.n_symbols > 0}
	for i in tr {if usable(ds.utterances[i]) && (rows == nil || rows[i] >= 0) {append(&train_idx, i)}}
	for i in va {if usable(ds.utterances[i]) && (rows == nil || rows[i] >= 0) {append(&val_idx, i)}}
	return
}

Train_Result :: struct {
	step:       int, // steps completed
	stopped:    bool, // stopped by the session limit before cfg.steps
	val_mel:    f64,
	val_mcd:    f64,
}

// Trains the model (parameters registered with `opt` in acoustic_parameters
// order, moved to the device by the caller) on the training split of `ds`
// from `start_step`. The batches of each epoch come from data.epoch_batches
// (seeded with cfg.seed and the epoch) and the random generator is reseeded
// every step, so a run resumed from a checkpoint repeats the uninterrupted
// one. In `run_dir`: log.csv; checkpoint.bin (model and Adam state) every
// cfg.checkpoint_every steps, at a session stop and at the end; at each
// validation acoustic.bin (the model), align_<step>.png (the soft alignment
// of the first validation utterance) and sample_<step>.wav (its synthesis
// through Griffin-Lim). A multi-speaker model needs `st`, the speaker
// embeddings of the utterances; utterances without one are left out.
acoustic_train :: proc(
	m: ^Acoustic_Model,
	opt: ^nn.Adam,
	ds: ^data.Dataset,
	cfg: Train_Config,
	log: ^train.Run_Log,
	run_dir: string,
	start_step := 0,
	st := Speaker_Table{},
) -> (result: Train_Result, ok: bool) {
	if !speaker_table_fits(m, st) {
		return {}, false
	}
	train_idx, val_idx := acoustic_split(ds, cfg, rows = st.rows)
	defer delete(train_idx)
	defer delete(val_idx)
	if len(train_idx) == 0 {
		return {}, false
	}
	slice.sort(val_idx[:])
	eval_idx := val_idx[:min(cfg.eval_utterances, len(val_idx))]
	bcfg := data.BATCH_DEFAULT
	bcfg.max_frames = cfg.max_frames
	bcfg.max_size = cfg.max_size
	bcfg.seed = cfg.seed
	on_device := t.tensor_is_on_device(m.embed.weight)
	ckpt := train.run_file(run_dir, "checkpoint.bin", context.temp_allocator)
	model_path := train.run_file(run_dir, "acoustic.bin", context.temp_allocator)

	// the epoch and batch of start_step
	epoch, base := 0, 0
	plan := data.epoch_batches(ds, train_idx[:], bcfg, 0)
	for start_step >= base + data.batch_count(plan) {
		base += data.batch_count(plan)
		epoch += 1
		data.batch_plan_destroy(&plan)
		plan = data.epoch_batches(ds, train_idx[:], bcfg, epoch)
	}
	defer data.batch_plan_destroy(&plan)

	scope: t.Graph_Scope
	defer t.graph_scope_destroy(&scope)
	scratch: virtual.Arena
	_ = virtual.arena_init_growing(&scratch)
	defer virtual.arena_destroy(&scratch)
	session := time.tick_now()
	sums: [9]f64 // loss, mel, postnet, duration, pitch, energy, forward_sum, bin, grad norm
	count := 0
	result.val_mel, result.val_mcd = -1, -1
	val: Val_Scores
	step := start_step
	for step < cfg.steps {
		context.temp_allocator = virtual.arena_allocator(&scratch)
		if step - base >= data.batch_count(plan) {
			base += data.batch_count(plan)
			epoch += 1
			data.batch_plan_destroy(&plan)
			plan = data.epoch_batches(ds, train_idx[:], bcfg, epoch)
		}
		ids := data.batch_indices(plan, step - base)
		db, bok := data.batch_load(ds, ids, context.temp_allocator)
		if !bok {
			return result, false
		}
		ab := acoustic_batch_make(&db, m.cfg, on_device, batch_speakers(m, st, ids, context.temp_allocator))
		rand.reset(cfg.seed * 7919 + u64(step) + 1)
		w := LOSS_WEIGHTS_DEFAULT
		w.bin = bin_weight(cfg, step)

		t.graph_begin(&scope)
		nn.adam_zero_grad(opt)
		L := acoustic_forward(m, &ab, w, true, &scope, context.temp_allocator)
		t.tensor_backward(L.total)
		terms := [8]^t.Tensor{L.total, L.mel, L.postnet, L.duration, L.pitch, L.energy, L.forward_sum, L.bin}
		for x, i in terms {
			if x != nil {sums[i] += t.tensor_item(x)}
		}
		t.graph_end(&scope)
		acoustic_batch_free(&ab)
		sums[8] += nn.clip_grad_norm(opt, cfg.clip_norm)
		opt.learning_rate = noam_lr(cfg, m.cfg.d_model, step)
		nn.adam_step(opt)
		count += 1
		step += 1

		evaluate := step % cfg.eval_every == 0 || step == cfg.steps
		if evaluate && len(eval_idx) > 0 {
			val = validate(m, ds, st, eval_idx, bcfg, cfg, w, run_dir, step, &scope)
			result.val_mel, result.val_mcd = val.mel, val.mcd
			acoustic_save(m, model_path, nil, step)
		}
		stop := cfg.max_seconds > 0 && time.duration_seconds(time.tick_since(session)) >= cfg.max_seconds
		if step % cfg.log_every == 0 || evaluate || stop || step == cfg.steps {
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
				sums[6] / n,
				sums[7] / n,
				opt.learning_rate,
				sums[8] / n,
				evaluate ? val.mel : -1,
				evaluate ? val.postnet : -1,
				evaluate ? val.forward_sum : -1,
				evaluate ? val.pitch : -1,
				evaluate ? val.mcd : -1,
				train.elapsed_seconds(log^),
			)
			sums = {}
			count = 0
		}
		if step % cfg.checkpoint_every == 0 || stop || step == cfg.steps {
			if !acoustic_save(m, ckpt, opt, step) {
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

Val_Scores :: struct {
	mel, postnet, forward_sum: f64, // teacher-forced, mean over utterances
	pitch:                     f64, // pitch predictor MSE (normalised), mean over utterances
	mcd:                       f64, // MCD-DTW of the synthesised utterances (dB)
}

// Teacher-forced validation (mel and postnet L1, forward-sum, and the pitch
// predictor's error against the targets of the aligner's durations) over `idx`,
// the alignment plot of idx[0], and MCD-DTW of cfg.eval_synth synthesised
// utterances against their recordings (the first one written as a WAV).
@(private)
validate :: proc(m: ^Acoustic_Model, ds: ^data.Dataset, st: Speaker_Table, idx: []int, bcfg: data.Batch_Config, cfg: Train_Config, w: Loss_Weights, run_dir: string, step: int, scope: ^t.Graph_Scope) -> (v: Val_Scores) {
	on_device := t.tensor_is_on_device(m.embed.weight)
	plan := data.epoch_batches(ds, idx, bcfg, 0, context.temp_allocator)
	mel_sum, post_sum, fs_sum, pitch_sum, n := 0.0, 0.0, 0.0, 0.0, 0.0
	plotted := false
	for b in 0 ..< data.batch_count(plan) {
		ids := data.batch_indices(plan, b)
		db, ok := data.batch_load(ds, ids, context.temp_allocator)
		if !ok {continue}
		ab := acoustic_batch_make(&db, m.cfg, on_device, batch_speakers(m, st, ids, context.temp_allocator))
		t.graph_begin(scope, no_grad = true)
		L := acoustic_forward(m, &ab, w, false, scope, context.temp_allocator)
		k := f64(len(ids))
		mel_sum += k * t.tensor_item(L.mel)
		post_sum += k * t.tensor_item(L.postnet)
		fs_sum += k * t.tensor_item(L.forward_sum)
		pitch_sum += k * t.tensor_item(L.pitch)
		n += k
		for u, j in ids {
			if u == idx[0] && !plotted {
				plot_alignment(run_dir, step, L.log_attn[j], ab.mel_len[j], ab.src_len[j])
				plotted = true
			}
		}
		t.graph_end(scope)
		acoustic_batch_free(&ab)
	}
	v.mel = mel_sum / max(n, 1)
	v.postnet = post_sum / max(n, 1)
	v.forward_sum = fs_sum / max(n, 1)
	v.pitch = pitch_sum / max(n, 1)

	mcd_sum, synth_n := 0.0, 0
	for u, i in idx[:min(cfg.eval_synth, len(idx))] {
		f, ok := data.read_features(ds, u, context.temp_allocator)
		if !ok {continue}
		symbols := make([]int, len(f.symbols), context.temp_allocator)
		for s, j in f.symbols {symbols[j] = int(s)}
		syn, sok := synthesize(m, symbols, speaker = batch_speakers(m, st, {u}, context.temp_allocator), allocator = context.temp_allocator)
		if !sok {continue}
		target := dsp.Mel_Spectrogram {
			data   = make([]f64, len(f.mel), context.temp_allocator),
			frames = f.frames,
			n_mels = f.n_mels,
		}
		for v, j in f.mel {target.data[j] = f64(v)}
		mcd, _ := dsp.mcd_dtw(syn.mel, target)
		mcd_sum += mcd
		synth_n += 1
		if i == 0 {
			samples := mel_to_audio(syn.mel, allocator = context.temp_allocator)
			a := audio.audio_make(len(samples), 1, 24000, context.temp_allocator)
			copy(a.samples, samples)
			audio.wav_write(train.run_file(run_dir, fmt.tprintf("sample_%07d.wav", step), context.temp_allocator), a, .PCM16)
		}
	}
	v.mcd = synth_n > 0 ? mcd_sum / f64(synth_n) : -1
	return
}

// The soft alignment (log) [T, S] as a grayscale PNG: frames left to right,
// symbols bottom to top (4 pixels each), dark where the attention is high.
@(private = "file")
plot_alignment :: proc(run_dir: string, step: int, log_attn: []f64, T, S: int) {
	ROWS :: 4
	H := S * ROWS
	px := make([]u8, T * H, context.temp_allocator)
	for y in 0 ..< H {
		s := S - 1 - y / ROWS
		for f in 0 ..< T {
			p := math.exp(log_attn[f * S + s])
			px[y * T + f] = u8(255 - clamp(int(255 * p), 0, 255))
		}
	}
	train.write_gray_png(train.run_file(run_dir, fmt.tprintf("align_%07d.png", step), context.temp_allocator), px, T, H)
}

// Fitting a new pitch predictor to a trained model (acoustic_fit_pitch). The
// pitch predictor overfits in a long training run (its validation error rises
// while its training error keeps falling) because it trains as long as the
// mel decoder needs. The fit trains a new one with the rest of the model
// frozen and stops early on the validation error.
Pitch_Fit_Config :: struct {
	max_steps:     int,
	learning_rate: f64, // after a linear warmup
	warmup_steps:  int,
	eval_every:    int, // validation over the whole validation split
	patience:      int, // validations without improvement before stopping
	max_seconds:   f64, // > 0: stop after this long
	seed:          u64,
}

PITCH_FIT_DEFAULT :: Pitch_Fit_Config {
	max_steps     = 30000,
	learning_rate = 5e-4,
	warmup_steps  = 500,
	eval_every    = 500,
	patience      = 6,
	seed          = 1,
}

PITCH_FIT_LOG_COLUMNS := []string{"step", "epoch", "pitch", "lr", "val_pitch", "best_val_pitch", "seconds"}

Pitch_Fit_Result :: struct {
	steps:      int, // steps run
	best_step:  int, // step of the saved pitch predictor (0: none saved)
	best_val:   f64, // its validation error (normalised pitch MSE)
	early_stop: bool, // stopped by the patience rule
}

// Trains the model's pitch predictor alone (its parameters registered with
// `opt`, moved to the device by the caller) with pitch_fit_forward on the
// training split of `ds` (split and batches as tcfg), validates on the whole
// validation split every fcfg.eval_every steps, and saves the model to
// `out_path` (with `model_step` as its step) whenever the validation error
// is the lowest so far. Stops after fcfg.patience validations without
// improvement, fcfg.max_steps steps or fcfg.max_seconds. The rest of the
// model is unchanged; `m` ends with the last pitch predictor, not the best:
// load `out_path` for that.
acoustic_fit_pitch :: proc(
	m: ^Acoustic_Model,
	opt: ^nn.Adam,
	ds: ^data.Dataset,
	tcfg: Train_Config,
	fcfg: Pitch_Fit_Config,
	log: ^train.Run_Log,
	out_path: string,
	model_step := 0,
	st := Speaker_Table{},
) -> (result: Pitch_Fit_Result, ok: bool) {
	if !speaker_table_fits(m, st) {
		return {}, false
	}
	train_idx, val_idx := acoustic_split(ds, tcfg, rows = st.rows)
	defer delete(train_idx)
	defer delete(val_idx)
	if len(train_idx) == 0 || len(val_idx) == 0 {
		return {}, false
	}
	slice.sort(val_idx[:])
	bcfg := data.BATCH_DEFAULT
	bcfg.max_frames = tcfg.max_frames
	bcfg.max_size = tcfg.max_size
	bcfg.seed = fcfg.seed
	on_device := t.tensor_is_on_device(m.embed.weight)
	epoch, base := 0, 0
	plan := data.epoch_batches(ds, train_idx[:], bcfg, 0)
	defer data.batch_plan_destroy(&plan)

	scope: t.Graph_Scope
	defer t.graph_scope_destroy(&scope)
	scratch: virtual.Arena
	_ = virtual.arena_init_growing(&scratch)
	defer virtual.arena_destroy(&scratch)
	session := time.tick_now()
	result.best_val = -1
	since_best := 0
	sum, count := 0.0, 0
	step := 0
	for step < fcfg.max_steps {
		context.temp_allocator = virtual.arena_allocator(&scratch)
		if step - base >= data.batch_count(plan) {
			base += data.batch_count(plan)
			epoch += 1
			data.batch_plan_destroy(&plan)
			plan = data.epoch_batches(ds, train_idx[:], bcfg, epoch)
		}
		ids := data.batch_indices(plan, step - base)
		db, bok := data.batch_load(ds, ids, context.temp_allocator)
		if !bok {
			return result, false
		}
		ab := acoustic_batch_make(&db, m.cfg, on_device, batch_speakers(m, st, ids, context.temp_allocator))
		rand.reset(fcfg.seed * 7919 + u64(step) + 1)
		t.graph_begin(&scope)
		nn.adam_zero_grad(opt)
		L := pitch_fit_forward(m, &ab, true, context.temp_allocator)
		t.tensor_backward(L)
		sum += t.tensor_item(L)
		count += 1
		t.graph_end(&scope)
		acoustic_batch_free(&ab)
		nn.clip_grad_norm(opt, tcfg.clip_norm)
		opt.learning_rate = fcfg.learning_rate * min(1, f64(step + 1) / f64(max(fcfg.warmup_steps, 1)))
		nn.adam_step(opt)
		step += 1

		val := -1.0
		if step % fcfg.eval_every == 0 {
			val = validate_pitch(m, ds, st, val_idx[:], bcfg, &scope)
			if result.best_val < 0 || val < result.best_val {
				result.best_val, result.best_step = val, step
				since_best = 0
				if !acoustic_save(m, out_path, nil, model_step) {
					return result, false
				}
			} else {
				since_best += 1
			}
			train.run_log_row(
				log,
				f64(step),
				f64(epoch) + f64(step - base) / f64(max(data.batch_count(plan), 1)),
				sum / f64(max(count, 1)),
				opt.learning_rate,
				val,
				result.best_val,
				train.elapsed_seconds(log^),
			)
			sum, count = 0, 0
		}
		virtual.arena_free_all(&scratch)
		if fcfg.patience > 0 && since_best >= fcfg.patience {
			result.early_stop = true
			break
		}
		if fcfg.max_seconds > 0 && time.duration_seconds(time.tick_since(session)) >= fcfg.max_seconds {
			break
		}
	}
	result.steps = step
	return result, true
}

// The pitch predictor's error (normalised pitch MSE, without dropout) over
// the whole validation split of `ds` (split and batches as tcfg), the measure
// acoustic_fit_pitch stops on.
acoustic_pitch_error :: proc(m: ^Acoustic_Model, ds: ^data.Dataset, tcfg: Train_Config, st := Speaker_Table{}) -> (err: f64, ok: bool) {
	if !speaker_table_fits(m, st) {
		return 0, false
	}
	_, val_idx := acoustic_split(ds, tcfg, context.temp_allocator, st.rows)
	if len(val_idx) == 0 {
		return 0, false
	}
	slice.sort(val_idx[:])
	bcfg := data.BATCH_DEFAULT
	bcfg.max_frames = tcfg.max_frames
	bcfg.max_size = tcfg.max_size
	scope: t.Graph_Scope
	defer t.graph_scope_destroy(&scope)
	return validate_pitch(m, ds, st, val_idx[:], bcfg, &scope), true
}

// The pitch predictor's error (normalised pitch MSE, without dropout) over
// `idx`, the mean over utterances.
@(private = "file")
validate_pitch :: proc(m: ^Acoustic_Model, ds: ^data.Dataset, st: Speaker_Table, idx: []int, bcfg: data.Batch_Config, scope: ^t.Graph_Scope) -> f64 {
	on_device := t.tensor_is_on_device(m.embed.weight)
	plan := data.epoch_batches(ds, idx, bcfg, 0, context.temp_allocator)
	sum, n := 0.0, 0.0
	for b in 0 ..< data.batch_count(plan) {
		ids := data.batch_indices(plan, b)
		db, ok := data.batch_load(ds, ids, context.temp_allocator)
		if !ok {continue}
		ab := acoustic_batch_make(&db, m.cfg, on_device, batch_speakers(m, st, ids, context.temp_allocator))
		t.graph_begin(scope, no_grad = true)
		L := pitch_fit_forward(m, &ab, false, context.temp_allocator)
		sum += f64(len(ids)) * t.tensor_item(L)
		n += f64(len(ids))
		t.graph_end(scope)
		acoustic_batch_free(&ab)
	}
	return sum / max(n, 1)
}

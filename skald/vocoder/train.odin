package vocoder

import gpu "../../wotan/wotan/gpu"
import nn "../../wotan/wotan/nn"
import t "../../wotan/wotan/tensor"
import audio "../audio"
import audio_decode "../audio_decode"
import data "../data"
import dsp "../dsp"
import train "../train"
import "core:fmt"
import "core:math"
import "core:mem/virtual"
import "core:os"
import "core:path/filepath"
import "core:slice"
import "core:strings"
import "core:time"

// The generator, the discriminators, the mel loss and both optimizers.
Vocoder :: struct {
	gen:          Generator,
	disc:         Discriminators,
	ml:           Mel_Loss,
	opt_g, opt_d: nn.Adam,
	on_device:    bool,
	outer:        t.Graph_Scope, // no-grad work of a step (the generated audio for the discriminator update, the real features)
}

// AdamW as Vocos: β 0.8 / 0.9, ε 1e-8, weight decay 0.01.
adamw_new :: proc(lr: f64) -> nn.Adam {
	return nn.adam_new(lr, 0.8, 0.9, 1e-8, weight_decay = 0.01)
}

// A new vocoder with random weights from core:math/rand (seed it with
// rand.reset): the generator first, then the discriminators.
vocoder_new :: proc(cfg := VOCODER_BASE, dcfg := DISC_BASE, lr := 5e-4) -> Vocoder {
	v := Vocoder {
		gen   = generator_new(cfg),
		disc  = discriminators_new(dcfg),
		ml    = mel_loss_new(cfg),
		opt_g = adamw_new(lr),
		opt_d = adamw_new(lr),
	}
	gp := generator_parameters(&v.gen, context.temp_allocator)
	for p in gp {nn.adam_add_param(&v.opt_g, p)}
	dp := discriminator_parameters(&v.disc, context.temp_allocator)
	for p in dp {nn.adam_add_param(&v.opt_d, p)}
	return v
}

vocoder_free :: proc(v: ^Vocoder) {
	generator_free(&v.gen)
	discriminators_free(&v.disc)
	mel_loss_free(&v.ml)
	nn.adam_free(&v.opt_g)
	nn.adam_free(&v.opt_d)
	t.graph_scope_destroy(&v.outer)
	v^ = {}
}

// Moves parameters and constants to the GPU.
vocoder_to_device :: proc(v: ^Vocoder) {
	gp := generator_parameters(&v.gen, context.temp_allocator)
	gpu.to_device(gp[:])
	gc := generator_constants(&v.gen)
	gpu.to_device(gc[:])
	dp := discriminator_parameters(&v.disc, context.temp_allocator)
	gpu.to_device(dp[:])
	dc := discriminator_constants(&v.disc, context.temp_allocator)
	gpu.to_device(dc[:])
	mc := mel_loss_constants(&v.ml)
	gpu.to_device(mc[:])
	v.on_device = true
}

// One training step on a batch: input log-mels `mel` [B, T, n_mels] (also
// the mel loss's target) and the audio they come from [B, (T - 1)·hop, 1, 1].
// With `gan`: a discriminator update on the real and the (detached)
// generated audio, then a generator update with the GAN, feature-matching
// and mel losses; without: a generator update on w.mel · mel loss alone.
// The learning rates are set by the caller. With `grads`, the sum and the
// sum of squares of every parameter's gradient are appended before each
// update (for the reference tests).
vocoder_step :: proc(v: ^Vocoder, mel, real: ^t.Tensor, w: Loss_Weights, gan: bool, scope: ^t.Graph_Scope, grads: ^Grad_Stats = nil) -> (s: Step_Losses) {
	c := Consts {
		on_device = v.on_device,
	}
	if gan {
		// the generated audio without a graph, then the discriminators' graph
		t.graph_begin(&v.outer, no_grad = true)
		fake := generator_forward(&v.gen, mel, &c)
		t.graph_begin(scope)
		nn.adam_zero_grad(&v.opt_d)
		bind_disc_weights(&v.disc) // one weight-norm graph for the real and the generated pass
		total, mpd, mrd := discriminator_loss(&v.disc, real, fake, w, &c)
		t.tensor_backward(total)
		s.disc, s.disc_mpd, s.disc_mrd = t.tensor_item(total), t.tensor_item(mpd), t.tensor_item(mrd)
		unbind_disc_weights(&v.disc)
		t.graph_end(scope)
		t.graph_end(&v.outer)
		consts_free(&c)
		if grads != nil {grad_stats(&grads.disc, v.opt_d.parameters[:])}
		s.grad_norm_disc = nn.clip_grad_norm(&v.opt_d, math.F64_MAX)
		nn.adam_step(&v.opt_d)
	}
	// The discriminators' weights as constants (their gradients from this
	// update are not used) and the real audio's feature maps, without a
	// graph; then the generator's graph.
	t.graph_begin(&v.outer, no_grad = true)
	real_feats: [][dynamic]^t.Tensor
	if gan {
		bind_disc_weights(&v.disc)
		real_feats = real_features(&v.disc, real, &c, t.graph_allocator(&v.outer))
	}
	t.graph_begin(scope)
	nn.adam_zero_grad(&v.opt_g)
	fake := generator_forward(&v.gen, mel, &c)
	target := t.tensor_as_matrix(mel, mel.shape[0] * mel.shape[1], mel.shape[2])
	if gan {
		L := generator_loss(&v.disc, &v.ml, real_feats, fake, target, w, &c)
		t.tensor_backward(L.total)
		s.gen, s.mel = t.tensor_item(L.total), t.tensor_item(L.mel)
		s.gen_mpd, s.gen_mrd = t.tensor_item(L.mpd), t.tensor_item(L.mrd)
		s.fm_mpd, s.fm_mrd = t.tensor_item(L.fm_mpd), t.tensor_item(L.fm_mrd)
	} else {
		ml := mel_loss(&v.ml, fake, target)
		total := t.tensor_scale(ml, w.mel)
		t.tensor_backward(total)
		s.gen, s.mel = t.tensor_item(total), t.tensor_item(ml)
	}
	t.graph_end(scope)
	unbind_disc_weights(&v.disc)
	t.graph_end(&v.outer)
	consts_free(&c)
	if grads != nil {grad_stats(&grads.gen, v.opt_g.parameters[:])}
	s.grad_norm_gen = nn.clip_grad_norm(&v.opt_g, math.F64_MAX)
	nn.adam_step(&v.opt_g)
	// the discriminators' gradients from the generator update are not used
	nn.adam_zero_grad(&v.opt_d)
	return
}

Grad_Stats :: struct {
	disc, gen: [dynamic]f64, // per parameter: sum, sum of squares
}

@(private)
grad_stats :: proc(out: ^[dynamic]f64, ps: []^t.Tensor) {
	for p in ps {
		s, s2 := 0.0, 0.0
		for g in t.tensor_grad_values(p) {
			s += g
			s2 += g * g
		}
		append(out, s, s2)
	}
}

Train_Config :: struct {
	steps:            int, // total steps (one discriminator and one generator update each); the cosine schedule's length
	batch:            int, // segments per step
	segment:          int, // samples per segment (a multiple of hop)
	learning_rate:    f64, // peak; cosine decay to 0 over `steps`
	mel_only_steps:   int, // generator-only steps on the mel loss before the GAN starts
	gain_lo, gain_hi: f64, // each clip is peak-normalised to a random level in [lo, hi] dB
	log_every:        int,
	checkpoint_every: int,
	eval_every:       int,
	eval_utterances:  int, // held-out utterances scored at each validation
	eval_samples:     int, // of those, written as WAV files
	eval_seconds:     f64, // validation utterances are cut to this length
	max_seconds:      f64, // > 0: stop (with a checkpoint) after this long
	stop_step:        int, // > 0: stop (with a checkpoint) at this step
	seed:             u64,
}

// Vocos' recipe (configs/vocos.yaml): 16384-sample segments, AdamW 5e-4
// with cosine decay, GAN from the first step, random peak levels of -6 to
// -1 dB; at batch 4 (16 in Vocos; 8 does not fit a 6 GB GPU) for 300,000
// steps (1,000,000 in Vocos).
VOCODER_TRAIN_DEFAULT :: Train_Config {
	steps            = 300_000,
	batch            = 4,
	segment          = 16384,
	learning_rate    = 5e-4,
	mel_only_steps   = 0,
	gain_lo          = -6,
	gain_hi          = -1,
	log_every        = 100,
	checkpoint_every = 1000,
	eval_every       = 5000,
	eval_utterances  = 32,
	eval_samples     = 2,
	eval_seconds     = 10,
	seed             = 1,
}

VOCODER_LOG_COLUMNS := []string {
	"step",
	"epoch",
	"disc",
	"disc_mpd",
	"disc_mrd",
	"gen",
	"mel",
	"gen_mpd",
	"gen_mrd",
	"fm_mpd",
	"fm_mrd",
	"grad_norm_disc",
	"grad_norm_gen",
	"lr",
	"val_mel",
	"val_mcd",
	"val_lsd",
	"seconds",
}

cosine_lr :: proc(cfg: Train_Config, step: int) -> f64 {
	p := f64(min(step, cfg.steps)) / f64(max(cfg.steps, 1))
	return cfg.learning_rate * 0.5 * (1 + math.cos(math.PI * p))
}

// The log-mel settings of a vocoder configuration (dsp.MEL_24K with its sizes).
mel_config :: proc(cfg: Vocoder_Config) -> dsp.Mel_Config {
	m := dsp.MEL_24K
	m.sample_rate = f64(cfg.sample_rate)
	m.stft.n_fft, m.stft.win_length, m.stft.hop_length = cfg.n_fft, cfg.n_fft, cfg.hop
	m.n_mels = cfg.n_mels
	m.log_floor = cfg.mel_floor
	return m
}

// Reads an audio file as mono samples at `rate`.
load_mono :: proc(path: string, rate: int, allocator := context.allocator) -> (x: []f64, ok: bool) {
	a := audio_decode.load(path, context.temp_allocator) or_return
	if a.channels > 1 {a = audio.downmix(a, context.temp_allocator)}
	if a.sample_rate != rate {
		a = audio.resample(a, rate, context.temp_allocator) or_return
	}
	x = make([]f64, len(a.samples), allocator)
	copy(x, a.samples)
	return x, len(x) > 0
}

// A batch of training segments as tensors (on the device when `on_device`).
Segment_Batch :: struct {
	mel:  ^t.Tensor, // [B, T, n_mels], T = segment / hop + 1
	real: ^t.Tensor, // [B, segment, 1, 1]
}

segment_batch_free :: proc(b: ^Segment_Batch) {
	t.tensor_free(b.mel)
	t.tensor_free(b.real)
	b^ = {}
}

// Random segments of `files[i]` for each i of `pick`, as Vocos' dataset:
// each clip peak-normalised to a random level in [gain_lo, gain_hi] dB, a
// random `segment`-sample window (clips shorter are repeated to length),
// and the log-mel of the window. `r` draws the levels and offsets.
segment_batch_load :: proc(files: []string, pick: []int, cfg: Vocoder_Config, tcfg: Train_Config, r: ^data.Split_Mix, on_device: bool) -> (b: Segment_Batch, ok: bool) {
	B, L := len(pick), tcfg.segment
	T := L / cfg.hop + 1
	mcfg := mel_config(cfg)
	mels := make([]f64, B * T * cfg.n_mels, context.temp_allocator)
	wav := make([]f64, B * L, context.temp_allocator)
	for f, i in pick {
		x := load_mono(files[f], cfg.sample_rate, context.temp_allocator) or_return
		gain := tcfg.gain_lo + (tcfg.gain_hi - tcfg.gain_lo) * f64(data.split_mix_next(r) >> 11) / f64(u64(1) << 53)
		peak := 0.0
		for v in x {peak = max(peak, abs(v))}
		scale := peak > 0 ? math.pow(10, gain / 20) / peak : 1
		seg := wav[i * L:(i + 1) * L]
		if len(x) <= L {
			for j in 0 ..< L {seg[j] = scale * x[j % len(x)]}
		} else {
			start := int(data.split_mix_next(r) % u64(len(x) - L + 1))
			for j in 0 ..< L {seg[j] = scale * x[start + j]}
		}
		m := dsp.log_mel_spectrogram(seg, mcfg, context.temp_allocator)
		if m.frames != T {return {}, false}
		copy(mels[i * T * cfg.n_mels:], m.data)
	}
	c := Consts{}
	b.mel = konst(&c, mels, {B, T, cfg.n_mels, 1}, B * T, cfg.n_mels)
	b.real = konst(&c, wav, {B, L, 1, 1}, B, L)
	delete(c.list)
	if on_device {gpu.to_device([]^t.Tensor{b.mel, b.real})}
	return b, true
}

Train_Result :: struct {
	step:    int,
	stopped: bool, // by the session limit before cfg.steps
	val:     Scores, // of the last validation (-1: none)
}

// Trains `v` (moved to the device by the caller) from `start_step` on random
// segments of `train_files`, validating on `val_files` (held-out speakers).
// Each epoch visits the files in an order shuffled from cfg.seed and the
// epoch; the levels and offsets of a step come from cfg.seed and the step,
// so a resumed run repeats the uninterrupted one. In `run_dir`: log.csv;
// checkpoint_gen.bin and checkpoint_disc.bin every cfg.checkpoint_every
// steps, at a session stop and at the end; at each validation vocoder.bin
// (the generator) and sample_<step>_<i>.wav.
vocoder_train :: proc(v: ^Vocoder, train_files, val_files: []string, cfg: Train_Config, log: ^train.Run_Log, run_dir: string, start_step := 0) -> (result: Train_Result, ok: bool) {
	n_batches := len(train_files) / cfg.batch
	if n_batches == 0 {
		return {}, false
	}
	val := validation_set_make(val_files, v.gen.cfg, cfg)
	defer validation_set_free(&val)
	if !validation_baseline(&val, run_dir) {
		return {}, false
	}
	ckpt_g := train.run_file(run_dir, "checkpoint_gen.bin", context.temp_allocator)
	ckpt_d := train.run_file(run_dir, "checkpoint_disc.bin", context.temp_allocator)
	model_path := train.run_file(run_dir, "vocoder.bin", context.temp_allocator)

	order := make([]int, len(train_files))
	defer delete(order)
	epoch := -1
	scope: t.Graph_Scope
	defer t.graph_scope_destroy(&scope)
	scratch: virtual.Arena
	_ = virtual.arena_init_growing(&scratch)
	defer virtual.arena_destroy(&scratch)
	session := time.tick_now()
	sums: [11]f64
	count := 0
	result.val = {-1, -1, -1}
	step := start_step
	for step < cfg.steps {
		context.temp_allocator = virtual.arena_allocator(&scratch)
		if e := step / n_batches; e != epoch {
			epoch = e
			for &o, i in order {o = i}
			r := data.Split_Mix{cfg.seed * 1_000_003 + u64(epoch)}
			data.shuffle(&r, order)
		}
		k := step % n_batches
		r := data.Split_Mix{cfg.seed * 7919 + u64(step) + 1}
		b, bok := segment_batch_load(train_files, order[k * cfg.batch:(k + 1) * cfg.batch], v.gen.cfg, cfg, &r, v.on_device)
		if !bok {
			return result, false
		}
		lr := cosine_lr(cfg, step)
		v.opt_g.learning_rate, v.opt_d.learning_rate = lr, lr
		s := vocoder_step(v, b.mel, b.real, LOSS_WEIGHTS_DEFAULT, step >= cfg.mel_only_steps, &scope)
		segment_batch_free(&b)
		vals := [11]f64{s.disc, s.disc_mpd, s.disc_mrd, s.gen, s.mel, s.gen_mpd, s.gen_mrd, s.fm_mpd, s.fm_mrd, s.grad_norm_disc, s.grad_norm_gen}
		for x, i in vals {sums[i] += x}
		count += 1
		step += 1

		evaluate := step % cfg.eval_every == 0 || step == cfg.steps
		if evaluate {
			result.val = validate(v, &val, run_dir, step, &scope)
			if !generator_save(&v.gen, model_path, nil, step) {
				return result, false
			}
		}
		stop := cfg.max_seconds > 0 && time.duration_seconds(time.tick_since(session)) >= cfg.max_seconds
		stop ||= cfg.stop_step > 0 && step >= cfg.stop_step
		if step % cfg.log_every == 0 || evaluate || stop || step == cfg.steps {
			n := f64(count)
			row := make([dynamic]f64, context.temp_allocator)
			append(&row, f64(step), f64(step) / f64(n_batches))
			for x in sums {append(&row, x / n)}
			sc := evaluate ? result.val : Scores{-1, -1, -1}
			append(&row, lr, sc.mel, sc.mcd, sc.lsd, train.elapsed_seconds(log^))
			train.run_log_row(log, ..row[:])
			sums = {}
			count = 0
		}
		if step % cfg.checkpoint_every == 0 || stop || step == cfg.steps {
			if !vocoder_checkpoint_save(v, ckpt_g, ckpt_d, step) {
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

vocoder_checkpoint_save :: proc(v: ^Vocoder, path_g, path_d: string, step: int) -> bool {
	return generator_save(&v.gen, path_g, &v.opt_g, step) && discriminators_save(&v.disc, path_d, &v.opt_d, step)
}

// Loads a training checkpoint (both files must be of the same step).
vocoder_checkpoint_load :: proc(path_g, path_d: string, dcfg := DISC_BASE, lr := 5e-4) -> (v: Vocoder, step: int, ok: bool) {
	v.opt_g = adamw_new(lr)
	v.opt_d = adamw_new(lr)
	gs, ds: int
	gok, dok: bool
	v.gen, gs, gok = generator_load(path_g, &v.opt_g)
	if gok {
		v.disc, ds, dok = discriminators_load(path_d, dcfg, &v.opt_d)
	}
	if !gok || !dok || gs != ds {
		if gok {generator_free(&v.gen)}
		if dok {discriminators_free(&v.disc)}
		nn.adam_free(&v.opt_g)
		nn.adam_free(&v.opt_d)
		return {}, 0, false
	}
	v.ml = mel_loss_new(v.gen.cfg)
	return v, gs, true
}

// Held-out utterances with their log-mels, cut to a whole number of frames.
Validation_Set :: struct {
	audio: [][]f64,
	mels:  []dsp.Mel_Spectrogram,
	names: []string,
	cfg:   Vocoder_Config,
	tcfg:  Train_Config,
}

// tcfg.eval_utterances files spread evenly over `files` (sorted by id, so
// over the speakers), each peak-normalised to -3 dB (as Vocos validates) and
// cut to tcfg.eval_seconds. Unreadable files are skipped.
validation_set_make :: proc(files: []string, cfg: Vocoder_Config, tcfg: Train_Config) -> (vs: Validation_Set) {
	n := min(tcfg.eval_utterances, len(files))
	au := make([dynamic][]f64)
	ms := make([dynamic]dsp.Mel_Spectrogram)
	ns := make([dynamic]string)
	max_len := int(tcfg.eval_seconds * f64(cfg.sample_rate)) / cfg.hop * cfg.hop
	for i in 0 ..< n {
		f := files[i * len(files) / n]
		x, ok := load_mono(f, cfg.sample_rate)
		if !ok {continue}
		L := min(len(x), max_len) / cfg.hop * cfg.hop
		if L < cfg.n_fft {
			delete(x)
			continue
		}
		peak := 0.0
		for s in x[:L] {peak = max(peak, abs(s))}
		g := peak > 0 ? math.pow(10, -3.0 / 20) / peak : 1
		y := make([]f64, L)
		for j in 0 ..< L {y[j] = g * x[j]}
		delete(x)
		append(&au, y)
		append(&ms, dsp.log_mel_spectrogram(y, mel_config(cfg)))
		append(&ns, strings.clone(f))
	}
	return {audio = au[:], mels = ms[:], names = ns[:], cfg = cfg, tcfg = tcfg}
}

validation_set_free :: proc(vs: ^Validation_Set) {
	for a in vs.audio {delete(a)}
	for &m in vs.mels {dsp.mel_spectrogram_destroy(&m)}
	for n in vs.names {delete(n)}
	delete(vs.audio)
	delete(vs.mels)
	delete(vs.names)
	vs^ = {}
}

// Copy-synthesis scores of generated audio against the recording, means over
// utterances.
Scores :: struct {
	mel: f64, // mean |log-mel difference|
	mcd: f64, // MCD-DTW of the log-mels (dB; S2's filterbank mel cepstrum, 25 coefficients as S6)
	lsd: f64, // log-spectral distance (dB): per frame the RMS over bins of the difference of 10 log10 |STFT|², mean over frames
}

@(private)
copy_scores :: proc(y, ref_audio: []f64, ref: dsp.Mel_Spectrogram, cfg: Vocoder_Config) -> (s: Scores) {
	mc := mel_config(cfg)
	m := dsp.log_mel_spectrogram(y, mc, context.temp_allocator)
	n := min(m.frames, ref.frames) * ref.n_mels
	for i in 0 ..< n {s.mel += abs(m.data[i] - ref.data[i])}
	s.mel /= f64(max(n, 1))
	s.mcd, _ = dsp.mcd_dtw(m, ref, min(25, ref.n_mels))
	a := dsp.stft(y, mc.stft, context.temp_allocator)
	b := dsp.stft(ref_audio, mc.stft, context.temp_allocator)
	frames := min(a.frames, b.frames)
	for f in 0 ..< frames {
		sq := 0.0
		for k in 0 ..< a.bins {
			pa := abs(a.data[f * a.bins + k])
			pb := abs(b.data[f * b.bins + k])
			d := 10 * math.log10(pa * pa + 1e-10) - 10 * math.log10(pb * pb + 1e-10)
			sq += d * d
		}
		s.lsd += math.sqrt(sq / f64(a.bins))
	}
	s.lsd /= f64(max(frames, 1))
	return
}

// Audio from a log-mel through Griffin-Lim, as S6 synthesises: the
// filterbank's pseudo-inverse, then 64 iterations.
griffin_lim_audio :: proc(mel: dsp.Mel_Spectrogram, cfg: Vocoder_Config, allocator := context.allocator) -> []f64 {
	mc := mel_config(cfg)
	fb := dsp.mel_filterbank(mc.sample_rate, mc.stft.n_fft, mc.n_mels, mc.fmin, mc.fmax, mc.scale, mc.norm, context.temp_allocator)
	pinv, ok := dsp.mel_pseudo_inverse(fb, context.temp_allocator)
	assert(ok)
	mag := dsp.mel_to_magnitude(mel, pinv, fb.bins, context.temp_allocator)
	return dsp.griffin_lim(mag, mel.frames, mc.stft, n_iter = 64, allocator = allocator)
}

// Griffin-Lim on the validation mels: the baseline the vocoder must beat.
// Written once per run folder: baseline.txt and, for the first
// tcfg.eval_samples utterances, reference_<i>.wav and griffinlim_<i>.wav.
@(private)
validation_baseline :: proc(vs: ^Validation_Set, run_dir: string) -> bool {
	path := train.run_file(run_dir, "baseline.txt", context.temp_allocator)
	if os.exists(path) || len(vs.audio) == 0 {
		return true
	}
	sum: Scores
	for m, i in vs.mels {
		y := griffin_lim_audio(m, vs.cfg, context.temp_allocator)
		sc := copy_scores(y, vs.audio[i], m, vs.cfg)
		sum.mel += sc.mel
		sum.mcd += sc.mcd
		sum.lsd += sc.lsd
		if i < vs.tcfg.eval_samples {
			write_wav(run_dir, fmt.tprintf("reference_%d.wav", i), vs.audio[i], vs.cfg.sample_rate)
			write_wav(run_dir, fmt.tprintf("griffinlim_%d.wav", i), y, vs.cfg.sample_rate)
		}
	}
	n := f64(len(vs.mels))
	text := fmt.tprintf("griffin_lim utterances=%d val_mel=%.6f val_mcd=%.4f val_lsd=%.4f\n", len(vs.mels), sum.mel / n, sum.mcd / n, sum.lsd / n)
	fmt.print(text)
	return os.write_entire_file(path, transmute([]u8)text) == nil
}

@(private)
write_wav :: proc(dir, name: string, y: []f64, rate: int) {
	a := audio.audio_make(len(y), 1, rate, context.temp_allocator)
	copy(a.samples, y)
	audio.wav_write(train.run_file(dir, name, context.temp_allocator), a, .PCM16)
}

// Copy synthesis of the validation set: the vocoder's audio from the
// recordings' log-mels, scored against the recordings; the first
// tcfg.eval_samples written as sample_<step>_<i>.wav.
@(private)
validate :: proc(v: ^Vocoder, vs: ^Validation_Set, run_dir: string, step: int, scope: ^t.Graph_Scope) -> (s: Scores) {
	for m, i in vs.mels {
		y := vocode(&v.gen, m, scope, context.temp_allocator)
		sc := copy_scores(y, vs.audio[i], m, vs.cfg)
		s.mel += sc.mel
		s.mcd += sc.mcd
		s.lsd += sc.lsd
		if i < vs.tcfg.eval_samples {
			write_wav(run_dir, fmt.tprintf("sample_%07d_%d.wav", step, i), y, vs.cfg.sample_rate)
		}
	}
	n := f64(max(len(vs.mels), 1))
	return {s.mel / n, s.mcd / n, s.lsd / n}
}

// Audio from a log-mel (frames of the vocoder's features): (frames - 1)·hop
// samples. The generator may be on the CPU or the GPU.
vocode :: proc(g: ^Generator, mel: dsp.Mel_Spectrogram, scope: ^t.Graph_Scope = nil, allocator := context.allocator) -> []f64 {
	local: t.Graph_Scope
	sc := scope
	if sc == nil {sc = &local}
	defer if scope == nil {t.graph_scope_destroy(&local)}
	c := Consts {
		on_device = t.tensor_is_on_device(g.embed.weight),
	}
	defer consts_free(&c)
	T, M := mel.frames, mel.n_mels
	t.graph_begin(sc, no_grad = true)
	x := konst(&c, mel.data, {1, T, M, 1}, T, M)
	y := generator_forward(g, x, &c)
	vals := t.tensor_values(y)
	out := make([]f64, len(vals), allocator)
	copy(out, vals)
	t.graph_end(sc)
	return out
}

// The log-mel of 24 kHz samples with the vocoder's settings.
log_mel_of :: proc(x: []f64, cfg: Vocoder_Config, allocator := context.allocator) -> dsp.Mel_Spectrogram {
	return dsp.log_mel_spectrogram(x, mel_config(cfg), allocator)
}

// The audio files (.wav, .flac, .mp3) under a folder, at any depth, sorted.
Audio_Files :: struct {
	paths: []string,
}

audio_files :: proc(dir: string) -> (f: Audio_Files, ok: bool) {
	list := make([dynamic]string)
	walk :: proc(dir: string, list: ^[dynamic]string) {
		entries, err := os.read_all_directory_by_path(dir, context.temp_allocator)
		if err != nil {return}
		for e in entries {
			if e.type == .Directory {
				walk(e.fullpath, list)
				continue
			}
			ext := strings.to_lower(filepath.ext(e.name), context.temp_allocator)
			if ext == ".wav" || ext == ".flac" || ext == ".mp3" {append(list, strings.clone(e.fullpath))}
		}
	}
	walk(dir, &list)
	slice.sort(list[:])
	return {paths = list[:]}, len(list) > 0
}

audio_files_destroy :: proc(f: ^Audio_Files) {
	for p in f.paths {delete(p)}
	delete(f.paths)
	f^ = {}
}

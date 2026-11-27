package vocoder

import gpu "../../wotan/wotan/gpu"
import l "../../wotan/wotan/linalg"
import nn "../../wotan/wotan/nn"
import t "../../wotan/wotan/tensor"
import dsp "../dsp"
import "core:math"

// Constant tensors made while building a graph (targets, masks, filled
// shapes), moved to the device with the model and freed together after the
// graph ends.
Consts :: struct {
	list:      [dynamic]^t.Tensor,
	on_device: bool,
}

consts_free :: proc(c: ^Consts) {
	for x in c.list {t.tensor_free(x)}
	delete(c.list)
	c.list = nil
}

konst :: proc(c: ^Consts, values: []f64, shape: [4]int, rows, cols: int) -> ^t.Tensor {
	m := l.matrix_new(f64, rows, cols)
	copy(m.data, values)
	x := t.tensor_new(m, false)
	x.shape = shape
	if c.on_device {gpu.to_device(x)}
	append(&c.list, x)
	return x
}

// A constant of `value` shaped as x (a [rows, cols] matrix of the same size).
filled :: proc(c: ^Consts, x: ^t.Tensor, value: f64) -> ^t.Tensor {
	n := t.tensor_numel(x)
	v := make([]f64, n, context.temp_allocator)
	for &e in v {e = value}
	return konst(c, v, x.shape, x.data.rows, x.data.cols)
}

// The generator on log-mels [B, T, n_mels]: audio [B, (T - 1)·hop, 1, 1]
// (the inverse STFT is centred, as torch.istft(center = True)).
generator_forward :: proc(g: ^Generator, mel: ^t.Tensor, c: ^Consts) -> ^t.Tensor {
	cfg := g.cfg
	B, T := mel.shape[0], mel.shape[1]
	d := cfg.dim
	bins := cfg.n_fft / 2 + 1
	ones_col := konst(c, make_filled(B * T, 1), {B * T, 1, 1, 1}, B * T, 1)
	x := nn.conv1d_layer_forward(&g.embed, mel)
	x = nn.layer_norm_layer_forward(&g.ln_in, x)
	for &b in g.blocks {
		h := nn.conv1d_layer_forward(&b.dw, x)
		h = nn.layer_norm_layer_forward(&b.ln, h)
		h = nn.linear_forward(&b.down, t.tensor_gelu(nn.linear_forward(&b.up, h)))
		// per-channel scale: h · (1 ⊗ gamma)
		scale := t.tensor_matmul(ones_col, b.gamma)
		h = t.tensor_mul(t.tensor_as_matrix(h, B * T, d), scale)
		x = t.tensor_add(x, t.tensor_reshape(h, x.shape))
	}
	x = nn.layer_norm_layer_forward(&g.ln_out, x)
	h := t.tensor_as_matrix(nn.linear_forward(&g.head, x), B * T, 2 * bins)
	mag := t.tensor_clamp(t.tensor_exp(t.tensor_slice_cols(h, 0, bins)), 0, 100)
	phase := t.tensor_slice_cols(h, bins, bins)
	re := t.tensor_mul(mag, t.tensor_cos(phase))
	im := t.tensor_mul(mag, t.tensor_sin(phase))
	spec := t.tensor_concat({re, im}, 1)
	frames := t.tensor_reshape(t.tensor_matmul(spec, g.ibasis), {B, T, cfg.n_fft, 1})
	audio := t.tensor_overlap_add(frames, cfg.hop, g.window, center = true)
	L := (T - 1) * cfg.hop
	return t.tensor_reshape(audio, {B, L, 1, 1})
}

@(private)
make_filled :: proc(n: int, value: f64) -> []f64 {
	v := make([]f64, n, context.temp_allocator)
	for &e in v {e = value}
	return v
}

// The mel loss's STFT, filterbank and floor.
Mel_Loss :: struct {
	n_fft, hop: int,
	floor:      f64,
	basis:      ^t.Tensor, // stft_basis(n_fft)
	fb:         ^t.Tensor, // [bins, n_mels]
}

// The log-mel of the features (dsp.MEL_24K with cfg's sizes: Slaney bands,
// magnitude, natural log floored at cfg.mel_floor) as a differentiable op.
mel_loss_new :: proc(cfg: Vocoder_Config) -> Mel_Loss {
	fb := dsp.mel_filterbank(f64(cfg.sample_rate), cfg.n_fft, cfg.n_mels, allocator = context.temp_allocator)
	m := l.matrix_new(f64, fb.bins, cfg.n_mels)
	for mm in 0 ..< cfg.n_mels {
		for k in 0 ..< fb.bins {m.data[k * cfg.n_mels + mm] = fb.weights[mm * fb.bins + k]}
	}
	x := t.tensor_new(m, false)
	x.shape = {fb.bins, cfg.n_mels, 1, 1}
	return {n_fft = cfg.n_fft, hop = cfg.hop, floor = cfg.mel_floor, basis = stft_basis(cfg.n_fft), fb = x}
}

mel_loss_free :: proc(m: ^Mel_Loss) {
	t.tensor_free(m.basis)
	t.tensor_free(m.fb)
	m^ = {}
}

mel_loss_constants :: proc(m: ^Mel_Loss) -> [2]^t.Tensor {
	return {m.basis, m.fb}
}

// The log-mel [B·F, n_mels] of signals [B, L, 1, 1], F = L / hop + 1
// (centred frames, reflect padding).
log_mel :: proc(m: ^Mel_Loss, audio: ^t.Tensor) -> ^t.Tensor {
	mag, _ := stft_magnitude(audio, m.basis, m.n_fft, m.hop)
	mel := t.tensor_matmul(mag, m.fb)
	return t.tensor_log(t.tensor_clamp(mel, m.floor, math.F64_MAX))
}

// |STFT| [B·F, bins] of signals [B, L, 1, 1].
@(private)
stft_magnitude :: proc(audio, basis: ^t.Tensor, n_fft, hop: int) -> (mag: ^t.Tensor, F: int) {
	bins := n_fft / 2 + 1
	spec := stft_conv(audio, basis, n_fft, hop)
	F = spec.shape[1]
	sm := t.tensor_as_matrix(spec, spec.shape[0] * F, 2 * bins)
	re, im := t.tensor_slice_cols(sm, 0, bins), t.tensor_slice_cols(sm, bins, bins)
	power := t.tensor_add(t.tensor_mul(re, re), t.tensor_mul(im, im))
	return t.tensor_sqrt(t.tensor_clamp(power, 1e-18, math.F64_MAX)), F
}

// The centred STFT [B, F, 2·bins] (real parts, then imaginary) of [B, L, 1, 1].
@(private)
stft_conv :: proc(audio, basis: ^t.Tensor, n_fft, hop: int) -> ^t.Tensor {
	padded := t.tensor_pad_time(audio, n_fft / 2, n_fft / 2, .Reflect)
	return t.tensor_conv1d(padded, basis, nil, stride = hop)
}

// The mel loss: mean |log-mel(audio) - target| with target [B·F, n_mels].
mel_loss :: proc(m: ^Mel_Loss, audio, target: ^t.Tensor) -> ^t.Tensor {
	return t.tensor_l1_loss(log_mel(m, audio), target)
}

// The weight g · v / ‖v‖ [out, in, kh, kw] of a weight-normalised conv. The
// result is given the conv's shape in place: a reshape would copy it on the
// GPU, and the discriminators' weights are 41 M values.
@(private)
wn_weight :: proc(c: ^WN_Conv) -> ^t.Tensor {
	out := c.v.shape[0]
	norm := t.tensor_sqrt(t.tensor_sum_dim1(t.tensor_mul(c.v, c.v))) // [out, 1]
	scale := t.tensor_div(c.g, norm)
	w := t.tensor_gate_mul(c.v, scale)
	w.shape = {out, c.c_in, c.kh, c.kw}
	return w
}

// Computes every discriminator weight g · v / ‖v‖ once in the active graph
// scope, for all passes until unbind_disc_weights (before the scope ends).
// Computed in a no-grad scope the weights are constants: passes in a graph
// then give gradients for their input (and the biases) only.
bind_disc_weights :: proc(d: ^Discriminators) {
	bind :: proc(c: ^WN_Conv) {c.w = wn_weight(c)}
	for &p in d.mpd {
		for &c in p.convs {bind(&c)}
		bind(&p.post)
	}
	for &r in d.mrd {
		for s in r.stacks {for &c in s {bind(&c)}}
		bind(&r.post)
	}
}

unbind_disc_weights :: proc(d: ^Discriminators) {
	for &p in d.mpd {
		for &c in p.convs {c.w = nil}
		p.post.w = nil
	}
	for &r in d.mrd {
		for s in r.stacks {for &c in s {c.w = nil}}
		r.post.w = nil
	}
}

@(private)
wn_conv_forward :: proc(c: ^WN_Conv, x: ^t.Tensor) -> ^t.Tensor {
	w := c.w != nil ? c.w : wn_weight(c)
	return t.tensor_conv2d(x, w, c.b, c.stride_h, c.pad_h, stride_w = c.stride_w, pad_w = c.pad_w)
}

// A period discriminator on signals [B, L, 1, 1]: the score map, with every
// layer output after the first (after its leaky ReLU) and the score map
// appended to `feats`.
period_disc_forward :: proc(d: ^Period_Disc, audio: ^t.Tensor, feats: ^[dynamic]^t.Tensor) -> ^t.Tensor {
	B, L := audio.shape[0], audio.shape[1]
	p := d.period
	pad := (p - L % p) % p
	a := audio
	if pad > 0 {a = t.tensor_pad_time(audio, 0, pad, .Reflect)}
	x := t.tensor_reshape(a, {B, 1, (L + pad) / p, p})
	for &c, i in d.convs {
		x = t.tensor_leaky_relu(wn_conv_forward(&c, x), 0.1)
		if i > 0 {append(feats, x)}
	}
	x = wn_conv_forward(&d.post, x)
	append(feats, x)
	return x
}

// A resolution discriminator on signals [B, L, 1, 1]. The signal loses its
// mean and is scaled to a peak of 0.8; its complex spectrogram (real and
// imaginary parts as 2 channels, [B, 2, frames, bins]) is split into
// frequency bands, each through its own conv stack; the stacks' outputs are
// joined along frequency into the last conv. Feature maps as the period
// discriminator. The peak is |x| at the sample the host finds largest, so
// its gradient is that of torch's max().
res_disc_forward :: proc(d: ^Res_Disc, audio: ^t.Tensor, c: ^Consts, feats: ^[dynamic]^t.Tensor) -> ^t.Tensor {
	B, L := audio.shape[0], audio.shape[1]
	bins := d.n_fft / 2 + 1
	a := t.tensor_as_matrix(audio, B, L)
	mean := t.tensor_scale(t.tensor_sum_dim1(a), 1 / f64(L))
	ones := konst(c, make_filled(B * L, 1), {B, L, 1, 1}, B, L)
	xc := t.tensor_sub(a, t.tensor_gate_mul(ones, t.tensor_as_matrix(mean, B, 1)))
	vals := t.tensor_values(xc)
	pick := make([]f64, B * L, context.temp_allocator)
	for b in 0 ..< B {
		best, k := -1.0, 0
		for i in 0 ..< L {
			if v := abs(vals[b * L + i]); v > best {best, k = v, i}
		}
		pick[b * L + k] = vals[b * L + k] < 0 ? -1 : 1
	}
	peak := t.tensor_sum_dim1(t.tensor_mul(xc, konst(c, pick, {B, L, 1, 1}, B, L)))
	eps := konst(c, make_filled(B, 1e-9), {B, 1, 1, 1}, B, 1)
	num := konst(c, make_filled(B, 0.8), {B, 1, 1, 1}, B, 1)
	scale := t.tensor_div(num, t.tensor_add(t.tensor_as_matrix(peak, B, 1), eps))
	xn := t.tensor_reshape(t.tensor_gate_mul(xc, scale), {B, L, 1, 1})

	spec := stft_conv(xn, d.basis, d.n_fft, d.hop) // [B, F, 2·bins]
	F := spec.shape[1]
	sm := t.tensor_as_matrix(spec, B * F, 2 * bins)
	re := t.tensor_reshape(t.tensor_slice_cols(sm, 0, bins), {B, F * bins, 1, 1})
	im := t.tensor_reshape(t.tensor_slice_cols(sm, bins, bins), {B, F * bins, 1, 1})
	x := t.tensor_as_matrix(t.tensor_concat({re, im}, 1), B * 2 * F, bins) // [B, 2, F, bins] as rows of bins

	outs := make([dynamic]^t.Tensor, context.temp_allocator)
	width := 0
	ch := 0
	for band, j in d.bands {
		w := band[1] - band[0]
		xb := t.tensor_reshape(t.tensor_slice_cols(x, band[0], w), {B, 2, F, w})
		for &cv, i in d.stacks[j] {
			xb = t.tensor_leaky_relu(wn_conv_forward(&cv, xb), 0.1)
			if i > 0 {append(feats, xb)}
		}
		ch = xb.shape[1]
		append(&outs, t.tensor_as_matrix(xb, B * ch * F, xb.shape[3]))
		width += xb.shape[3]
	}
	y := t.tensor_reshape(t.tensor_concat(outs[:], 1), {B, ch, F, width})
	y = wn_conv_forward(&d.post, y)
	append(feats, y)
	return y
}

// The loss weights of Vocos.
Loss_Weights :: struct {
	mel: f64, // the mel L1 loss
	mrd: f64, // the resolution discriminators' GAN and feature-matching terms
}

LOSS_WEIGHTS_DEFAULT :: Loss_Weights {
	mel = 45,
	mrd = 0.1,
}

// The losses of one training step (generator and discriminators).
Step_Losses :: struct {
	disc:           f64, // discriminator loss (MPD + mrd · MRD)
	disc_mpd:       f64, // mean over period discriminators of the hinge loss on real and generated audio
	disc_mrd:       f64,
	gen:            f64, // generator loss
	mel:            f64, // mel L1
	gen_mpd:        f64, // mean over period discriminators of the generator's hinge loss
	gen_mrd:        f64,
	fm_mpd:         f64, // feature matching, summed over layers, mean over discriminators
	fm_mrd:         f64,
	grad_norm_disc: f64,
	grad_norm_gen:  f64,
}

// mean(max(0, 1 - sign·x)): the hinge loss on real (sign 1) or generated
// (sign -1) scores, and with sign 1 the generator's.
@(private)
hinge :: proc(c: ^Consts, x: ^t.Tensor, sign: f64) -> ^t.Tensor {
	one := filled(c, x, 1)
	s := sign > 0 ? t.tensor_sub(one, x) : t.tensor_add(one, x)
	return t.tensor_mean(t.tensor_relu(s))
}

// The discriminator loss on real audio and (detached) generated audio:
// Σ_mpd hinge / n_mpd + w.mrd · Σ_mrd hinge / n_mrd.
discriminator_loss :: proc(d: ^Discriminators, real, fake: ^t.Tensor, w: Loss_Weights, c: ^Consts) -> (total, mpd, mrd: ^t.Tensor) {
	feats := make([dynamic]^t.Tensor, context.temp_allocator)
	for &p in d.mpd {
		l := t.tensor_add(hinge(c, period_disc_forward(&p, real, &feats), 1), hinge(c, period_disc_forward(&p, fake, &feats), -1))
		mpd = mpd == nil ? l : t.tensor_add(mpd, l)
	}
	for &r in d.mrd {
		l := t.tensor_add(hinge(c, res_disc_forward(&r, real, c, &feats), 1), hinge(c, res_disc_forward(&r, fake, c, &feats), -1))
		mrd = mrd == nil ? l : t.tensor_add(mrd, l)
	}
	mpd = t.tensor_scale(mpd, 1 / f64(len(d.mpd)))
	mrd = t.tensor_scale(mrd, 1 / f64(len(d.mrd)))
	total = t.tensor_add(mpd, t.tensor_scale(mrd, w.mrd))
	return
}

Gen_Losses :: struct {
	total, mel, mpd, mrd, fm_mpd, fm_mrd: ^t.Tensor,
}

// Every discriminator's feature maps of the real audio (period
// discriminators first), for feature matching. Computed in a no-grad scope
// they keep no graph.
real_features :: proc(d: ^Discriminators, real: ^t.Tensor, c: ^Consts, allocator := context.allocator) -> [][dynamic]^t.Tensor {
	out := make([][dynamic]^t.Tensor, len(d.mpd) + len(d.mrd), allocator)
	for &p, i in d.mpd {
		out[i] = make([dynamic]^t.Tensor, allocator)
		period_disc_forward(&p, real, &out[i])
	}
	for &r, i in d.mrd {
		k := len(d.mpd) + i
		out[k] = make([dynamic]^t.Tensor, allocator)
		res_disc_forward(&r, real, c, &out[k])
	}
	return out
}

// The generator loss: Σ_mpd hinge / n_mpd + w.mrd · Σ_mrd hinge / n_mrd +
// FM_mpd / n_mpd + w.mrd · FM_mrd / n_mrd + w.mel · mel L1, where FM is the
// sum over layers of mean |real features - generated features| (`real_feats`
// from real_features, used as constants).
generator_loss :: proc(d: ^Discriminators, ml: ^Mel_Loss, real_feats: [][dynamic]^t.Tensor, fake, mel_target: ^t.Tensor, w: Loss_Weights, c: ^Consts) -> (L: Gen_Losses) {
	L.mel = mel_loss(ml, fake, mel_target)
	fm :: proc(rf, gf: []^t.Tensor) -> ^t.Tensor {
		s: ^t.Tensor
		for g, i in gf {
			x := t.tensor_l1_loss(g, t.tensor_detach(rf[i]))
			s = s == nil ? x : t.tensor_add(s, x)
		}
		return s
	}
	for &p, i in d.mpd {
		gf := make([dynamic]^t.Tensor, context.temp_allocator)
		score := period_disc_forward(&p, fake, &gf)
		h, f := hinge(c, score, 1), fm(real_feats[i][:], gf[:])
		L.mpd = L.mpd == nil ? h : t.tensor_add(L.mpd, h)
		L.fm_mpd = L.fm_mpd == nil ? f : t.tensor_add(L.fm_mpd, f)
	}
	for &r, i in d.mrd {
		gf := make([dynamic]^t.Tensor, context.temp_allocator)
		score := res_disc_forward(&r, fake, c, &gf)
		h, f := hinge(c, score, 1), fm(real_feats[len(d.mpd) + i][:], gf[:])
		L.mrd = L.mrd == nil ? h : t.tensor_add(L.mrd, h)
		L.fm_mrd = L.fm_mrd == nil ? f : t.tensor_add(L.fm_mrd, f)
	}
	np, nr := 1 / f64(len(d.mpd)), 1 / f64(len(d.mrd))
	L.mpd = t.tensor_scale(L.mpd, np)
	L.fm_mpd = t.tensor_scale(L.fm_mpd, np)
	L.mrd = t.tensor_scale(L.mrd, nr)
	L.fm_mrd = t.tensor_scale(L.fm_mrd, nr)
	L.total = t.tensor_add(
		t.tensor_add(L.mpd, L.fm_mpd),
		t.tensor_add(t.tensor_scale(t.tensor_add(L.mrd, L.fm_mrd), w.mrd), t.tensor_scale(L.mel, w.mel)),
	)
	return
}

/*
The neural vocoder: log-mel frames to 24 kHz audio (Vocos, Siuzdak 2023),
trained with wotan as a GAN against a multi-period and a multi-resolution
discriminator. Guide: docs/vocoder_guide.md.

    log-mel ─► conv1d ─► LayerNorm ─► ConvNeXt blocks ─► LayerNorm ─► linear ─► log magnitude, phase ─► inverse STFT ─► audio
*/
package vocoder

import l "../../wotan/wotan/linalg"
import nn "../../wotan/wotan/nn"
import t "../../wotan/wotan/tensor"
import "core:math"
import "core:math/rand"

Vocoder_Config :: struct {
	sample_rate:  int,
	n_mels:       int,
	n_fft:        int, // the inverse STFT (window n_fft, Hann)
	hop:          int, // samples per mel frame
	dim:          int, // backbone width
	intermediate: int, // ConvNeXt feed-forward width
	layers:       int, // ConvNeXt blocks
	layer_scale:  f64, // initial value of each block's per-channel scale
	mel_floor:    f64, // the log-mel's floor (as the acoustic features)
}

// The published 24 kHz model (charactr/vocos-mel-24khz, 13.5 M parameters)
// on skald's features: 100 mel bands, n_fft 1024, hop 256, as S2's MEL_24K.
VOCODER_BASE :: Vocoder_Config {
	sample_rate  = 24000,
	n_mels       = 100,
	n_fft        = 1024,
	hop          = 256,
	dim          = 512,
	intermediate = 1536,
	layers       = 8,
	layer_scale  = 1.0 / 8,
	mel_floor    = 1e-5,
}

// ConvNeXt block (Liu et al. 2022, 1-D): depthwise conv1d (kernel 7),
// LayerNorm, linear dim -> intermediate, GELU, linear back, times a learnt
// per-channel scale, plus the input.
ConvNeXt_Block :: struct {
	dw:       nn.Conv1dLayer,
	ln:       nn.LayerNormLayer,
	up, down: nn.LinearLayer,
	gamma:    ^t.Tensor, // [1, dim]
}

Generator :: struct {
	cfg:    Vocoder_Config,
	embed:  nn.Conv1dLayer, // n_mels -> dim, kernel 7
	ln_in:  nn.LayerNormLayer,
	blocks: []ConvNeXt_Block,
	ln_out: nn.LayerNormLayer,
	head:   nn.LinearLayer, // dim -> n_fft + 2: log magnitude and phase of n_fft / 2 + 1 bins
	// inverse STFT constants
	ibasis: ^t.Tensor, // [n_fft + 2, n_fft]: real parts, then imaginary parts, to one frame (irfft)
	window: []f64, // periodic Hann, n_fft
}

// A new generator with random weights from core:math/rand (seed it with
// rand.reset), initialised as Vocos: the backbone's convolutions and linear
// layers N(0, 0.02) with zero biases, LayerNorms 1 and 0, the block scales
// cfg.layer_scale, the head as torch.nn.Linear (U(±1/√dim)).
generator_new :: proc(cfg := VOCODER_BASE) -> Generator {
	d := cfg.dim
	g := Generator {
		cfg    = cfg,
		embed  = nn.conv1d_layer_new(cfg.n_mels, d, 7, padding = 3),
		ln_in  = nn.layer_norm_layer_new(d, 1e-6),
		blocks = make([]ConvNeXt_Block, cfg.layers),
		ln_out = nn.layer_norm_layer_new(d, 1e-6),
		head   = nn.linear_layer_new(d, cfg.n_fft + 2),
	}
	trunc_normal(g.embed.weight, 0.02)
	zero(g.embed.bias)
	for &b in g.blocks {
		b = ConvNeXt_Block {
			dw   = nn.conv1d_layer_new(d, d, 7, padding = 3, groups = d),
			ln   = nn.layer_norm_layer_new(d, 1e-6),
			up   = nn.linear_layer_new(d, cfg.intermediate),
			down = nn.linear_layer_new(cfg.intermediate, d),
		}
		trunc_normal(b.dw.weight, 0.02)
		zero(b.dw.bias)
		trunc_normal(b.up.weights, 0.02)
		zero(b.up.bias)
		trunc_normal(b.down.weights, 0.02)
		zero(b.down.bias)
		gm := l.matrix_new(f64, 1, d)
		for &v in gm.data {v = cfg.layer_scale}
		b.gamma = t.tensor_new(gm, true)
	}
	bound := 1 / math.sqrt(f64(d))
	for &v in g.head.weights.data.data {v = rand.float64_range(-bound, bound)}
	for &v in g.head.bias.data.data {v = rand.float64_range(-bound, bound)}

	// irfft of one frame: x[n] = (1/N) Σ_k c_k (Re X_k cos(2πkn/N) - Im X_k sin(2πkn/N)),
	// c_k = 1 for DC and Nyquist, else 2
	N := cfg.n_fft
	bins := N / 2 + 1
	ib := l.matrix_new(f64, 2 * bins, N)
	for k in 0 ..< bins {
		c := k == 0 || k == bins - 1 ? 1.0 : 2.0
		for n in 0 ..< N {
			arg := 2 * math.PI * f64((k * n) % N) / f64(N)
			ib.data[k * N + n] = c * math.cos(arg) / f64(N)
			ib.data[(bins + k) * N + n] = -c * math.sin(arg) / f64(N)
		}
	}
	g.ibasis = t.tensor_new(ib, false)
	g.ibasis.shape = {2 * bins, N, 1, 1}
	g.window = hann_periodic(N)
	return g
}

generator_free :: proc(g: ^Generator) {
	ps := generator_parameters(g, context.temp_allocator)
	for p in ps {t.tensor_free(p)}
	delete(ps)
	t.tensor_free(g.ibasis)
	delete(g.window)
	delete(g.blocks)
	g^ = {}
}

// Every generator parameter in a fixed order (optimizer, device, model files
// and the PyTorch reference tools/ref/vocoder_ref.py).
generator_parameters :: proc(g: ^Generator, allocator := context.allocator) -> [dynamic]^t.Tensor {
	ps := make([dynamic]^t.Tensor, allocator)
	append(&ps, g.embed.weight, g.embed.bias, g.ln_in.gamma, g.ln_in.beta)
	for &b in g.blocks {
		append(&ps, b.dw.weight, b.dw.bias, b.ln.gamma, b.ln.beta, b.up.weights, b.up.bias, b.down.weights, b.down.bias, b.gamma)
	}
	append(&ps, g.ln_out.gamma, g.ln_out.beta, g.head.weights, g.head.bias)
	return ps
}

// The generator's constants that move to the device with its parameters.
generator_constants :: proc(g: ^Generator) -> [1]^t.Tensor {
	return {g.ibasis}
}

parameter_count :: proc(ps: []^t.Tensor) -> int {
	n := 0
	for p in ps {n += t.tensor_numel(p)}
	return n
}

// The discriminators' layout (Vocos: HiFi-GAN's multi-period discriminator
// and a multi-resolution discriminator on complex spectrograms split into
// frequency bands).
Disc_Config :: struct {
	periods:      []int, // multi-period: one discriminator per period
	mpd_channels: []int, // its conv2d widths (kernel (5, 1), stride (3, 1), the last stride 1)
	resolutions:  []int, // multi-resolution: one discriminator per STFT size (hop n_fft / 4)
	bands:        [][2]f64, // frequency bands as fractions of the bins
	mrd_channels: int, // its conv2d widths
}

DISC_BASE := Disc_Config {
	periods      = {2, 3, 5, 7, 11},
	mpd_channels = {32, 128, 512, 1024, 1024},
	resolutions  = {2048, 1024, 512},
	bands        = {{0, 0.1}, {0.1, 0.25}, {0.25, 0.5}, {0.5, 0.75}, {0.75, 1}},
	mrd_channels = 32,
}

// A weight-normalised conv2d (torch.nn.utils.weight_norm, dim 0): the weight
// is g · v / ‖v‖ per output channel.
WN_Conv :: struct {
	v:                ^t.Tensor, // [out, in·kh·kw] (the [out, in, kh, kw] weight's rows)
	g:                ^t.Tensor, // [out, 1]
	b:                ^t.Tensor, // [1, out]
	w:                ^t.Tensor, // the weight bound for the current graph (bind_disc_weights), else nil
	c_in, kh, kw:     int,
	stride_h, stride_w: int,
	pad_h, pad_w:     int,
}

Period_Disc :: struct {
	period: int,
	convs:  []WN_Conv,
	post:   WN_Conv,
}

Res_Disc :: struct {
	n_fft, hop: int,
	basis:      ^t.Tensor, // [2·bins, 1, n_fft]: window·cos rows, then -window·sin (torch.stft)
	bands:      [][2]int, // bin ranges
	stacks:     [][]WN_Conv, // per band
	post:       WN_Conv,
}

Discriminators :: struct {
	cfg: Disc_Config,
	mpd: []Period_Disc,
	mrd: []Res_Disc,
}

// New discriminators with random weights from core:math/rand, initialised as
// torch.nn.Conv2d (U(±1/√fan_in) for weights and biases) with g = ‖v‖.
discriminators_new :: proc(cfg := DISC_BASE) -> Discriminators {
	d := Discriminators {
		cfg = cfg,
		mpd = make([]Period_Disc, len(cfg.periods)),
		mrd = make([]Res_Disc, len(cfg.resolutions)),
	}
	for &p, i in d.mpd {
		p.period = cfg.periods[i]
		p.convs = make([]WN_Conv, len(cfg.mpd_channels))
		c_in := 1
		for &c, j in p.convs {
			last := j == len(p.convs) - 1
			c = wn_conv_new(c_in, cfg.mpd_channels[j], 5, 1, last ? 1 : 3, 1, 2, 0)
			c_in = cfg.mpd_channels[j]
		}
		p.post = wn_conv_new(c_in, 1, 3, 1, 1, 1, 1, 0)
	}
	ch := cfg.mrd_channels
	for &r, i in d.mrd {
		n := cfg.resolutions[i]
		r.n_fft, r.hop = n, n / 4
		bins := n / 2 + 1
		r.basis = stft_basis(n)
		r.bands = make([][2]int, len(cfg.bands))
		r.stacks = make([][]WN_Conv, len(cfg.bands))
		for b, j in cfg.bands {
			r.bands[j] = {int(b[0] * f64(bins)), int(b[1] * f64(bins))}
			s := make([]WN_Conv, 5)
			s[0] = wn_conv_new(2, ch, 3, 9, 1, 1, 1, 4)
			for k in 1 ..= 3 {s[k] = wn_conv_new(ch, ch, 3, 9, 1, 2, 1, 4)}
			s[4] = wn_conv_new(ch, ch, 3, 3, 1, 1, 1, 1)
			r.stacks[j] = s
		}
		r.post = wn_conv_new(ch, 1, 3, 3, 1, 1, 1, 1)
	}
	return d
}

discriminators_free :: proc(d: ^Discriminators) {
	ps := discriminator_parameters(d, context.temp_allocator)
	for p in ps {t.tensor_free(p)}
	delete(ps)
	for &p in d.mpd {delete(p.convs)}
	for &r in d.mrd {
		t.tensor_free(r.basis)
		for s in r.stacks {delete(s)}
		delete(r.stacks)
		delete(r.bands)
	}
	delete(d.mpd)
	delete(d.mrd)
	d^ = {}
}

// Every discriminator parameter in a fixed order: per conv v, g, b; the
// period discriminators, then the resolution discriminators band by band.
discriminator_parameters :: proc(d: ^Discriminators, allocator := context.allocator) -> [dynamic]^t.Tensor {
	ps := make([dynamic]^t.Tensor, allocator)
	add :: proc(ps: ^[dynamic]^t.Tensor, c: ^WN_Conv) {append(ps, c.v, c.g, c.b)}
	for &p in d.mpd {
		for &c in p.convs {add(&ps, &c)}
		add(&ps, &p.post)
	}
	for &r in d.mrd {
		for s in r.stacks {
			for &c in s {add(&ps, &c)}
		}
		add(&ps, &r.post)
	}
	return ps
}

discriminator_constants :: proc(d: ^Discriminators, allocator := context.allocator) -> [dynamic]^t.Tensor {
	cs := make([dynamic]^t.Tensor, allocator)
	for &r in d.mrd {append(&cs, r.basis)}
	return cs
}

@(private)
wn_conv_new :: proc(c_in, c_out, kh, kw, sh, sw, ph, pw: int) -> WN_Conv {
	fan := c_in * kh * kw
	bound := 1 / math.sqrt(f64(fan))
	vm := l.matrix_new(f64, c_out, fan)
	for &x in vm.data {x = rand.float64_range(-bound, bound)}
	gm := l.matrix_new(f64, c_out, 1)
	for o in 0 ..< c_out {
		s := 0.0
		for x in vm.data[o * fan:(o + 1) * fan] {s += x * x}
		gm.data[o] = math.sqrt(s)
	}
	bm := l.matrix_new(f64, 1, c_out)
	for &x in bm.data {x = rand.float64_range(-bound, bound)}
	c := WN_Conv {
		v        = t.tensor_new(vm, true),
		g        = t.tensor_new(gm, true),
		b        = t.tensor_new(bm, true),
		c_in     = c_in,
		kh       = kh,
		kw       = kw,
		stride_h = sh,
		stride_w = sw,
		pad_h    = ph,
		pad_w    = pw,
	}
	c.v.shape = {c_out, fan, 1, 1}
	c.g.shape = {c_out, 1, 1, 1}
	c.b.shape = {1, c_out, 1, 1}
	return c
}

// The STFT as a strided conv1d basis [2·bins, 1, n] (periodic Hann):
// rows k give Re X_k = Σ x w cos, rows bins + k give Im X_k = -Σ x w sin.
stft_basis :: proc(n: int) -> ^t.Tensor {
	bins := n / 2 + 1
	w := hann_periodic(n)
	defer delete(w)
	m := l.matrix_new(f64, 2 * bins, n)
	for k in 0 ..< bins {
		for i in 0 ..< n {
			arg := 2 * math.PI * f64((k * i) % n) / f64(n)
			m.data[k * n + i] = w[i] * math.cos(arg)
			m.data[(bins + k) * n + i] = -w[i] * math.sin(arg)
		}
	}
	x := t.tensor_new(m, false)
	x.shape = {2 * bins, 1, n, 1}
	return x
}

hann_periodic :: proc(n: int, allocator := context.allocator) -> []f64 {
	w := make([]f64, n, allocator)
	for &v, i in w {v = 0.5 - 0.5 * math.cos(2 * math.PI * f64(i) / f64(n))}
	return w
}

// N(0, std²) truncated to ±2 (torch.nn.init.trunc_normal_ with its default
// absolute bounds).
@(private)
trunc_normal :: proc(x: ^t.Tensor, std: f64) {
	for &v in x.data.data {
		for {
			v = std * rand.norm_float64()
			if abs(v) <= 2 {break}
		}
	}
}

@(private)
zero :: proc(x: ^t.Tensor) {
	if x == nil {return}
	for &v in x.data.data {v = 0}
}

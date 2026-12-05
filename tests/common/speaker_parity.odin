package common

import gpu "../../wotan/wotan/gpu"
import nn "../../wotan/wotan/nn"
import t "../../wotan/wotan/tensor"
import speaker "../../skald/speaker"
import "core:math"

// The tiny configuration of tools/ref/speaker_ref.py (the feature settings
// are the base ones; the model sees closed-form log-mels).
SPEAKER_TINY :: speaker.Encoder_Config {
	sample_rate = 16000,
	n_fft       = 512,
	win_length  = 400,
	hop         = 160,
	n_mels      = 5,
	mel_floor   = 1e-5,
	level_db    = -30,
	hidden      = 6,
	layers      = 3,
	embed       = 4,
	frames      = 7,
}

SPEAKER_PARITY_N :: 3
SPEAKER_PARITY_M :: 4
SPEAKER_PARITY_STEPS :: 5
SPEAKER_PARITY_LR :: 1e-3

// The integer-hash weights of speaker_ref.py: parameter k, element i =
// a (2 u - 1), u = ((i 2654435761 + k 40503 + 12345) mod 2^32) / 2^32, with
// a = 1 for the LSTM, 2 for the linear weight, 0.1 for its bias; the
// similarity scale and offset stay 10 and -5.
speaker_parity_model :: proc() -> speaker.Encoder {
	e := speaker.encoder_new(SPEAKER_TINY)
	ps := speaker.encoder_parameters(&e, context.temp_allocator)
	n_lstm := 3 * SPEAKER_TINY.layers
	for k in 0 ..< n_lstm + 2 {
		a := k < n_lstm ? 1.0 : (k == n_lstm ? 2.0 : 0.1)
		for &x, i in ps[k].data.data {
			u := f64((u64(i) * 2654435761 + u64(k) * 40503 + 12345) % 4294967296) / 4294967296
			x = a * (2 * u - 1)
		}
	}
	return e
}

// The closed-form batch [N·M, frames, n_mels] of speaker_ref.py.
speaker_parity_batch :: proc(on_device: bool) -> ^t.Tensor {
	N, M := SPEAKER_PARITY_N, SPEAKER_PARITY_M
	B, T, F := N * M, SPEAKER_TINY.frames, SPEAKER_TINY.n_mels
	v := make([]f64, B * T * F, context.temp_allocator)
	for b in 0 ..< B {
		s, u := f64(b / M), f64(b % M)
		for i in 0 ..< T {
			for m in 0 ..< F {
				fi, fm := f64(i), f64(m)
				v[(b * T + i) * F + m] = math.sin(0.3 * fi + 0.7 * fm + 1.1 * s + 0.37 * u) + 0.5 * math.cos(0.9 * fi * (s + 1) + fm)
			}
		}
	}
	c := speaker.Consts{}
	x := speaker.konst(&c, v, {B, T, F, 1}, B * T, F)
	delete(c.list)
	if on_device {gpu.to_device(x)}
	return x
}

Speaker_Parity_Result :: struct {
	embed: [4]f64, // embeddings before training: sum, sum of squares, first and last value
	loss:  f64, // of the first step
	grads: [dynamic]f64, // of the first step: per parameter sum, sum of squares
	train: [2 * SPEAKER_PARITY_STEPS]f64, // per step: loss, gradient norm
}

speaker_parity_run :: proc(e: ^speaker.Encoder) -> (r: Speaker_Parity_Result) {
	on_device := speaker.encoder_on_device(e)
	x := speaker_parity_batch(on_device)
	defer t.tensor_free(x)
	scope: t.Graph_Scope
	defer t.graph_scope_destroy(&scope)
	{
		c := speaker.Consts {
			on_device = on_device,
		}
		t.graph_begin(&scope, no_grad = true)
		y := t.tensor_values(speaker.encoder_forward(e, x, &c))
		for v in y {
			r.embed[0] += v
			r.embed[1] += v * v
		}
		r.embed[2], r.embed[3] = y[0], y[len(y) - 1]
		t.graph_end(&scope)
		speaker.consts_free(&c)
	}
	opt := speaker.encoder_optimizer(e, SPEAKER_PARITY_LR)
	defer nn.adam_free(&opt)
	for step in 0 ..< SPEAKER_PARITY_STEPS {
		s := speaker.encoder_step(e, &opt, x, SPEAKER_PARITY_N, SPEAKER_PARITY_M, &scope, step == 0 ? &r.grads : nil)
		if step == 0 {r.loss = s.loss}
		r.train[2 * step], r.train[2 * step + 1] = s.loss, s.grad_norm
	}
	return
}

// The largest differences from the reference: embeddings, losses and
// gradient norms relative to themselves; each gradient sum relative to the
// parameter's gradient size, each sum of squares relative to itself.
Speaker_Parity_Diff :: struct {
	embed, loss, grads, train: f64,
	worst_grad:                int,
	counts_ok:                 bool,
}

speaker_parity_compare :: proc(r: ^Speaker_Parity_Result) -> (d: Speaker_Parity_Diff) {
	rel :: proc(a, b: f64) -> f64 {return abs(a - b) / max(abs(b), 1e-300)}
	for x, i in r.embed {d.embed = max(d.embed, rel(x, REF_SPEAKER_EMBED[i]))}
	d.loss = rel(r.loss, REF_SPEAKER_LOSS[0])
	d.counts_ok = len(r.grads) == len(REF_SPEAKER_GRADS)
	if !d.counts_ok {return}
	for i := 0; i < len(REF_SPEAKER_GRADS); i += 2 {
		ref := REF_SPEAKER_GRADS[i:]
		scale := abs(ref[0]) + math.sqrt(ref[1])
		e1 := abs(r.grads[i] - ref[0]) / scale
		e2 := abs(r.grads[i + 1] - ref[1]) / ref[1]
		// the similarity offset's gradient is zero in exact arithmetic (adding
		// the same value to every logit leaves the softmax unchanged): both
		// sides give rounding noise, which must stay below 1e-15
		if ref[1] < 1e-30 {
			e1, e2 = abs(r.grads[i]) < 1e-15 ? 0 : 1, 0
		}
		if e := max(e1, e2); e > d.grads {
			d.grads = e
			d.worst_grad = i
		}
	}
	for x, i in r.train {d.train = max(d.train, rel(x, REF_SPEAKER_TRAIN[i]))}
	return
}

// The verification scores of speaker_ref.py: 40 target and 60 non-target
// scores, one non-target score equal to a target score.
speaker_eer_scores :: proc() -> (same, other: []f64) {
	same = make([]f64, 40, context.temp_allocator)
	other = make([]f64, 60, context.temp_allocator)
	for &v, i in same {v = 0.9 - 0.05 * f64(i % 7) + 0.01 * math.sin(f64(i))}
	for &v, i in other {v = 0.3 + 0.4 * math.sin(1.7 * f64(i))}
	other[5] = same[3]
	return
}

// The 16 kHz test signal of speaker_ref.py: 2000 samples of near-silence,
// one second of a modulated 220 Hz tone plus 1700 Hz, 2000 samples of zeros.
speaker_feature_signal :: proc() -> []f64 {
	SR :: 16000
	x := make([]f64, SR + 4000, context.temp_allocator)
	for i in 0 ..< 2000 {x[i] = 1e-4 * math.sin(0.01 * f64(i))}
	for n in 0 ..< SR {
		fn := f64(n)
		x[2000 + n] = 0.3 * math.sin(2 * math.PI * 220 * fn / SR) * (0.6 + 0.4 * math.sin(2 * math.PI * 3 * fn / SR)) + 0.05 * math.sin(2 * math.PI * 1700 * fn / SR)
	}
	return x
}

// Reference values: tools/ref/speaker_ref.py. REF_SPEAKER_EMBED: sum, sum of
// squares, first and last value of the embeddings; REF_SPEAKER_GRADS: per
// parameter (encoder_parameters order) sum and sum of squares of the first
// step's gradient after the 0.01 scaling; REF_SPEAKER_TRAIN: per step loss
// and gradient norm; REF_SPEAKER_EER: rate and threshold of the scores of
// speaker_eer_scores; REF_SPEAKER_TRIM and REF_SPEAKER_MEL_STATS: the
// features of speaker_feature_signal (frames, sum, sum of squares, [0][0],
// [last][last], [10][7]).
// python tools/ref/speaker_ref.py (torch 2.1.0, librosa, sklearn; float64)
REF_SPEAKER_EMBED := [?]f64{14.800171123940261, 11.999282167357057, 0.40362890142311253, 0.7242546898451078}
REF_SPEAKER_LOSS := [?]f64{0.9286622394154903}
REF_SPEAKER_GRADS := [?]f64{0.6153852267285865, 0.5484904988996502, -0.40330470022210885, 0.06368397737269149, 0.6672364955397765, 0.32284787073606125, -0.980536434944786, 1.0216254981352977, -0.01707455653595208, 0.39788443078605606, 1.1478645538431058, 1.6739507975094698, 0.35480918581086235, 1.7645934188527441, -0.04837851312395791, 1.0409746958057988, 0.138349602742171, 3.006318715470336, 0.08776274716068899, 0.7282849557089903, -1.1247170288387525, 2.0603550914216933, -8.428654957804468e-05, 7.104222439772184e-09, 2.7755575615628914e-19, 7.703719777548944e-38}
REF_SPEAKER_TRAIN := [?]f64{0.9286622394154903, 3.553731835381366, 0.8844397340624472, 3.8275362415812713, 0.8400842494520905, 3.040840461681526, 0.8062186354295876, 2.624225553386923, 0.7768169642181261, 2.335376428833885}
REF_SPEAKER_EER := [?]f64{0.16666666666666666, 0.6492106050044183}
REF_SPEAKER_TRIM :: [2]int{1760, 18400}
REF_SPEAKER_MEL_STATS := [?]f64{105.0, -41877.99604272014, 446007.73036185076, -10.358530347200757, -11.512925464970229, -9.600529397475267}

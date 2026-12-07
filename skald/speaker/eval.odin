package speaker

import t "../../wotan/wotan/tensor"
import dsp "../dsp"
import "core:math"
import "core:slice"

// Where the windows of an utterance of `frames` frames start: every
// cfg.frames / 2 frames while a whole window fits, plus one ending at the last
// frame if the last frames are not covered yet. A shorter utterance has one
// window (padded, see embed_utterances).
window_starts :: proc(frames, T: int, allocator := context.allocator) -> []int {
	out := make([dynamic]int, allocator)
	if frames <= T {
		append(&out, 0)
		return out[:]
	}
	step := max(T / 2, 1)
	s := 0
	for ; s + T <= frames; s += step {append(&out, s)}
	if out[len(out) - 1] + T < frames {append(&out, frames - T)}
	return out[:]
}

// Embeddings [len(mels)][embed] of whole utterances (log-mels of the
// encoder's features): the mean of the embeddings of each utterance's
// windows (window_starts; frames past the end of a short utterance are
// log(mel_floor), silence), divided by its length. The windows run through
// the encoder `batch` at a time, on the device the encoder is on.
embed_utterances :: proc(e: ^Encoder, mels: []dsp.Mel_Spectrogram, scope: ^t.Graph_Scope = nil, batch := 256, allocator := context.allocator) -> [][]f64 {
	local: t.Graph_Scope
	sc := scope
	if sc == nil {sc = &local}
	defer if scope == nil {t.graph_scope_destroy(&local)}
	T, M, E := e.cfg.frames, e.cfg.n_mels, e.cfg.embed
	silence := math.ln(e.cfg.mel_floor)

	Window :: struct {
		utt, start: int,
	}
	windows := make([dynamic]Window, context.temp_allocator)
	for m, u in mels {
		for s in window_starts(m.frames, T, context.temp_allocator) {append(&windows, Window{u, s})}
	}
	sums := make([][]f64, len(mels), allocator)
	for &s in sums {s = make([]f64, E, allocator)}
	x := make([]f64, batch * T * M, context.temp_allocator)
	for lo := 0; lo < len(windows); lo += batch {
		hi := min(lo + batch, len(windows))
		n := hi - lo
		for w, b in windows[lo:hi] {
			m := mels[w.utt]
			for f in 0 ..< T {
				row := x[(b * T + f) * M:][:M]
				if w.start + f < m.frames {
					copy(row, m.data[(w.start + f) * M:][:M])
				} else {
					for &v in row {v = silence}
				}
			}
		}
		c := Consts {
			on_device = encoder_on_device(e),
		}
		t.graph_begin(sc, no_grad = true)
		xt := konst(&c, x[:n * T * M], {n, T, M, 1}, n * T, M)
		emb := t.tensor_values(encoder_forward(e, xt, &c))
		for w, b in windows[lo:hi] {
			for k in 0 ..< E {sums[w.utt][k] += emb[b * E + k]}
		}
		t.graph_end(sc)
		consts_free(&c)
	}
	for s in sums {
		norm := 0.0
		for v in s {norm += v * v}
		norm = math.sqrt(norm)
		if norm > 0 {for &v in s {v /= norm}}
	}
	return sums
}

// The equal error rate of verification scores: `same` holds the scores of
// target pairs (same speaker), `other` those of non-target pairs. The ROC
// is traced over every distinct score (as sklearn.metrics.roc_curve with
// drop_intermediate=False); the EER is where the miss rate 1 - TPR crosses
// the false-alarm rate FPR, interpolated linearly between the two ROC points
// around the crossing. Returns the EER (a fraction) and the threshold there
// (interpolated the same way).
eer :: proc(same, other: []f64) -> (rate, threshold: f64) {
	if len(same) == 0 || len(other) == 0 {
		return -1, 0
	}
	Score :: struct {
		v:      f64,
		target: bool,
	}
	all := make([]Score, len(same) + len(other), context.temp_allocator)
	for v, i in same {all[i] = {v, true}}
	for v, i in other {all[len(same) + i] = {v, false}}
	slice.sort_by(all, proc(a, b: Score) -> bool {return a.v > b.v})
	P, N := f64(len(same)), f64(len(other))
	// ROC points after each group of equal scores, starting at (0, 0)
	prev_fpr, prev_fnr, prev_thr := 0.0, 1.0, math.INF_F64
	tp, fp := 0.0, 0.0
	for i := 0; i < len(all); {
		thr := all[i].v
		for i < len(all) && all[i].v == thr {
			if all[i].target {tp += 1} else {fp += 1}
			i += 1
		}
		fpr, fnr := fp / N, 1 - tp / P
		if fnr <= fpr {
			// the crossing lies between the previous point and this one
			d0, d1 := prev_fnr - prev_fpr, fnr - fpr // d0 > 0 >= d1
			a := d0 / (d0 - d1)
			rate = prev_fpr + a * (fpr - prev_fpr)
			threshold = math.is_inf(prev_thr) ? thr : prev_thr + a * (thr - prev_thr)
			return rate, threshold
		}
		prev_fpr, prev_fnr, prev_thr = fpr, fnr, thr
	}
	return prev_fpr, prev_thr
}

// Verification scores of all pairs of utterances: the cosine of their
// embeddings (rows of unit length), as target pairs (same speaker) and
// non-target pairs; with `cross_session`, target pairs only of different
// chapters (recording sessions).
Pair_Scores :: struct {
	same, other: [dynamic]f64,
}

pair_scores_destroy :: proc(p: ^Pair_Scores) {
	delete(p.same)
	delete(p.other)
	p^ = {}
}

pair_scores :: proc(emb: [][]f64, speakers: []int, chapters: []string, cross_session: bool) -> (p: Pair_Scores) {
	p.same = make([dynamic]f64)
	p.other = make([dynamic]f64)
	for i in 0 ..< len(emb) {
		for j in i + 1 ..< len(emb) {
			s := 0.0
			for k in 0 ..< len(emb[i]) {s += emb[i][k] * emb[j][k]}
			if speakers[i] == speakers[j] {
				if !cross_session || chapters[i] != chapters[j] {append(&p.same, s)}
			} else {
				append(&p.other, s)
			}
		}
	}
	return
}

// Verification against enrolment data, as a consent check does it: each
// speaker's first `enrol` utterances (in the given order) are averaged into
// its enrolment embedding, and its remaining utterances, in consecutive
// groups of `group` averaged, are its test samples (a group left over at the
// end is dropped). Every test sample is scored (cosine) against every
// enrolment: a target trial against its own speaker's, a non-target trial
// against the others'. Speakers with fewer than enrol + group utterances
// take no part. `emb` rows are of unit length; averages are normalised.
enrolment_scores :: proc(emb: [][]f64, speakers: []int, enrol, group: int) -> (p: Pair_Scores) {
	p.same = make([dynamic]f64)
	p.other = make([dynamic]f64)
	if len(emb) == 0 || enrol < 1 || group < 1 {return}
	D := len(emb[0])
	n_spk := 0
	for s in speakers {n_spk = max(n_spk, s + 1)}
	by := make([][dynamic]int, n_spk, context.temp_allocator)
	for s, i in speakers {
		if by[s] == nil {by[s] = make([dynamic]int, context.temp_allocator)}
		append(&by[s], i)
	}
	mean :: proc(emb: [][]f64, rows: []int, D: int) -> []f64 {
		m := make([]f64, D, context.temp_allocator)
		for i in rows {for v, k in emb[i] {m[k] += v}}
		n := 0.0
		for v in m {n += v * v}
		n = math.sqrt(n)
		if n > 0 {for &v in m {v /= n}}
		return m
	}
	enrolments := make([dynamic][]f64, context.temp_allocator)
	owners := make([dynamic]int, context.temp_allocator)
	Test :: struct {
		e:       []f64,
		speaker: int,
	}
	tests := make([dynamic]Test, context.temp_allocator)
	for rows, s in by {
		if len(rows) < enrol + group {continue}
		append(&enrolments, mean(emb, rows[:enrol], D))
		append(&owners, s)
		for g := enrol; g + group <= len(rows); g += group {
			append(&tests, Test{mean(emb, rows[g:g + group], D), s})
		}
	}
	for t in tests {
		for e, j in enrolments {
			c := 0.0
			for v, k in t.e {c += v * e[k]}
			if owners[j] == t.speaker {append(&p.same, c)} else {append(&p.other, c)}
		}
	}
	return
}

// The miss rate at a false-acceptance rate of at most `far`: trials are
// accepted above the threshold, the lowest non-target score that lets at
// most floor(far · non-targets) non-target trials through. Returns the
// fraction of target trials at or below it, and the threshold.
miss_rate_at :: proc(same, other: []f64, far: f64) -> (miss, threshold: f64) {
	if len(same) == 0 || len(other) == 0 {
		return -1, 0
	}
	sorted := make([]f64, len(other), context.temp_allocator)
	copy(sorted, other)
	slice.sort_by(sorted, proc(a, b: f64) -> bool {return a > b})
	k := min(int(math.floor(far * f64(len(other)))), len(other) - 1)
	threshold = sorted[k]
	n := 0
	for v in same {n += v <= threshold ? 1 : 0}
	return f64(n) / f64(len(same)), threshold
}

package acoustic

import "core:math"

// The alignment prior of Badlani et al. 2022: frame t of T (1-based) puts
// probability BetaBinomial(k; n = S - 1, a = w·t, b = w·(T + 1 - t)) on
// symbol k, which favours the diagonal. Returns log(prior + 1e-8),
// [T, S] row-major, allocated.
alignment_log_prior :: proc(T, S: int, w := 1.0, allocator := context.allocator) -> []f64 {
	out := make([]f64, T * S, allocator)
	n := f64(S - 1)
	lbeta :: proc(a, b: f64) -> f64 {
		la, _ := math.lgamma(a)
		lb, _ := math.lgamma(b)
		lab, _ := math.lgamma(a + b)
		return la + lb - lab
	}
	for t in 0 ..< T {
		a := w * f64(t + 1)
		b := w * f64(T - t)
		lb_ab := lbeta(a, b)
		for k in 0 ..< S {
			kf := f64(k)
			ln1, _ := math.lgamma(n + 1)
			ln2, _ := math.lgamma(kf + 1)
			ln3, _ := math.lgamma(n - kf + 1)
			log_pmf := ln1 - ln2 - ln3 + lbeta(kf + a, n - kf + b) - lb_ab
			out[t * S + k] = math.ln(math.exp(log_pmf) + 1e-8)
		}
	}
	return out
}

// Monotonic alignment search (the `mas_width1` of RAD-TTS and FastPitch)
// over log attention scores [T, S] (row-major): the monotonic path from
// (0, 0) to (T - 1, S - 1) that moves one frame at a time and stays on a
// symbol or advances by one, maximising the summed scores. Ties prefer
// advancing. Returns the frames of each symbol (durations, summing to T),
// allocated. Needs T >= S for every symbol to get a frame.
monotonic_alignment :: proc(log_attn: []f64, T, S: int, allocator := context.allocator) -> []int {
	assert(len(log_attn) == T * S && T >= 1 && S >= 1)
	log_p := make([]f64, T * S, context.temp_allocator)
	defer delete(log_p, context.temp_allocator)
	prev := make([]i32, T * S, context.temp_allocator)
	defer delete(prev, context.temp_allocator)
	for j in 0 ..< S {
		log_p[j] = j == 0 ? log_attn[0] : math.inf_f64(-1)
	}
	for i in 1 ..< T {
		for j in 0 ..< S {
			best, from := log_p[(i - 1) * S + j], j
			if j >= 1 && log_p[(i - 1) * S + j - 1] >= best {
				best, from = log_p[(i - 1) * S + j - 1], j - 1
			}
			log_p[i * S + j] = log_attn[i * S + j] + best
			prev[i * S + j] = i32(from)
		}
	}
	dur := make([]int, S, allocator)
	j := S - 1
	for i := T - 1; i >= 0; i -= 1 {
		dur[j] += 1
		if i > 0 {
			j = int(prev[i * S + j])
		}
	}
	return dur
}

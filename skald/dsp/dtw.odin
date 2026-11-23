package dsp

import "core:math"

// Dynamic time warping of two feature sequences x (n x dim) and y (m x dim),
// both row-major [frame * dim + d], with Euclidean frame distances and the
// steps (1, 1), (0, 1), (1, 0) at equal weight, as librosa.sequence.dtw.
// Returns the accumulated cost of the best full alignment and the path from
// (0, 0) to (n - 1, m - 1). Ties prefer the diagonal, then (0, 1), then (1, 0).
dtw :: proc(x: []f64, n: int, y: []f64, m: int, dim: int, allocator := context.allocator) -> (cost: f64, path: [][2]int) {
	assert(len(x) == n * dim && len(y) == m * dim)
	if n == 0 || m == 0 {
		return math.inf_f64(1), make([][2]int, 0, allocator)
	}
	// D and step indices on an (n + 1) x (m + 1) grid with an infinite border
	W := m + 1
	D := make([]f64, (n + 1) * W, context.temp_allocator)
	defer delete(D, context.temp_allocator)
	steps := make([]u8, (n + 1) * W, context.temp_allocator)
	defer delete(steps, context.temp_allocator)
	for &v in D {
		v = math.inf_f64(1)
	}
	D[1 * W + 1] = frame_distance(x, y, 0, 0, dim)
	STEP := [3][2]int{{1, 1}, {0, 1}, {1, 0}}
	for i in 1 ..= n {
		for j in 1 ..= m {
			c := frame_distance(x, y, i - 1, j - 1, dim)
			for s in 0 ..< 3 {
				v := D[(i - STEP[s][0]) * W + j - STEP[s][1]] + c
				if v < D[i * W + j] {
					D[i * W + j] = v
					steps[i * W + j] = u8(s)
				}
			}
		}
	}
	cost = D[n * W + m]
	rev := make([dynamic][2]int, context.temp_allocator)
	defer delete(rev)
	i, j := n - 1, m - 1
	append(&rev, [2]int{i, j})
	for i != 0 || j != 0 {
		s := steps[(i + 1) * W + j + 1]
		i -= STEP[s][0]
		j -= STEP[s][1]
		if i < 0 || j < 0 {
			break
		}
		append(&rev, [2]int{i, j})
	}
	path = make([][2]int, len(rev), allocator)
	for p, k in rev {
		path[len(rev) - 1 - k] = p
	}
	return cost, path
}

@(private)
frame_distance :: #force_inline proc(x, y: []f64, i, j, dim: int) -> f64 {
	s := 0.0
	for d in 0 ..< dim {
		v := x[i * dim + d] - y[j * dim + d]
		s += v * v
	}
	return math.sqrt(s)
}

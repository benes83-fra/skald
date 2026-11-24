package data

import "base:runtime"
import "core:math"
import "core:slice"

// How a dataset is split into training and validation utterances.
Split_Mode :: enum u8 {
	By_Utterance, // each utterance by the hash of its id
	By_Speaker, // all utterances of a speaker together, by the hash of the speaker
}

// Splits the prepared utterances (indices into ds.utterances) into training
// and validation: an utterance or speaker goes to validation when the FNV-1a
// hash of its id or speaker name, modulo 10,000, is below val_percent * 100.
// The split depends only on the names, not on the order or on other
// utterances.
dataset_split :: proc(ds: ^Dataset, mode: Split_Mode, val_percent: f64, allocator := context.allocator) -> (training, validation: [dynamic]int) {
	training = make([dynamic]int, allocator)
	validation = make([dynamic]int, allocator)
	cut := u32(math.round(val_percent * 100))
	for u, i in ds.utterances {
		key := mode == .By_Speaker ? u.speaker : u.id
		if fnv1a(key) % 10000 < cut {
			append(&validation, i)
		} else {
			append(&training, i)
		}
	}
	return
}

fnv1a :: proc(s: string) -> u32 {
	h: u32 = 2166136261
	for c in transmute([]u8)s {
		h ~= u32(c)
		h *= 16777619
	}
	return h
}

// Length-bucketed batching. Each epoch the utterances are shuffled, cut into
// windows of max_size * bucket utterances, each window is sorted by length
// and cut into batches greedily (adding an utterance must keep batch size
// times the longest utterance within max_frames, and the size within
// max_size), and the batches are shuffled. Utterances shorter than min_frames
// or longer than max_utt_frames (when > 0) are left out.
Batch_Config :: struct {
	max_frames:     int, // padded mel frames per batch
	max_size:       int, // utterances per batch
	bucket:         int, // batches per sorting window
	min_frames:     int,
	max_utt_frames: int,
	seed:           u64,
}

BATCH_DEFAULT :: Batch_Config {
	max_frames     = 12000,
	max_size       = 32,
	bucket         = 32,
	min_frames     = 0,
	max_utt_frames = 0,
	seed           = 1,
}

// The batches of one epoch: batch b is order[starts[b]:starts[b + 1]],
// indices into ds.utterances.
Batch_Plan :: struct {
	order:  []int,
	starts: []int,
}

batch_plan_destroy :: proc(p: ^Batch_Plan, allocator := context.allocator) {
	delete(p.order, allocator)
	delete(p.starts, allocator)
	p^ = {}
}

batch_count :: proc(p: Batch_Plan) -> int {
	return max(len(p.starts) - 1, 0)
}

batch_indices :: proc(p: Batch_Plan, b: int) -> []int {
	return p.order[p.starts[b]:p.starts[b + 1]]
}

// The batches of epoch `epoch` over `indices` (see Batch_Config). The plan
// depends only on the indices, their lengths, the configuration and the
// epoch, so a resumed run gets the same batches.
epoch_batches :: proc(ds: ^Dataset, indices: []int, cfg: Batch_Config, epoch: int, allocator := context.allocator) -> Batch_Plan {
	order := make([dynamic]int, allocator)
	for i in indices {
		f := ds.utterances[i].frames
		if f < cfg.min_frames || (cfg.max_utt_frames > 0 && f > cfg.max_utt_frames) {
			continue
		}
		append(&order, i)
	}
	rng := Split_Mix{state = cfg.seed ~ (u64(epoch) * 0x9e3779b97f4a7c15)}
	shuffle(&rng, order[:])

	frames_of := proc(ds: ^Dataset, i: int) -> int {return ds.utterances[i].frames}
	window := max(cfg.max_size * cfg.bucket, 1)
	batches := make([dynamic][2]int, context.temp_allocator) // [start, end) into order
	defer delete(batches)
	for lo := 0; lo < len(order); lo += window {
		w := order[lo:min(lo + window, len(order))]
		// sort by length, ties by index, so the result does not depend on the sort
		context.user_ptr = ds
		slice.sort_by(w, proc(a, b: int) -> bool {
			d := (^Dataset)(context.user_ptr)
			fa, fb := d.utterances[a].frames, d.utterances[b].frames
			return fa < fb || (fa == fb && a < b)
		})
		start := 0
		for j in 0 ..< len(w) {
			size := j - start + 1
			if size > 1 && (size > cfg.max_size || size * frames_of(ds, w[j]) > cfg.max_frames) {
				append(&batches, [2]int{lo + start, lo + j})
				start = j
			}
		}
		append(&batches, [2]int{lo + start, lo + len(w)})
	}
	if len(order) == 0 {
		clear(&batches)
	}
	shuffle(&rng, batches[:])

	plan := Batch_Plan {
		order  = make([]int, len(order), allocator),
		starts = make([]int, len(batches) + 1, allocator),
	}
	at := 0
	for b, k in batches {
		plan.starts[k] = at
		at += copy(plan.order[at:], order[b[0]:b[1]])
	}
	plan.starts[len(batches)] = at
	delete(order)
	return plan
}

// A padded batch, ready for tensors (float32 and int32, row-major). Values
// beyond an utterance's length are 0 (SYMBOL_PAD for symbols); the masks are
// 1 on real frames and symbols and 0 on padding.
Batch :: struct {
	size, frames, n_symbols, n_mels: int,
	mel:                             []f32, // [size, frames, n_mels]
	f0, energy:                      []f32, // [size, frames]
	frame_mask:                      []f32, // [size, frames]
	symbols:                         []i32, // [size, n_symbols]
	symbol_mask:                     []f32, // [size, n_symbols]
	frame_lengths, symbol_lengths:   []int,
	speakers:                        []int, // speaker indices
	utterances:                      []int, // indices into ds.utterances
	allocator:                       runtime.Allocator,
}

batch_destroy :: proc(b: ^Batch) {
	context.allocator = b.allocator
	delete(b.mel)
	delete(b.f0)
	delete(b.energy)
	delete(b.frame_mask)
	delete(b.symbols)
	delete(b.symbol_mask)
	delete(b.frame_lengths)
	delete(b.symbol_lengths)
	delete(b.speakers)
	delete(b.utterances)
	b^ = {}
}

// Reads and pads the utterances `indices`. False if a record cannot be read.
batch_load :: proc(ds: ^Dataset, indices: []int, allocator := context.allocator) -> (b: Batch, ok: bool) {
	B := len(indices)
	T, S := 0, 0
	for i in indices {
		T = max(T, ds.utterances[i].frames)
		S = max(S, ds.utterances[i].n_symbols)
	}
	M := ds.n_mels
	context.allocator = allocator
	b = Batch {
		size           = B,
		frames         = T,
		n_symbols      = S,
		n_mels         = M,
		mel            = make([]f32, B * T * M),
		f0             = make([]f32, B * T),
		energy         = make([]f32, B * T),
		frame_mask     = make([]f32, B * T),
		symbols        = make([]i32, B * S),
		symbol_mask    = make([]f32, B * S),
		frame_lengths  = make([]int, B),
		symbol_lengths = make([]int, B),
		speakers       = make([]int, B),
		utterances     = slice.clone(indices),
		allocator      = allocator,
	}
	for i, k in indices {
		f, fok := read_features(ds, i, context.temp_allocator)
		if !fok {
			batch_destroy(&b)
			return {}, false
		}
		defer features_destroy(&f)
		copy(b.mel[k * T * M:], f.mel)
		copy(b.f0[k * T:], f.f0)
		copy(b.energy[k * T:], f.energy)
		for t in 0 ..< f.frames {
			b.frame_mask[k * T + t] = 1
		}
		for s, j in f.symbols {
			b.symbols[k * S + j] = i32(s)
			b.symbol_mask[k * S + j] = 1
		}
		b.frame_lengths[k] = f.frames
		b.symbol_lengths[k] = len(f.symbols)
		b.speakers[k] = ds.utterances[i].speaker_index
	}
	return b, true
}

// Mean and standard deviation of F0 (Hz, over voiced frames) and energy
// (over all frames), from the sums stored in the manifest.
Feature_Stats :: struct {
	f0_mean, f0_std:         f64,
	energy_mean, energy_std: f64,
	voiced, frames:          int,
}

// Statistics over the utterances `indices`; speaker >= 0 restricts them to
// one speaker index.
dataset_stats :: proc(ds: ^Dataset, indices: []int, speaker := -1) -> (s: Feature_Stats) {
	f0_sum, f0_sq, e_sum, e_sq: f64
	for i in indices {
		u := ds.utterances[i]
		if speaker >= 0 && u.speaker_index != speaker {
			continue
		}
		s.voiced += u.voiced
		s.frames += u.frames
		f0_sum += u.f0_sum
		f0_sq += u.f0_sq
		e_sum += u.energy_sum
		e_sq += u.energy_sq
	}
	if s.voiced > 0 {
		s.f0_mean = f0_sum / f64(s.voiced)
		s.f0_std = math.sqrt(max(f0_sq / f64(s.voiced) - s.f0_mean * s.f0_mean, 0))
	}
	if s.frames > 0 {
		s.energy_mean = e_sum / f64(s.frames)
		s.energy_std = math.sqrt(max(e_sq / f64(s.frames) - s.energy_mean * s.energy_mean, 0))
	}
	return
}

// SplitMix64: a small, fixed random generator, so shuffles stay the same
// across Odin versions.
Split_Mix :: struct {
	state: u64,
}

split_mix_next :: proc(r: ^Split_Mix) -> u64 {
	r.state += 0x9e3779b97f4a7c15
	z := r.state
	z = (z ~ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ~ (z >> 27)) * 0x94d049bb133111eb
	return z ~ (z >> 31)
}

// Fisher-Yates shuffle with Lemire-free modulo (the bias is below 2^-40 for
// the sizes here).
shuffle :: proc(r: ^Split_Mix, a: []$T) {
	for i := len(a) - 1; i > 0; i -= 1 {
		j := int(split_mix_next(r) % u64(i + 1))
		a[i], a[j] = a[j], a[i]
	}
}

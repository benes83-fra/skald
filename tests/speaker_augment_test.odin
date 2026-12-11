package main

import data "../skald/data"
import t "../wotan/wotan/tensor"
import dsp "../skald/dsp"
import speaker "../skald/speaker"
import "core:fmt"
import "core:math"
import "core:os"
import "core:path/filepath"

// The S9 augmentation without data: the generated noise mels must match the
// log-mel statistics of real white and brown noise per band, and the training
// batches with augmentation are reproducible, with their unaugmented windows
// equal to the batches without. The checks against real speech are in
// data_tests (speaker_augment_data_test).
speaker_augment_test :: proc() {
	fmt.println("speaker_augment_test: generated noise against real noise; augmented training batches")
	cfg := speaker.ENCODER_BASE
	mc := speaker.mel_config(cfg)
	sr := f64(cfg.sample_rate)
	F := cfg.n_mels
	a := speaker.augmenter_make(cfg)
	defer speaker.augmenter_destroy(&a)
	r := data.Split_Mix{42}

	// generated noise against real noise, per band: mean (up to a common
	// offset) and spread of the log-mel
	{
		frames := 2000
		for beta in ([]f64{0, 2}) {
			x := make([]f64, frames * cfg.hop, context.temp_allocator)
			for &v in x {v = aug_gauss(&r)}
			if beta > 0 {x = aug_coloured(x, sr, beta)}
			real_mel := dsp.log_mel_spectrogram(x, mc, context.temp_allocator)
			gen := make([]f64, frames * F, context.temp_allocator)
			speaker.augment_noise_mel(&a, beta, frames, &r, gen)
			for &v in gen {v = math.ln(max(v, 1e-30))}
			rm, rs := aug_band_stats(real_mel.data[2 * F:(real_mel.frames - 2) * F], F)
			gm, gs := aug_band_stats(gen, F)
			offset := 0.0
			for m in 0 ..< F {offset += (rm[m] - gm[m]) / f64(F)}
			mean_err, spread_err := 0.0, 0.0
			for m in 0 ..< F {
				mean_err = max(mean_err, abs(rm[m] - gm[m] - offset) * AUG_DB)
				spread_err = max(spread_err, abs(rs[m] - gs[m]) * AUG_DB)
			}
			check(mean_err < 1 && spread_err < 1, "noise beta %v: band means differ by up to %.2f dB, spreads by %.2f dB", beta, mean_err, spread_err)
			fmt.printfln("    generated noise (beta %v) against real noise: band shape within %.2f dB, band spread within %.2f dB", beta, mean_err, spread_err)
		}
	}

	augment_batch_check()
}

// Training batches with augmentation on the generated corpus: reproducible
// from the seeds, about half of the windows augmented, the others exactly the
// windows of the batch without augmentation.
@(private = "file")
augment_batch_check :: proc() {
	tmp, terr := os.make_directory_temp("", "skald_speaker_test_*", context.allocator)
	if terr != nil {
		check(false, "cannot create a temporary folder")
		return
	}
	defer {
		os.remove_all(tmp)
		delete(tmp)
	}
	src := filepath.join({tmp, "src"}, context.temp_allocator) or_else ""
	cache_dir := filepath.join({tmp, "cache"}, context.temp_allocator) or_else ""
	if !write_speaker_corpus(src) {
		check(false, "cannot write the generated corpus")
		return
	}
	cfg := SPEAKER_AUGMENT_TINY
	if _, ok := speaker.cache_build(src, cache_dir, cfg, threads = 2); !ok {
		check(false, "cache_build failed")
		return
	}
	c, cok := speaker.cache_open(cache_dir)
	if !cok {
		check(false, "cache_open failed")
		return
	}
	defer speaker.cache_close(&c)
	caches := []^speaker.Cache{&c}
	pool := speaker.speaker_pool_make(caches, cfg.frames, 4)
	defer speaker.speaker_pool_destroy(&pool)
	aug := speaker.augmenter_make(cfg)
	defer speaker.augmenter_destroy(&aug)
	N, M, T, F := 3, 4, cfg.frames, cfg.n_mels
	load :: proc(pool: ^speaker.Speaker_Pool, cfg: speaker.Encoder_Config, N, M: int, aug: ^speaker.Augmenter, seed: u64) -> []f64 {
		r := data.Split_Mix{7}
		ar := data.Split_Mix{seed}
		x, ok := speaker.batch_load(pool, cfg, N, M, &r, false, aug, &ar)
		check(ok, "batch_load failed")
		if !ok {return nil}
		v := aug_clone(x.data.data)
		t.tensor_free(x)
		return v
	}
	plain := load(&pool, cfg, N, M, nil, 0)
	first := load(&pool, cfg, N, M, &aug, 11)
	again := load(&pool, cfg, N, M, &aug, 11)
	other := load(&pool, cfg, N, M, &aug, 12)
	if plain == nil || first == nil || again == nil || other == nil {return}
	repeat := true
	for v, i in first {repeat &&= v == again[i]}
	differs := false
	for v, i in first {differs ||= v != other[i]}
	untouched := 0
	for w in 0 ..< N * M {
		same := true
		for i in w * T * F ..< (w + 1) * T * F {same &&= first[i] == plain[i]}
		untouched += same ? 1 : 0
	}
	check(repeat && differs, "same seeds give the same batch %v, another augmentation seed a different one %v", repeat, differs)
	check(untouched >= 2 && untouched <= N * M - 2, "%d of %d windows untouched at p = 0.5", untouched, N * M)
	fmt.printfln("    batches: reproducible, %d of %d windows untouched at p = 0.5 and equal to the batch without augmentation", untouched, N * M)
}

// The tiny encoder settings of the generated corpus with 40 bands.
SPEAKER_AUGMENT_TINY :: speaker.Encoder_Config {
	sample_rate = 16000,
	n_fft       = 512,
	win_length  = 400,
	hop         = 160,
	n_mels      = 40,
	mel_floor   = 1e-5,
	level_db    = -30,
	hidden      = 6,
	layers      = 3,
	embed       = 4,
	frames      = 7,
}

@(private = "file")
AUG_DB :: 20 / math.LN10

@(private = "file")
aug_band_stats :: proc(L: []f64, F: int) -> (mean, spread: []f64) {
	mean = make([]f64, F, context.temp_allocator)
	spread = make([]f64, F, context.temp_allocator)
	n := f64(len(L) / F)
	for v, i in L {mean[i % F] += v / n}
	for v, i in L {spread[i % F] += (v - mean[i % F]) * (v - mean[i % F]) / n}
	for &s in spread {s = math.sqrt(s)}
	return
}

@(private = "file")
aug_gauss :: proc(r: ^data.Split_Mix) -> f64 {
	u := (f64(data.split_mix_next(r) >> 11) + 0.5) / (1 << 53)
	v := (f64(data.split_mix_next(r) >> 11) + 0.5) / (1 << 53)
	return math.sqrt(-2 * math.ln(u)) * math.cos(2 * math.PI * v)
}

@(private = "file")
aug_clone :: proc(x: []f64) -> []f64 {
	y := make([]f64, len(x), context.temp_allocator)
	copy(y, x)
	return y
}

@(private = "file")
aug_fft_size :: proc(n: int) -> int {
	m := 1
	for m < n {m *= 2}
	return m
}

// x filtered with the zero-phase gains of the n/2 + 1 bins of an n-point
// FFT (n >= len(x)).
@(private = "file")
aug_filter :: proc(x: []f64, n: int, gains: []f64) -> []f64 {
	p := dsp.rfft_plan_make(n, context.temp_allocator)
	buf := make([]f64, n, context.temp_allocator)
	copy(buf, x)
	X := make([]complex128, n / 2 + 1, context.temp_allocator)
	dsp.rfft(p, buf, X)
	for &v, k in X {v *= complex(gains[k], 0)}
	dsp.irfft(p, X, buf)
	return buf[:len(x)]
}

// Noise of power spectrum ∝ 1/f^beta (flat below 100 Hz), as the augmenter's.
@(private = "file")
aug_coloured :: proc(x: []f64, sr, beta: f64) -> []f64 {
	n := aug_fft_size(len(x))
	gains := make([]f64, n / 2 + 1, context.temp_allocator)
	for &g, k in gains {g = math.pow(max(f64(k) * sr / f64(n), 100) / 1000, -beta / 2)}
	return aug_filter(x, n, gains)
}

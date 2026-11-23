package main

import audio "../skald/audio"
import "core:fmt"
import "core:math"
import "core:os"

// Reference values: python tools/ref/audio_ref.py (scipy 1.10.0, soundfile
// 0.14.0 / libsndfile, librosa 0.10.2.post1, pyloudnorm 0.2.0). The fixtures in
// tests/data/audio/ are written by the same script.

// WAV fixtures as soundfile reads them (float64): rate, channels, frames,
// sum x, sum x^2, sum (i mod 97) x
REF_WAV_PCM16_MONO := [?]f64{24000.0, 1.0, 1000.0, 6.498046875, 161.40202505141497, 50.87158203125}
REF_WAV_PCM16_STEREO := [?]f64{24000.0, 2.0, 1000.0, 3.89874267578125, 200.28653976134956, -162.92001342773438}
REF_WAV_PCM24_STEREO := [?]f64{24000.0, 2.0, 1000.0, 3.899064540863037, 200.29880804943474, -162.90995490550995}
REF_WAV_PCM24_EXT_MONO := [?]f64{44100.0, 1.0, 1000.0, 5.848716378211975, 130.7435325235732, 45.80416750907898}
REF_WAV_PCM32_MONO := [?]f64{24000.0, 1.0, 1000.0, 6.498639469500631, 161.41176858263083, 50.8965800460428}
REF_WAV_FLOAT32_STEREO := [?]f64{24000.0, 2.0, 1000.0, 3.8991835134802386, 200.29880711083814, -162.90435586415697}
REF_WAV_PCM16_INFO := [?]f64{24000.0, 1.0, 1000.0, 6.498046875, 161.40202505141497, 50.87158203125}

// scipy.signal.resample_poly: len, sums, samples at RS_PICK (all samples if short)
RS_PICK := [?]int{0, 1, 2, 3, 50, 333, -4, -3, -2, -1}
REF_RS_44K_24K := [?]f64{2400.0, 0.03332303237946563, 387.4051367791267, -214.1608315320785, 0.18708513669382323, 0.2984314672189856, 0.2506516996975954, 0.29844946192880056, -0.35935936447094535, 0.4942983611223174, -0.268991682857511, -0.28060913178551883, -0.41969967659994384, -0.2291418185853806}
REF_RS_16K_24K := [?]f64{2402.0, 0.26826211420894097, 386.7742165036837, -193.88013317473093, 0.16309959443820973, 0.2496608629395333, 0.28594386454142834, 0.29942566408674987, -0.35523106265019666, 0.4942359175715766, -0.4270693915976697, -0.21967608625145874, 0.1630995944382325, 0.1158686496805042}
REF_RS_24K_16K := [?]f64{1600.0, 0.03126877452107918, 257.81789181037567, 6.170055456864432, 0.1749920941861304, 0.27440604910045935, 0.2962303361894649, 0.07546580281909017, 0.13488862243536373, 0.24297815107259926, -0.03255749281867376, -0.2607276286394975, -0.30236667993814786, -0.3565051875437133}
REF_RS_44K_24K_SHORT := [?]f64{6.0, 1.233201471575606, 0.31752714260876475, 2.488761510509268, 0.1849515597359164, 0.30245198019109776, 0.24472764146287151, 0.3077939849019391, 0.19290923373229574, 0.00036707155148538867}

// pyloudnorm Meter(rate).integrated_loudness
REF_LUFS_STEREO_24K :: -9.592121642606852
REF_LUFS_MONO_44K :: -10.531820261815703

// librosa.effects.trim / split on trim_signal(24000)
REF_TRIM := [3][2]int{{11264, 43520}, {11264, 56320}, {11264, 56320}}
REF_SPLIT_20 := [?]int{11264, 32256, 43008, 43520}
REF_SPLIT_40 := [?]int{11264, 32256, 39936, 56320}
REF_SPLIT_60 := [?]int{11264, 32256, 39936, 56320}

AUDIO_FIXTURES :: "tests/data/audio/"

// The closed-form test signal of tools/ref/audio_ref.py.
test_signal :: proc(n, sr: int, allocator := context.allocator) -> []f64 {
	x := make([]f64, n, allocator)
	r := f64(sr)
	for i in 0 ..< n {
		t := f64(i)
		v := 0.5 * math.sin(2 * math.PI * 440 * t / r)
		v += 0.25 * math.sin(2 * math.PI * 3100 * t / r + 0.3)
		v += 0.1 * math.sin(2 * math.PI * 7000 * t / r + 1.1)
		if sr > 30000 {
			v += 0.1 * math.sin(2 * math.PI * 15000 * t / r + 0.5)
		}
		x[i] = v
	}
	return x
}

// Sequential sums in the order of the reference script.
signal_sums :: proc(x: []f64) -> (s, s2, sw: f64) {
	for v, i in x {
		s += v
		s2 += v * v
		sw += f64(i % 97) * v
	}
	return
}

mono_audio :: proc(x: []f64, sr: int) -> audio.Audio {
	a := audio.audio_make(len(x), 1, sr)
	copy(a.samples, x)
	return a
}

// WAV files written by scipy and libsndfile (PCM 16/24/32, float32,
// WAVE_FORMAT_EXTENSIBLE, LIST/INFO) decode to exactly the samples soundfile reads.
wav_read_test :: proc() {
	fmt.println("wav_read_test: WAV fixtures from scipy and libsndfile decode to soundfile's samples")
	Case :: struct {
		name:   string,
		ref:    []f64,
		format: audio.Sample_Format,
	}
	cases := [?]Case {
		{"pcm16_mono", REF_WAV_PCM16_MONO[:], .PCM16},
		{"pcm16_stereo", REF_WAV_PCM16_STEREO[:], .PCM16},
		{"pcm24_stereo", REF_WAV_PCM24_STEREO[:], .PCM24},
		{"pcm24_ext_mono", REF_WAV_PCM24_EXT_MONO[:], .PCM24},
		{"pcm32_mono", REF_WAV_PCM32_MONO[:], .PCM32},
		{"float32_stereo", REF_WAV_FLOAT32_STEREO[:], .Float32},
		{"pcm16_info", REF_WAV_PCM16_INFO[:], .PCM16},
	}
	matched := 0
	for c in cases {
		path := fmt.tprintf("%s%s.wav", AUDIO_FIXTURES, c.name)
		a, err := audio.wav_read(path)
		if err != .None {
			check(false, "%s: wav_read failed: %v", c.name, err)
			continue
		}
		defer audio.audio_destroy(&a)
		s, s2, sw := signal_sums(a.samples)
		same :=
			f64(a.sample_rate) == c.ref[0] &&
			f64(a.channels) == c.ref[1] &&
			f64(audio.frame_count(a)) == c.ref[2] &&
			s == c.ref[3] &&
			s2 == c.ref[4] &&
			sw == c.ref[5]
		check(same, "%s: got %d Hz, %d ch, %d frames, sums %v %v %v", c.name, a.sample_rate, a.channels, audio.frame_count(a), s, s2, sw)
		check(a.format == c.format, "%s: format %v, expected %v", c.name, a.format, c.format)
		if same && a.format == c.format {
			matched += 1
		}
	}

	a, err := audio.wav_read(AUDIO_FIXTURES + "pcm16_info.wav")
	if err == .None {
		defer audio.audio_destroy(&a)
		title, _ := audio.info_get(a, "INAM")
		artist, _ := audio.info_get(a, "IART")
		comment, _ := audio.info_get(a, "ICMT")
		check(title == "skald test" && artist == "skald" && comment == "odd", "INFO: title %q, artist %q, comment %q", title, artist, comment)
	}
	_, missing := audio.wav_read(AUDIO_FIXTURES + "no_such_file.wav")
	check(missing == .File_Read_Failed, "missing file gives %v", missing)
	_, not_wav := audio.wav_decode(transmute([]u8)string("RIFF\x04\x00\x00\x00AVI "))
	check(not_wav == .Not_A_Wav_File, "non-WAV data gives %v", not_wav)
	fmt.printfln("    %d/%d fixtures match soundfile exactly; INFO metadata read", matched, len(cases))
}

// Decode -> encode gives back the original file byte for byte (scipy's and
// libsndfile's layouts), and encode -> decode is exact for every format.
wav_round_trip_test :: proc() {
	fmt.println("wav_round_trip_test: WAV decode/encode round trips are bit-exact")
	names := [?]string{"pcm16_mono", "pcm16_stereo", "pcm24_stereo", "pcm32_mono", "float32_stereo", "pcm16_info"}
	identical := 0
	for name in names {
		path := fmt.tprintf("%s%s.wav", AUDIO_FIXTURES, name)
		original, read_err := os.read_entire_file(path, context.allocator)
		if read_err != nil {
			check(false, "%s: cannot read the fixture", name)
			continue
		}
		defer delete(original)
		a, err := audio.wav_decode(original)
		if err != .None {
			check(false, "%s: decode failed: %v", name, err)
			continue
		}
		defer audio.audio_destroy(&a)
		encoded := audio.wav_encode(a, a.format)
		defer delete(encoded)
		same := len(encoded) == len(original)
		if same {
			for b, i in encoded {
				if b != original[i] {
					same = false
					break
				}
			}
		}
		check(same, "%s: re-encoded file differs from the original (%d vs %d bytes)", name, len(encoded), len(original))
		if same {
			identical += 1
		}
	}

	// The extensible fixture is rewritten in the plain layout; samples stay exact.
	ext, ext_err := audio.wav_read(AUDIO_FIXTURES + "pcm24_ext_mono.wav")
	if ext_err == .None {
		defer audio.audio_destroy(&ext)
		bytes := audio.wav_encode(ext, .PCM24)
		defer delete(bytes)
		back, err := audio.wav_decode(bytes)
		defer audio.audio_destroy(&back)
		check(err == .None && samples_equal(back.samples, ext.samples), "pcm24_ext_mono: samples change in a round trip")
	} else {
		check(false, "pcm24_ext_mono: read failed: %v", ext_err)
	}

	// Every format, stereo, odd frame count (24-bit data needs a pad byte),
	// metadata, through a file on disk.
	src := audio.audio_make(7, 2, 22050)
	defer audio.audio_destroy(&src)
	audio.info_set(&src, "ISFT", "skald")
	audio.info_set(&src, "ICMT", "synthetic")
	os.make_directory("build")
	formats := [?]audio.Sample_Format{.PCM16, .PCM24, .PCM32, .Float32}
	exact := 0
	for f in formats {
		scale := f == .PCM16 ? 32768.0 : f == .PCM24 ? 8388608.0 : f == .PCM32 ? 2147483648.0 : 1.0
		for i in 0 ..< len(src.samples) {
			v := math.sin(f64(i) * 1.3) * 0.9
			src.samples[i] = f == .Float32 ? f64(f32(v)) : math.round(v * scale) / scale
		}
		src.samples[0] = -1 // the most negative code of every format
		path := "build/wav_round_trip_test.wav"
		if audio.wav_write(path, src, f) != .None {
			check(false, "%v: wav_write failed", f)
			continue
		}
		back, err := audio.wav_read(path)
		if err != .None {
			check(false, "%v: wav_read of the written file failed: %v", f, err)
			continue
		}
		defer audio.audio_destroy(&back)
		comment, _ := audio.info_get(back, "ICMT")
		ok := back.format == f && back.channels == 2 && back.sample_rate == 22050 && samples_equal(back.samples, src.samples) && comment == "synthetic"
		check(ok, "%v: file round trip is not exact", f)
		if ok {
			exact += 1
		}
	}
	os.remove("build/wav_round_trip_test.wav")

	// Rounding ties to even and clipping at full scale.
	clip := audio.audio_make(5, 1, 8000)
	defer audio.audio_destroy(&clip)
	copy(clip.samples, []f64{1.0, -1.5, 2.5 / 32768, 3.5 / 32768, -2.5 / 32768})
	bytes := audio.wav_encode(clip, .PCM16)
	defer delete(bytes)
	codes: [5]i16
	for i in 0 ..< 5 {
		codes[i] = i16(u16(bytes[44 + 2 * i]) | u16(bytes[45 + 2 * i]) << 8)
	}
	check(codes == [5]i16{32767, -32768, 2, 4, -2}, "PCM16 rounding and clipping: %v", codes)

	fmt.printfln("    %d/%d fixtures re-encode byte-identical; %d/%d formats exact through a file; ties round to even, full scale clips", identical, len(names), exact, len(formats))
}

samples_equal :: proc(a, b: []f64) -> bool {
	if len(a) != len(b) {
		return false
	}
	for v, i in a {
		if v != b[i] {
			return false
		}
	}
	return true
}

// The resampler equals scipy.signal.resample_poly (Kaiser window, beta 5) on
// 44.1 -> 24, 16 -> 24 and 24 -> 16 kHz, and on an input shorter than the filter.
resample_test :: proc() {
	fmt.println("resample_test: polyphase resampler against scipy.signal.resample_poly")
	Case :: struct {
		name:          string,
		rate, n, to:   int,
		ref:           []f64,
	}
	cases := [?]Case {
		{"44.1 -> 24 kHz", 44100, 4410, 24000, REF_RS_44K_24K[:]},
		{"16 -> 24 kHz", 16000, 1601, 24000, REF_RS_16K_24K[:]},
		{"24 -> 16 kHz", 24000, 2400, 16000, REF_RS_24K_16K[:]},
		{"44.1 -> 24 kHz, 10 samples", 44100, 10, 24000, REF_RS_44K_24K_SHORT[:]},
	}
	worst := 0.0
	for c in cases {
		x := test_signal(c.n, c.rate)
		defer delete(x)
		a := mono_audio(x, c.rate)
		defer audio.audio_destroy(&a)
		y, ok := audio.resample(a, c.to)
		if !ok {
			check(false, "%s: resample failed", c.name)
			continue
		}
		defer audio.audio_destroy(&y)
		n := len(y.samples)
		if f64(n) != c.ref[0] || y.sample_rate != c.to {
			check(false, "%s: %d samples at %d Hz, expected %v", c.name, n, y.sample_rate, c.ref[0])
			continue
		}
		s, s2, sw := signal_sums(y.samples)
		d := max(abs(s - c.ref[1]), abs(s2 - c.ref[2]) / c.ref[2], abs(sw - c.ref[3]) / max(1, abs(c.ref[3])))
		if n > 400 {
			for idx, k in RS_PICK {
				i := idx < 0 ? n + idx : idx
				d = max(d, abs(y.samples[i] - c.ref[4 + k]))
			}
		} else {
			for i in 0 ..< n {
				d = max(d, abs(y.samples[i] - c.ref[4 + i]))
			}
		}
		check(d <= 1e-12, "%s: differs from scipy by %.2e", c.name, d)
		worst = max(worst, d)
	}

	// Channels are resampled independently.
	x := test_signal(882, 44100)
	defer delete(x)
	st := audio.audio_make(882, 2, 44100)
	defer audio.audio_destroy(&st)
	for v, i in x {
		st.samples[2 * i] = v
		st.samples[2 * i + 1] = -0.5 * v
	}
	ys, _ := audio.resample(st, 24000)
	defer audio.audio_destroy(&ys)
	ym := audio.resample_poly(x, 80, 147)
	defer delete(ym)
	stereo_ok := audio.frame_count(ys) == len(ym)
	for v, i in ym {
		if !stereo_ok {
			break
		}
		// scaling by -0.5 is exact in floating point, so the right channel is too
		stereo_ok = ys.samples[2 * i] == v && ys.samples[2 * i + 1] == -0.5 * v
	}
	check(stereo_ok, "stereo resampling differs from per-channel resampling")
	fmt.printfln("    4 cases, max difference to scipy %.1e (sums relative); stereo = per channel", worst)
}

// Integrated loudness equals pyloudnorm (BS.1770-4) on stereo 24 kHz and mono
// 44.1 kHz signals with a gated quiet stretch; normalisation hits its targets.
loudness_test :: proc() {
	fmt.println("loudness_test: BS.1770-4 integrated loudness against pyloudnorm; peak, RMS and normalisation")
	// stereo 24 kHz: L = signal, R = 0.5 signal; thirds at gain 1, 0.001, 0.3
	sr := 24000
	x := loudness_signal(3 * sr, sr)
	defer delete(x)
	st := audio.audio_make(len(x), 2, sr)
	defer audio.audio_destroy(&st)
	for v, i in x {
		st.samples[2 * i] = v
		st.samples[2 * i + 1] = 0.5 * v
	}
	l1, ok1 := audio.integrated_loudness(st)
	check(ok1 && abs(l1 - REF_LUFS_STEREO_24K) <= 1e-9, "stereo 24 kHz: %v LUFS, pyloudnorm %v", l1, REF_LUFS_STEREO_24K)

	m := loudness_signal(int(2.5 * 44100), 44100)
	defer delete(m)
	ma := mono_audio(m, 44100)
	defer audio.audio_destroy(&ma)
	l2, ok2 := audio.integrated_loudness(ma)
	check(ok2 && abs(l2 - REF_LUFS_MONO_44K) <= 1e-9, "mono 44.1 kHz: %v LUFS, pyloudnorm %v", l2, REF_LUFS_MONO_44K)

	check(audio.normalize_loudness(&ma, -23), "normalize_loudness failed")
	l3, _ := audio.integrated_loudness(ma)
	check(abs(l3 - -23) <= 1e-9, "after normalising to -23 LUFS: %v", l3)

	short := audio.audio_make(100, 1, 24000)
	defer audio.audio_destroy(&short)
	_, ok_short := audio.integrated_loudness(short)
	check(!ok_short, "loudness of 100 samples should be undefined")
	silent := audio.audio_make(24000, 1, 24000)
	defer audio.audio_destroy(&silent)
	l_sil, ok_sil := audio.integrated_loudness(silent)
	check(ok_sil && math.is_inf(l_sil, -1), "silence: %v LUFS, expected -inf", l_sil)
	check(!audio.normalize_loudness(&silent, -23) && !audio.normalize_peak(&silent, -1), "normalising silence should fail")

	// a full-scale sine over whole periods: peak 0 dB, RMS -3.0103 dB
	sine := audio.audio_make(2400, 1, 24000)
	defer audio.audio_destroy(&sine)
	for i in 0 ..< 2400 {
		sine.samples[i] = math.sin(2 * math.PI * f64(i) / 48 + 0.25)
	}
	rms := audio.rms_db(sine)
	check(abs(rms - 10 * math.log10(0.5)) <= 1e-12, "sine RMS %v dB", rms)
	check(audio.normalize_peak(&sine, -6), "normalize_peak failed")
	check(abs(audio.peak_db(sine) - -6) <= 1e-12, "peak after normalising to -6 dB: %v", audio.peak_db(sine))
	fmt.printfln("    stereo 24 kHz %.6f LUFS (diff %.1e), mono 44.1 kHz %.6f LUFS (diff %.1e); normalised to -23 LUFS: %.12f", l1, abs(l1 - REF_LUFS_STEREO_24K), l2, abs(l2 - REF_LUFS_MONO_44K), l3)
}

loudness_signal :: proc(n, sr: int, allocator := context.allocator) -> []f64 {
	x := test_signal(n, sr, allocator)
	third := n / 3
	for i in third ..< 2 * third {
		x[i] *= 0.001
	}
	for i in 2 * third ..< n {
		x[i] *= 0.3
	}
	return x
}

// Silence trimming and splitting give librosa.effects.trim/split's intervals.
trim_test :: proc() {
	fmt.println("trim_test: silence trimming and splitting against librosa.effects.trim/split")
	sr := 24000
	parts := [?][2]f64{{0.5, 0}, {0.8, 1}, {0.4, 0}, {0.6, 0.1}, {0.3, 0}}
	total := 0
	for p in parts {
		total += int(p[0] * f64(sr))
	}
	a := audio.audio_make(total, 1, sr)
	defer audio.audio_destroy(&a)
	pos := 0
	for p in parts {
		n := int(p[0] * f64(sr))
		if p[1] > 0 {
			seg := test_signal(n, sr)
			defer delete(seg)
			for v, i in seg {
				a.samples[pos + i] = v * p[1]
			}
		}
		pos += n
	}
	for i in 0 ..< total {
		a.samples[i] += 1e-5 * math.sin(f64(i) * 0.37)
	}

	splits := [3][]int{REF_SPLIT_20[:], REF_SPLIT_40[:], REF_SPLIT_60[:]}
	top := [3]f64{20, 40, 60}
	for k in 0 ..< 3 {
		params := audio.DEFAULT_SILENCE
		params.top_db = top[k]
		s, e := audio.trim_range(a, params)
		check(s == REF_TRIM[k][0] && e == REF_TRIM[k][1], "top_db %v: trim [%d, %d), librosa %v", top[k], s, e, REF_TRIM[k])
		iv := audio.split_on_silence(a, params)
		defer delete(iv)
		same := len(iv) * 2 == len(splits[k])
		for r, i in iv {
			if same {
				same = r[0] == splits[k][2 * i] && r[1] == splits[k][2 * i + 1]
			}
		}
		check(same, "top_db %v: split %v, librosa %v", top[k], iv, splits[k])
	}
	t := audio.trim(a)
	defer audio.audio_destroy(&t)
	check(audio.frame_count(t) == REF_TRIM[2][1] - REF_TRIM[2][0], "trim() returns %d frames", audio.frame_count(t))

	silent := audio.audio_make(5000, 1, sr)
	defer audio.audio_destroy(&silent)
	s0, e0 := audio.trim_range(silent)
	iv0 := audio.split_on_silence(silent)
	defer delete(iv0)
	// silence is relative to the loudest frame, so librosa keeps an all-zero clip whole
	check(s0 == 0 && e0 == 5000 && len(iv0) == 1 && iv0[0] == {0, 5000}, "all-zero clip: trim [%d, %d), intervals %v; librosa keeps it whole", s0, e0, iv0)
	fmt.println("    top_db 20/40/60: trim and split intervals equal librosa's, also for an all-zero clip")
}

// Downmix averages the channels; slicing and cloning keep format and metadata.
audio_buffer_test :: proc() {
	fmt.println("audio_buffer_test: downmix, slice, clone")
	a := audio.audio_make(3, 2, 16000)
	defer audio.audio_destroy(&a)
	copy(a.samples, []f64{1, 0, 0.5, -0.5, -1, 0.25})
	a.format = .PCM24
	audio.info_set(&a, "INAM", "x")
	m := audio.downmix(a)
	defer audio.audio_destroy(&m)
	check(m.channels == 1 && samples_equal(m.samples, []f64{0.5, 0, -0.375}), "downmix: %v", m.samples)
	s := audio.audio_slice(a, 1, 10)
	defer audio.audio_destroy(&s)
	title, _ := audio.info_get(s, "INAM")
	check(audio.frame_count(s) == 2 && s.samples[0] == 0.5 && s.format == .PCM24 && title == "x", "slice: %v", s.samples)
	c := audio.audio_clone(a)
	defer audio.audio_destroy(&c)
	check(samples_equal(c.samples, a.samples) && c.channels == 2 && c.sample_rate == 16000, "clone differs")
	r := audio.channel_samples(a, 1)
	defer delete(r)
	check(samples_equal(r, []f64{0, -0.5, 0.25}), "channel 1: %v", r)
	fmt.println("    downmix, slice, clone and channel extraction behave")
}

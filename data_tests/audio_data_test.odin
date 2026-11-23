package main

import audio "../skald/audio"
import audio_decode "../skald/audio_decode"
import data "../skald/data"
import "core:fmt"
import "core:path/filepath"

// Reference values: python tools/ref/audio_data_ref.py <data root> (scipy 1.10.0,
// soundfile 0.14.0 / libsndfile, librosa 0.10.2.post1, pyloudnorm 0.2.0). The
// script also writes the FLAC and MP3 copies under <root>/derived/s1/.
//
// wav: rate, frames, sum x, sum x^2, sum (i mod 97) x (soundfile, float64)
// rs16, rs44: resample_poly to 16 / 44.1 kHz: len, the three sums, samples at UTT_PICK
// lufs: pyloudnorm; trim60/trim30: librosa.effects.trim; split30: librosa.effects.split
// mp3: soundfile's decode of the MP3 copy: len, the three sums, samples at MP3_PICK
Utterance_Ref :: struct {
	path:    string,
	stem:    string,
	wav:     [5]f64,
	rs16:    [10]f64,
	rs44:    [10]f64,
	lufs:    f64,
	trim60:  [2]int,
	trim30:  [2]int,
	split30: []int,
	mp3:     [9]f64,
}

UTT_PICK := [?]int{0, 1, 1000, 5000, -2, -1}
MP3_PICK := [?]int{5000, 20000, 50000, 100000, 110000}

UTTERANCES := [?]Utterance_Ref {
	{
		path = "LibriTTS_R/dev-clean/1272/128104/1272_128104_000003_000000.wav",
		stem = "1272_128104_000003_000000",
		wav = {24000.0, 120960.0, -62.99627685546875, 1270.5602224674076, -5424.397125244141},
		rs16 = {80640.0, -41.997964743278004, 836.8311691142809, -1998.5512905270625, 0.0, 0.0, 0.0026714946258020586, 0.026428008258652252, 0.004731984393894563, 0.00449665031535902},
		rs44 = {222264.0, -115.75597476689836, 2335.466925060328, -5236.342317209348, 0.0, 0.0, -0.005757055136077162, -0.06889978173028001, 0.004398499209068537, 0.0022459180235438725},
		lufs = -20.342486063398344,
		trim60 = {0, 120960},
		trim30 = {1536, 120320},
		split30 = {1536, 73728, 74240, 105472, 105984, 120320},
		mp3 = {120960.0, -67.89307981015315, 1272.5528366141568, -5652.807336955442, 0.15341123938560486, -0.1071138009428978, -0.018184982240200043, -0.06438758224248886, 0.0574803426861763},
	},
	{
		path = "LibriTTS_R/dev-clean/1462/170138/1462_170138_000001_000004.wav",
		stem = "1462_170138_000001_000004",
		wav = {24000.0, 232320.0, -61.059234619140625, 3720.481241361238, -8527.517517089844},
		rs16 = {154880.0, -40.707223478473786, 2471.488529017696, 881.569955497822, 0.0, 0.0, 0.003270023700286543, -0.07191917711452939, 0.005414778295912707, 0.005600926112022578},
		rs44 = {426888.0, -112.19533507150827, 6840.170073951439, -12902.835158581884, 0.0, 0.0, -0.0005533586145973691, -0.29981408549783667, 0.00554609301486694, 0.002876214426441051},
		lufs = -18.307279957854178,
		trim60 = {0, 232320},
		trim30 = {1536, 228352},
		split30 = {1536, 59904, 69632, 104448, 113664, 228352},
		mp3 = {232320.0, -62.486141909043226, 3722.8266612063535, -8559.246002709398, 0.041808273643255234, -0.030635066330432892, 0.01606396958231926, 0.08250987529754639, 0.004896287340670824},
	},
	{
		path = "LibriTTS_R/dev-clean/1673/143396/1673_143396_000014_000010.wav",
		stem = "1673_143396_000014_000010",
		wav = {24000.0, 224640.0, -50.95635986328125, 2620.0637814626098, -5937.3135986328125},
		rs16 = {149760.0, -33.97284987710629, 1743.7113929320021, -2841.9373685156447, 0.0, 0.0, -0.003382862378968432, -0.11697918193986928, 0.002877722454349769, 0.003045518732889503},
		rs44 = {412776.0, -93.63080528347916, 4819.703019677939, 6025.421258105519, 0.0, 0.0, -0.0028347812894657766, 0.0034164326693137083, 0.003028845468466184, 0.0015764489638900713},
		lufs = -19.408148162152006,
		trim60 = {0, 224640},
		trim30 = {2048, 223744},
		split30 = {2048, 84992, 90624, 113664, 114688, 139264, 144896, 164352, 165376, 173568, 174080, 223744},
		mp3 = {224640.0, -50.88825824473656, 2618.6816383129853, -5968.332570920926, -0.014585076831281185, -0.42127498984336853, -0.1573970913887024, 0.03450513631105423, -0.08001244813203812},
	},
}

utterance_path :: proc(rel: string) -> string {
	root := data.data_root(context.temp_allocator)
	p, _ := filepath.join({root, rel}, context.temp_allocator)
	return p
}

derived_path :: proc(stem, ext: string) -> string {
	root := data.data_root(context.temp_allocator)
	p, _ := filepath.join({root, "derived", "s1", fmt.tprintf("%s%s", stem, ext)}, context.temp_allocator)
	return p
}

sums3 :: proc(x: []f64) -> (s, s2, sw: f64) {
	for v, i in x {
		s += v
		s2 += v * v
		sw += f64(i % 97) * v
	}
	return
}

// Differences of the three sums (the second and third relative) and the picked samples.
resample_diff :: proc(y: []f64, ref: [10]f64) -> f64 {
	if f64(len(y)) != ref[0] {
		return max(f64)
	}
	s, s2, sw := sums3(y)
	d := max(abs(s - ref[1]), abs(s2 - ref[2]) / ref[2], abs(sw - ref[3]) / max(1, abs(ref[3])))
	for idx, k in UTT_PICK {
		i := idx < 0 ? len(y) + idx : idx
		d = max(d, abs(y[i] - ref[4 + k]))
	}
	return d
}

// Three LibriTTS-R dev-clean utterances: the WAV reader gives soundfile's
// samples, and resampling, loudness, trimming and splitting give scipy's,
// pyloudnorm's and librosa's results on real speech.
libritts_audio_test :: proc() {
	fmt.println("libritts_audio_test: audio tools on three LibriTTS-R dev-clean utterances against soundfile, scipy, pyloudnorm, librosa")
	if _, ok := data.libritts_r_dir("dev-clean", context.temp_allocator); !ok {
		check(false, "LibriTTS-R dev-clean not found under the data root (set SKALD_DATA; see README, Data)")
		return
	}
	worst_rs, worst_lufs := 0.0, 0.0
	passed := 0
	for u in UTTERANCES {
		before := failures
		a, err := audio.wav_read(utterance_path(u.path))
		if err != .None {
			check(false, "%s: wav_read failed: %v", u.stem, err)
			continue
		}
		defer audio.audio_destroy(&a)
		s, s2, sw := sums3(a.samples)
		check(
			f64(a.sample_rate) == u.wav[0] && f64(audio.frame_count(a)) == u.wav[1] && a.channels == 1 && a.format == .PCM16 && s == u.wav[2] && s2 == u.wav[3] && sw == u.wav[4],
			"%s: samples differ from soundfile (%d Hz, %d frames, sums %v %v %v)", u.stem, a.sample_rate, audio.frame_count(a), s, s2, sw,
		)

		r16, ok16 := audio.resample(a, 16000)
		defer audio.audio_destroy(&r16)
		r44, ok44 := audio.resample(a, 44100)
		defer audio.audio_destroy(&r44)
		d16 := ok16 ? resample_diff(r16.samples, u.rs16) : max(f64)
		d44 := ok44 ? resample_diff(r44.samples, u.rs44) : max(f64)
		check(d16 <= 1e-10 && d44 <= 1e-10, "%s: resampling differs from scipy: 16 kHz %.2e, 44.1 kHz %.2e", u.stem, d16, d44)
		worst_rs = max(worst_rs, d16, d44)

		lufs, lok := audio.integrated_loudness(a)
		check(lok && abs(lufs - u.lufs) <= 1e-9, "%s: %v LUFS, pyloudnorm %v", u.stem, lufs, u.lufs)
		worst_lufs = max(worst_lufs, abs(lufs - u.lufs))

		t60s, t60e := audio.trim_range(a)
		p30 := audio.DEFAULT_SILENCE
		p30.top_db = 30
		t30s, t30e := audio.trim_range(a, p30)
		check(t60s == u.trim60[0] && t60e == u.trim60[1] && t30s == u.trim30[0] && t30e == u.trim30[1], "%s: trim [%d, %d) / [%d, %d), librosa %v / %v", u.stem, t60s, t60e, t30s, t30e, u.trim60, u.trim30)
		iv := audio.split_on_silence(a, p30)
		defer delete(iv)
		same := len(iv) * 2 == len(u.split30)
		for r, i in iv {
			if same {
				same = r[0] == u.split30[2 * i] && r[1] == u.split30[2 * i + 1]
			}
		}
		check(same, "%s: split %v, librosa %v", u.stem, iv, u.split30)
		if failures == before {
			passed += 1
		}
	}
	fmt.printfln("    %d/%d utterances match: samples exact, resampling within %.1e of scipy, loudness within %.1e dB of pyloudnorm, trim/split intervals equal", passed, len(UTTERANCES), worst_rs, worst_lufs)
}

// The same utterances, written losslessly as FLAC and lossy as MP3 by
// soundfile (LibriTTS-R itself ships WAV only): the FLAC decodes to exactly
// the original WAV samples; the MP3 decodes like soundfile's decoder (same
// length, so the encoder delay is removed alike; samples within 1e-4, energy
// within 1e-5 relative; two float decoders, so not bit-exact).
flac_mp3_decode_test :: proc() {
	fmt.println("flac_mp3_decode_test: FLAC and MP3 copies of the utterances through miniaudio")
	if _, ok := data.libritts_r_dir("dev-clean", context.temp_allocator); !ok {
		check(false, "LibriTTS-R dev-clean not found under the data root (set SKALD_DATA; see README, Data)")
		return
	}
	flac_exact, mp3_close := 0, 0
	worst_pick, worst_energy := 0.0, 0.0
	for u in UTTERANCES {
		wav, err := audio.wav_read(utterance_path(u.path))
		if err != .None {
			check(false, "%s: wav_read failed: %v", u.stem, err)
			continue
		}
		defer audio.audio_destroy(&wav)

		flac, fok := audio_decode.decode_file(derived_path(u.stem, ".flac"))
		if !fok {
			check(false, "%s.flac: cannot decode (run tools/ref/audio_data_ref.py to write it)", u.stem)
		} else {
			defer audio.audio_destroy(&flac)
			exact := flac.sample_rate == wav.sample_rate && flac.channels == 1 && flac.format == .PCM16 && len(flac.samples) == len(wav.samples)
			for v, i in flac.samples {
				if !exact {
					break
				}
				exact = v == wav.samples[i]
			}
			check(exact, "%s.flac: decoded samples differ from the WAV (%d samples, format %v)", u.stem, len(flac.samples), flac.format)
			if exact {
				flac_exact += 1
			}
		}

		mp3, mok := audio_decode.decode_file(derived_path(u.stem, ".mp3"))
		if !mok {
			check(false, "%s.mp3: cannot decode (run tools/ref/audio_data_ref.py to write it)", u.stem)
			continue
		}
		defer audio.audio_destroy(&mp3)
		_, s2, _ := sums3(mp3.samples)
		dpick := 0.0
		for idx, k in MP3_PICK {
			if idx < len(mp3.samples) {
				dpick = max(dpick, abs(mp3.samples[idx] - u.mp3[4 + k]))
			}
		}
		denergy := abs(s2 - u.mp3[2]) / u.mp3[2]
		mp3_ok := f64(len(mp3.samples)) == u.mp3[0] && mp3.sample_rate == 24000 && dpick <= 1e-4 && denergy <= 1e-5
		check(mp3_ok, "%s.mp3: %d samples (soundfile %v), energy differs by %.2e, samples by %.2e", u.stem, len(mp3.samples), u.mp3[0], denergy, dpick)
		if mp3_ok {
			mp3_close += 1
		}
		worst_pick = max(worst_pick, dpick)
		worst_energy = max(worst_energy, denergy)
	}
	fmt.printfln("    %d/%d FLAC copies decode to exactly the original WAV samples", flac_exact, len(UTTERANCES))
	fmt.printfln("    %d/%d MP3 copies match soundfile's decode: same length, samples within %.1e, energy within %.1e (relative)", mp3_close, len(UTTERANCES), worst_pick, worst_energy)
}

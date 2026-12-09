package main

import audio "../skald/audio"
import device "../skald/audio_device"
import data "../skald/data"
import "core:fmt"
import "core:math"
import "core:time"

// The recording mode's take checks against numpy and librosa
// (tools/ref/take_ref.py) on generated takes: the levels and speech span
// match, and each take gets the problems it was made to have.
take_check_test :: proc() {
	fmt.println("take_check_test: take checks (levels, clipping, speech span) against numpy and librosa on generated takes")
	Kind :: enum {
		Good,
		Clipped,
		Quiet,
		Noisy,
		Cut_Start,
		Cut_End,
		Short,
	}
	expected := [Kind]bit_set[audio.Take_Problem] {
		.Good      = {},
		.Clipped   = {.Clipped},
		.Quiet     = {.Too_Quiet, .Noisy, .Cut_Start, .Cut_End},
		.Noisy     = {.Noisy, .Cut_Start, .Cut_End},
		.Cut_Start = {.Cut_Start},
		.Cut_End   = {.Cut_End},
		.Short     = {.No_Speech},
	}
	RATE :: 16000
	worst := 0.0
	for kind in Kind {
		lead, voice, tail := 0.4, 1.5, 0.4
		gain, noise := 0.3, 0.0005
		#partial switch kind {
		case .Clipped:
			gain = 3
		case .Quiet:
			gain = 0.004
		case .Noisy:
			noise = 0.02
		case .Cut_Start:
			lead = 0
		case .Cut_End:
			tail = 0
		case .Short:
			voice = 0.3
		}
		n := int(math.round((lead + voice + tail) * RATE))
		x := make([]f64, n, context.temp_allocator)
		for &v, i in x {
			fi := f64(i)
			v = noise * (math.sin(0.731 * fi) + math.sin(2.117 * fi + 1) + math.sin(0.0913 * fi * fi / f64(n) + 2)) / 3
		}
		v0, v1 := int(math.round(lead * RATE)), int(math.round((lead + voice) * RATE))
		for k in 0 ..< v1 - v0 {
			fk := f64(k)
			env := lead > 0 && tail > 0 ? 0.5 - 0.5 * math.cos(2 * math.PI * fk / f64(v1 - v0)) : 1
			tone := math.sin(2 * math.PI * 180 * fk / RATE) + 0.5 * math.sin(2 * math.PI * 360 * fk / RATE) + 0.25 * math.sin(2 * math.PI * 540 * fk / RATE)
			x[v0 + k] += gain * env * tone / 1.75
		}
		for &v in x {v = clamp(v, -1, 1)}
		r := audio.take_check(x, RATE)
		got := [5]f64{r.peak_db, r.noise_db, r.speech_db, r.speech_start, r.speech_end}
		k := int(kind)
		for v, j in got {
			d := abs(v - REF_TAKE_LEVELS[5 * k + j])
			worst = max(worst, d)
			check(d < 1e-9, "%v: value %d is %.12g, reference %.12g", kind, j, v, REF_TAKE_LEVELS[5 * k + j])
		}
		check(r.clipped == REF_TAKE_CLIPPED[k], "%v: %d clipped samples, reference %d", kind, r.clipped, REF_TAKE_CLIPPED[k])
		check(r.problems == expected[kind], "%v: problems %v, expected %v", kind, r.problems, expected[kind])
	}
	silent := audio.take_check(make([]f64, 8000, context.temp_allocator), RATE)
	check(silent.problems == {.Empty}, "digital silence: problems %v", silent.problems)
	fmt.printfln("    %d takes: levels and speech span within %.1e of the reference, problems as expected; digital silence is empty", len(Kind), worst)
}

// Prompt lists: Festival lines (CMU ARCTIC) and plain sentences.
prompts_test :: proc() {
	fmt.println("prompts_test: prompt lists in Festival and plain form")
	fest, fok := data.parse_prompts("( arctic_a0001 \"Author of the danger trail, Philip Steels, etc.\" )\n\n( arctic_a0002 \"Not at this particular case, Tom, apologized Whittemore.\" )\r\n")
	defer data.prompt_list_destroy(&fest)
	check(fok && len(fest.prompts) == 2 && fest.prompts[0].id == "arctic_a0001" && fest.prompts[1].text == "Not at this particular case, Tom, apologized Whittemore.", "Festival prompts parsed wrong: %v", fest.prompts)
	plain, pok := data.parse_prompts("The first sentence.\n\nThe second one.\n")
	defer data.prompt_list_destroy(&plain)
	check(pok && len(plain.prompts) == 2 && plain.prompts[1].id == "prompt_0002" && plain.prompts[1].text == "The second one.", "plain prompts parsed wrong: %v", plain.prompts)
	_, bad1 := data.parse_prompts("( arctic_a0001 no quotes )\n")
	_, bad2 := data.parse_prompts("\n \n")
	check(!bad1 && !bad2, "malformed or empty prompt lists accepted")
	fmt.println("    Festival and plain lists parsed; malformed and empty lists refused")
}

// The microphone and playback plumbing on miniaudio's null backend (silence
// in, nothing out), so it runs without audio hardware: a take of about
// 0.3 s comes back as silence at the requested rate, a second take starts
// empty, and playback returns.
audio_device_test :: proc() {
	fmt.println("audio_device_test: recording and playback on miniaudio's null backend")
	rec, ok := device.recorder_open(16000, backend = .Null)
	check(ok, "cannot open the null capture device")
	if !ok {return}
	defer device.recorder_close(rec)
	lengths: [2]int
	silent := true
	for take in 0 ..< 2 {
		check(device.recorder_start(rec), "take %d did not start", take)
		time.sleep(300 * time.Millisecond)
		x := device.recorder_stop(rec, context.temp_allocator)
		lengths[take] = len(x)
		for v in x {silent &&= v == 0}
	}
	// the null device delivers in real time, in periods: allow a wide margin
	in_range := lengths[0] > 1600 && lengths[0] < 16000 && lengths[1] > 1600 && lengths[1] < 16000
	check(in_range, "takes of 0.3 s at 16 kHz gave %v samples", lengths)
	check(silent, "the null device captured non-zero samples")
	tone := make([]f64, 1600, context.temp_allocator)
	for &v, i in tone {v = 0.1 * math.sin(f64(i))}
	check(device.play(tone, 16000, .Null), "playback on the null device failed")
	fmt.printfln("    two takes of 0.3 s: %v samples of silence; playback returned", lengths)
}

// good: peak -12.47 dBFS, noise -73.84, speech -17.37, span 0.416-1.888 s, 0 clipped
// clipped: peak 0.00 dBFS, noise -73.84, speech -1.73, span 0.416-1.920 s, 5140 clipped
// quiet: peak -48.92 dBFS, noise -73.85, speech -54.72, span 0.000-2.300 s, 0 clipped
// noisy: peak -11.92 dBFS, noise -41.80, speech -17.30, span 0.000-2.300 s, 0 clipped
// cut_start: peak -12.46 dBFS, noise -73.80, speech -16.83, span 0.000-1.568 s, 0 clipped
// cut_end: peak -12.46 dBFS, noise -73.82, speech -16.83, span 0.352-1.900 s, 0 clipped
// short: peak -12.47 dBFS, noise -73.85, speech -18.49, span 0.384-0.768 s, 0 clipped
// per take: peak dB, noise dB, speech dB, speech start s, speech end s
REF_TAKE_LEVELS := [?]f64{-12.470937556631931, -73.83628879453605, -17.366562599839877, 0.416, 1.888, 0.0, -73.83628879453605, -1.7286413981596567, 0.416, 1.92, -48.91692012111732, -73.84819859841858, -54.722102345787576, 0.0, 2.3, -11.91704194284197, -41.80446412837516, -17.304506975723708, 0.0, 2.3, -12.45651666760489, -73.79551108473312, -16.831443451989028, 0.0, 1.568, -12.456516667605026, -73.81517164332476, -16.831362429343727, 0.352, 1.9, -12.465043240958156, -73.85134550891512, -18.48883037926816, 0.384, 0.768}
REF_TAKE_CLIPPED := [?]int{0, 5140, 0, 0, 0, 0, 0}

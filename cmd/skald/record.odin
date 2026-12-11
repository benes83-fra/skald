package main

import audio "../../skald/audio"
import audio_decode "../../skald/audio_decode"
import device "../../skald/audio_device"
import data "../../skald/data"
import "core:fmt"
import "core:os"
import "core:path/filepath"
import "core:slice"
import "core:strconv"
import "core:strings"

// Recording mode: reads prompts aloud into DIR, one take per prompt
// (<id>.wav and <id>.txt, the layout `skald prepare user DIR SPEAKER` reads),
// checking each take; or, with --check, checks the takes already in DIR
// (recorded or imported).
cmd_record :: proc(args: []string) -> int {
	dir := ""
	prompts_path := ""
	rate := 48000
	device_index := -1
	list, check_only := false, false
	for i := 0; i < len(args); i += 1 {
		value := i + 1 < len(args) ? args[i + 1] : ""
		switch args[i] {
		case "--prompts":
			prompts_path = value
			i += 1
		case "--rate":
			rate, _ = strconv.parse_int(value)
			i += 1
		case "--device":
			device_index, _ = strconv.parse_int(value)
			i += 1
		case "--list-devices":
			list = true
		case "--check":
			check_only = true
		case:
			if strings.has_prefix(args[i], "--") || dir != "" {
				fmt.eprintfln("skald record: unexpected argument %q", args[i])
				return 2
			}
			dir = args[i]
		}
	}
	if list {
		devices, ok := device.list_capture_devices(allocator = context.temp_allocator)
		if !ok {
			fmt.eprintln("skald record: cannot list the capture devices")
			return 1
		}
		for d, i in devices {
			fmt.printfln("%d: %s%s", i, d.name, d.is_default ? " (default)" : "")
		}
		return 0
	}
	if dir == "" {
		fmt.eprintln("skald record: give the folder for the recordings")
		return 2
	}
	if check_only {
		return record_check_folder(dir)
	}
	if rate < 16000 {
		fmt.eprintln("skald record: --rate must be at least 16000")
		return 2
	}

	if prompts_path == "" {
		found: bool
		prompts_path, found = data.arctic_prompts_path(context.temp_allocator)
		if !found {
			fmt.eprintfln("skald record: no prompt list at %s (download cmuarctic.data, see README, or give --prompts FILE)", prompts_path)
			return 1
		}
	}
	prompts, pok := data.read_prompts(prompts_path)
	if !pok {
		fmt.eprintfln("skald record: cannot read prompts from %s", prompts_path)
		return 1
	}
	defer data.prompt_list_destroy(&prompts)
	if !os.is_dir(dir) && os.make_directory_all(dir) != nil {
		fmt.eprintfln("skald record: cannot create %s", dir)
		return 1
	}
	rec, rok := device.recorder_open(rate, device_index)
	if !rok {
		fmt.eprintln("skald record: cannot open the microphone (see --list-devices)")
		return 1
	}
	defer device.recorder_close(rec)

	total := record_folder_seconds(dir)
	todo := 0
	for p in prompts.prompts {
		if !record_has_take(dir, p.id) {todo += 1}
	}
	fmt.printfln("recording into %s at %d Hz; %d of %d prompts of %s still to record; %.1f minutes recorded so far", dir, rate, todo, len(prompts.prompts), prompts_path, total / 60)
	fmt.println("Each prompt: press Enter, read the sentence, press Enter again. Leave a short pause before and after speaking.")
	at := 0
	for p in prompts.prompts {
		at += 1
		if record_has_take(dir, p.id) {continue}
		fmt.printfln("\n[%d/%d] %s\n    %s", at, len(prompts.prompts), p.id, p.text)
		fmt.print("Enter: record, s: skip, q: quit > ")
		switch record_read_line() {
		case "q":
			return 0
		case "s":
			continue
		}
		for {
			if !device.recorder_start(rec) {
				fmt.eprintln("skald record: the microphone did not start")
				return 1
			}
			fmt.print("recording... Enter: stop > ")
			record_read_line()
			samples := device.recorder_stop(rec, context.temp_allocator)
			r := audio.take_check(samples, rate)
			fmt.printfln("    %.1f s, peak %.1f dBFS, speech %.1f dBFS, noise %.1f dBFS (SNR %.0f dB)", r.seconds, r.peak_db, r.speech_db, r.noise_db, r.snr_db)
			for problem in r.problems {fmt.printfln("    ! %s", audio.TAKE_PROBLEM_TEXT[problem])}
			good := r.problems == {}
			fmt.print(good ? "Enter: keep, r: redo, p: play, q: quit > " : "Enter or r: redo, k: keep anyway, p: play, q: quit > ")
			answer := record_read_line()
			for answer == "p" {
				device.play(samples, rate)
				fmt.print(good ? "Enter: keep, r: redo, p: play, q: quit > " : "Enter or r: redo, k: keep anyway, p: play, q: quit > ")
				answer = record_read_line()
			}
			if answer == "q" {return 0}
			keep := answer == "k" || (good && answer == "")
			if !keep {continue}
			if !record_save_take(dir, p, samples, rate) {
				fmt.eprintfln("skald record: cannot write %s", p.id)
				return 1
			}
			total += r.seconds
			fmt.printfln("    saved; %.1f minutes recorded", total / 60)
			break
		}
	}
	fmt.printfln("all prompts recorded: %.1f minutes in %s", total / 60, dir)
	return 0
}

// A line from standard input without the line break ("" at the end of input).
@(private = "file")
record_read_line :: proc() -> string {
	b := strings.builder_make(context.temp_allocator)
	buf: [1]u8
	for {
		n, err := os.read(os.stdin, buf[:])
		if n <= 0 || err != nil || buf[0] == '\n' {break}
		if buf[0] != '\r' {strings.write_byte(&b, buf[0])}
	}
	return strings.trim_space(strings.to_string(b))
}

@(private = "file")
record_has_take :: proc(dir, id: string) -> bool {
	wav, _ := filepath.join({dir, fmt.tprintf("%s.wav", id)}, context.temp_allocator)
	txt, _ := filepath.join({dir, fmt.tprintf("%s.txt", id)}, context.temp_allocator)
	return os.is_file(wav) && os.is_file(txt)
}

// Writes <id>.wav (16-bit PCM) and then <id>.txt, so a take counts as
// recorded only when both are complete.
@(private = "file")
record_save_take :: proc(dir: string, p: data.Prompt, samples: []f64, rate: int) -> bool {
	a := audio.audio_make(len(samples), 1, rate, context.temp_allocator)
	copy(a.samples, samples)
	wav, _ := filepath.join({dir, fmt.tprintf("%s.wav", p.id)}, context.temp_allocator)
	txt, _ := filepath.join({dir, fmt.tprintf("%s.txt", p.id)}, context.temp_allocator)
	if audio.wav_write(wav, a, .PCM16) != .None {return false}
	return os.write_entire_file(txt, transmute([]u8)fmt.tprintf("%s\n", p.text)) == nil
}

// The audio files with a transcript in `dir` (as list_user_recordings finds
// them), sorted.
@(private = "file")
record_takes :: proc(dir: string) -> []string {
	l, ok := data.list_user_recordings(dir, "check")
	if !ok {return nil}
	defer data.source_list_destroy(&l)
	out := make([]string, len(l.sources), context.temp_allocator)
	for s, i in l.sources {out[i] = filepath.join({dir, s.audio}, context.temp_allocator) or_else ""}
	slice.sort(out)
	return out
}

// A recording as mono samples and its sample rate (WAV, FLAC or MP3).
record_load :: proc(path: string) -> (samples: []f64, rate: int, ok: bool) {
	a: audio.Audio
	if strings.to_lower(filepath.ext(path), context.temp_allocator) == ".wav" {
		err: audio.Wav_Error
		a, err = audio.wav_read(path, context.temp_allocator)
		if err != .None {return nil, 0, false}
	} else {
		a = audio_decode.decode_file(path, context.temp_allocator) or_return
	}
	m := audio.downmix(a, context.temp_allocator)
	return m.samples, m.sample_rate, true
}

@(private = "file")
record_folder_seconds :: proc(dir: string) -> f64 {
	total := 0.0
	for path in record_takes(dir) {
		x, rate, ok := record_load(path)
		if ok {total += f64(len(x)) / f64(rate)}
	}
	return total
}

// --check: every take in the folder through audio.take_check.
@(private = "file")
record_check_folder :: proc(dir: string) -> int {
	takes := record_takes(dir)
	if len(takes) == 0 {
		fmt.eprintfln("skald record --check: no audio files with transcripts (<name>.txt) in %s", dir)
		return 1
	}
	good, good_s, total_s := 0, 0.0, 0.0
	for path in takes {
		x, rate, ok := record_load(path)
		if !ok {
			fmt.printfln("%s: cannot read", filepath.base(path))
			continue
		}
		r := audio.take_check(x, rate)
		total_s += r.seconds
		if r.problems == {} {
			good += 1
			good_s += r.seconds
			continue
		}
		problems := make([dynamic]string, context.temp_allocator)
		for problem in r.problems {append(&problems, audio.TAKE_PROBLEM_TEXT[problem])}
		fmt.printfln("%s: %.1f s, peak %.1f dBFS, SNR %.0f dB: %s", filepath.base(path), r.seconds, r.peak_db, r.snr_db, strings.join(problems[:], "; ", context.temp_allocator))
	}
	fmt.printfln("%d of %d takes pass the checks (%.1f of %.1f minutes)", good, len(takes), good_s / 60, total_s / 60)
	return 0
}

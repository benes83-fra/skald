// End-to-end test of the command-line tool: builds a data root of tiny models
// and generated recordings in a temporary folder, then runs the skald binary
// through the user's flows (record --check, prepare, train, clone,
// bundle-info, bundle, say, eval) and checks their exit codes and outputs.
//
//     odin build cmd/skald -out:build/skald
//     odin run cli_tests -- build/skald
//
// The models are tiny and untrained, so the speech is noise; what is tested
// is that every flow runs and produces what the next one reads. Exit code 1
// if a check failed.
package main

import nn "../wotan/wotan/nn"
import acoustic "../skald/acoustic"
import audio "../skald/audio"
import data "../skald/data"
import infer "../skald/infer"
import speaker "../skald/speaker"
import text "../skald/text"
import vocoder "../skald/vocoder"
import "core:fmt"
import "core:math"
import "core:math/rand"
import "core:os"
import "core:path/filepath"
import "core:strings"
import "core:time"

failures: int

check :: proc(ok: bool, format: string, args: ..any) {
	if !ok {
		failures += 1
		fmt.printf("    FAIL ")
		fmt.printfln(format, ..args)
	}
}

CLI_DICT :: `hello HH AH0 L OW1
world W ER1 L D
this DH IH1 S
is IH1 Z
a AH0
test T EH1 S T
again AH0 G EH1 N
the DH AH0
cat K AE1 T
sat S AE1 T
on AA1 N
mat M AE1 T
dog D AO1 G
ran R AE1 N
home HH OW1 M
good G UH1 D
day D EY1
`

CLI_PROMPTS := []string {
	"Hello world.",
	"This is a test.",
	"The cat sat on the mat.",
	"The dog ran home again.",
	"Good day, world.",
	"A cat is on a mat.",
}

TAKES :: 14
SPEAKER_DIM :: 4

// Tiny models of the stock models' interfaces: 100 mel bands at 24 kHz with
// hop 256 (the prepared features), speaker embeddings of SPEAKER_DIM values.
ACOUSTIC_CLI :: acoustic.Acoustic_Config {
	d_model           = 8,
	heads             = 2,
	d_ff              = 16,
	ff_kernel         = 3,
	enc_layers        = 1,
	dec_layers        = 1,
	pred_filter       = 8,
	pred_kernel       = 3,
	postnet_layers    = 2,
	postnet_channels  = 8,
	postnet_kernel    = 3,
	n_mels            = 100,
	align_channels    = 4,
	dropout           = 0,
	pred_dropout      = 0,
	postnet_dropout   = 0,
	align_temperature = 0.1,
}

VOCODER_CLI :: vocoder.Vocoder_Config {
	sample_rate  = 24000,
	n_mels       = 100,
	n_fft        = 1024,
	hop          = 256,
	dim          = 8,
	intermediate = 16,
	layers       = 1,
	layer_scale  = 0.5,
	mel_floor    = 1e-5,
}

SPEAKER_CLI :: speaker.Encoder_Config {
	sample_rate = 16000,
	n_fft       = 512,
	win_length  = 400,
	hop         = 160,
	n_mels      = 8,
	mel_floor   = 1e-5,
	level_db    = -30,
	hidden      = 6,
	layers      = 1,
	embed       = SPEAKER_DIM,
	frames      = 20,
}

G2P_CLI :: text.G2P_Config {
	d_model    = 8,
	heads      = 2,
	d_ff       = 16,
	enc_layers = 1,
	dec_layers = 1,
	dropout    = 0,
}

join :: proc(parts: ..string) -> string {
	return filepath.join(parts, context.temp_allocator) or_else ""
}

tiny_acoustic :: proc(speaker_dim: int) -> acoustic.Acoustic_Model {
	cfg := ACOUSTIC_CLI
	cfg.speaker_dim = speaker_dim
	m := acoustic.acoustic_model_new(cfg)
	m.f0_mean, m.f0_std, m.energy_mean, m.energy_std = 160, 40, 1, 1
	return m
}

// The data root: dictionary, G2P model, speaker encoder, multi-speaker
// acoustic model and vocoder where skald looks for them, and a single-speaker
// training checkpoint at step 0 in runs/ci_acoustic (train resumes it, so the
// run keeps the tiny size).
make_root :: proc(root: string) -> bool {
	for d in ([]string{"cmudict", "runs/g2p", "runs/speaker", "runs/acoustic_multi", "runs/vocoder", "runs/ci_acoustic"}) {
		if os.make_directory_all(join(root, d)) != nil {return false}
	}
	// the same tiny models every run: unseeded, an untrained duration
	// predictor sometimes gives a short sentence a single frame (no audio)
	rand.reset(1)
	if os.write_entire_file(join(root, "cmudict", "cmudict.dict"), transmute([]u8)string(CLI_DICT)) != nil {return false}
	g := text.g2p_model_new(G2P_CLI)
	defer text.g2p_model_free(&g)
	e := speaker.encoder_new(SPEAKER_CLI)
	defer speaker.encoder_free(&e)
	m := tiny_acoustic(SPEAKER_DIM)
	defer acoustic.acoustic_model_free(&m)
	v := vocoder.generator_new(VOCODER_CLI)
	defer vocoder.generator_free(&v)
	single := tiny_acoustic(0)
	defer acoustic.acoustic_model_free(&single)
	opt := nn.adam_new(1e-3, 0.9, 0.98, 1e-9)
	defer nn.adam_free(&opt)
	for p in acoustic.acoustic_parameters(&single, context.temp_allocator) {nn.adam_add_param(&opt, p)}
	return(
		text.g2p_save(&g, join(root, "runs/g2p/g2p.bin")) &&
		speaker.encoder_save(&e, join(root, "runs/speaker/encoder_best.bin")) &&
		acoustic.acoustic_save(&m, join(root, "runs/acoustic_multi/acoustic.bin")) &&
		vocoder.generator_save(&v, join(root, "runs/vocoder/vocoder.bin")) &&
		acoustic.acoustic_save(&single, join(root, "runs/ci_acoustic/checkpoint.bin"), &opt, 0) \
	)
}

// Generated takes as `skald record` writes them (<id>.wav at 48 kHz and
// <id>.txt): a voiced harmonic sound with a gliding pitch and a syllable
// rhythm between 0.3 s of near-silence.
make_takes :: proc(dir: string) -> bool {
	if os.make_directory_all(dir) != nil {return false}
	rate := 48000
	rng := rand.create(7)
	for i in 0 ..< TAKES {
		speech := 1.4 + 0.15 * f64(i % 5)
		n := int((speech + 0.6) * f64(rate))
		a := audio.audio_make(n, 1, rate, context.temp_allocator)
		phase := 0.0
		for k in 0 ..< n {
			ts := f64(k) / f64(rate) - 0.3
			x := 1e-4 * (2 * rand.float64(rand.default_random_generator(&rng)) - 1)
			if ts >= 0 && ts < speech {
				f0 := 140 + 40 * math.sin(2 * math.PI * 0.8 * ts + f64(i))
				phase += 2 * math.PI * f0 / f64(rate)
				env := (0.6 + 0.4 * math.sin(2 * math.PI * 4 * ts)) * min(ts / 0.05, 1, (speech - ts) / 0.05)
				s := 0.0
				for h in 1 ..= 10 {s += math.sin(f64(h) * phase) / f64(h)}
				x += 0.12 * env * s
			}
			a.samples[k] = x
		}
		id := fmt.tprintf("ci_%04d", i + 1)
		if audio.wav_write(join(dir, fmt.tprintf("%s.wav", id)), a, .PCM16) != .None {return false}
		txt := fmt.tprintf("%s\n", CLI_PROMPTS[i % len(CLI_PROMPTS)])
		if os.write_entire_file(join(dir, fmt.tprintf("%s.txt", id)), transmute([]u8)txt) != nil {return false}
	}
	return true
}

BENCH_TESTS :: 4

// A benchmark list (skald/eval/benchmark.odin) of the takes: speaker ci
// (enrolment ci_0001-ci_0003, test ci_0011-ci_0012) and a second speaker ci2
// (enrolment ci_0004-ci_0005, test ci_0013-ci_0014) for non-target trials.
write_bench_list :: proc(path: string) -> bool {
	b := strings.builder_make(context.temp_allocator)
	strings.write_string(&b, "# cli_tests\nrole\tspeaker\tid\taudio\tstart\tend\ttext\n")
	Row :: struct {
		role, speaker: string,
		take:          int,
	}
	rows := []Row{{"enrol", "ci", 1}, {"enrol", "ci", 2}, {"enrol", "ci", 3}, {"test", "ci", 11}, {"test", "ci", 12}, {"enrol", "ci2", 4}, {"enrol", "ci2", 5}, {"test", "ci2", 13}, {"test", "ci2", 14}}
	for r in rows {
		id := fmt.tprintf("ci_%04d", r.take)
		fmt.sbprintf(&b, "%s\t%s\t%s\trecordings/ci/%s.wav\t0\t0\t%s\n", r.role, r.speaker, id, id, CLI_PROMPTS[(r.take - 1) % len(CLI_PROMPTS)])
	}
	return os.write_entire_file(path, b.buf[:]) == nil
}

Run :: struct {
	code:   int,
	output: string, // stdout and stderr
}

// Runs the skald binary with `args` and SKALD_DATA set to the data root.
run :: proc(exe, root: string, args: ..string) -> Run {
	env := make([dynamic]string, context.temp_allocator)
	current, _ := os.environ(context.temp_allocator)
	for kv in current {
		if !strings.has_prefix(strings.to_upper(kv, context.temp_allocator), "SKALD_DATA=") {append(&env, kv)}
	}
	append(&env, fmt.tprintf("SKALD_DATA=%s", root))
	cmd := make([dynamic]string, context.temp_allocator)
	append(&cmd, exe)
	append(&cmd, ..args)
	start := time.tick_now()
	state, out, errs, err := os.process_exec({command = cmd[:], env = env[:]}, context.temp_allocator)
	secs := time.duration_seconds(time.tick_since(start))
	if err != nil {
		fmt.printfln("  skald %s: cannot run (%v)", strings.join(args, " ", context.temp_allocator), err)
		return {-1, ""}
	}
	fmt.printfln("  skald %s: exit %d, %.1f s", strings.join(args, " ", context.temp_allocator), state.exit_code, secs)
	return {state.exit_code, strings.concatenate({string(out), string(errs)}, context.temp_allocator)}
}

// Checks the exit code; prints the command's output when it is not `want`.
expect :: proc(r: Run, want: int, what: string) -> bool {
	ok := r.code == want
	check(ok, "%s: exit code %d, expected %d", what, r.code, want)
	if !ok {
		fmt.println("    ---- output ----")
		fmt.print(r.output)
		fmt.println("    ----------------")
	}
	return ok
}

check_wav :: proc(path, what: string) {
	a, err := audio.wav_read(path, context.temp_allocator)
	check(err == .None && a.sample_rate == 24000 && len(a.samples) > 0, "%s: %s is not a 24 kHz WAV with samples (%v, %d Hz, %d samples)", what, path, err, a.sample_rate, len(a.samples))
	if err == .None {fmt.printfln("    %s: %.2f s at %d Hz", filepath.base(path), f64(len(a.samples)) / f64(a.sample_rate), a.sample_rate)}
}

main :: proc() {
	exit_code := 0
	defer os.exit(exit_code)
	if len(os.args) != 2 {
		fmt.eprintln("usage: cli_tests SKALD_BINARY")
		exit_code = 2
		return
	}
	exe, _ := filepath.abs(os.args[1], context.temp_allocator)
	if !os.is_file(exe) {
		fmt.eprintfln("cli_tests: %s is not a file (build cmd/skald first)", exe)
		exit_code = 2
		return
	}
	root, terr := os.make_directory_temp("", "skald_cli_test_*", context.allocator)
	if terr != nil {
		fmt.eprintln("cli_tests: cannot create a temporary folder")
		exit_code = 1
		return
	}
	defer {
		os.remove_all(root)
		delete(root)
	}
	rec := join(root, "recordings", "ci")
	fmt.println("cli_tests: the command-line flows on tiny models and generated recordings")
	ok := make_root(root) && make_takes(rec)
	check(ok, "cannot write the data root")
	if !ok {
		exit_code = 1
		return
	}

	expect(run(exe, root, "--version"), 0, "version")
	expect(run(exe, root, "record", "--check", rec), 0, "record --check")

	prepared := join(root, "prepared", "ci")
	if expect(run(exe, root, "prepare", "user", rec, "ci", "--out", prepared), 0, "prepare user") {
		ds, dok := data.dataset_open(prepared)
		check(dok && len(ds.utterances) == TAKES, "the prepared dataset has %d utterances, expected %d", len(ds.utterances), TAKES)
		if dok {data.dataset_close(&ds)}
	}

	run_dir := join(root, "runs", "ci_acoustic")
	if expect(run(exe, root, "train", "acoustic", "--data", prepared, "--out", run_dir, "--steps", "2", "--cpu"), 0, "train acoustic") {
		info, iok := acoustic.acoustic_file_info(join(run_dir, "checkpoint.bin"))
		check(iok && info.step == 2 && info.cfg.d_model == ACOUSTIC_CLI.d_model, "the training checkpoint: ok %v, step %d, d_model %d", iok, info.step, info.cfg.d_model)
	}
	expect(run(exe, root, "train", "nothing"), 2, "train with an unknown model")

	bundle := join(root, "ci.skald")
	if expect(run(exe, root, "clone", rec, "--name", "ci", "--steps", "3", "--dev", "2", "--cpu", "-o", bundle), 0, "clone") {
		v, err := infer.voice_load(bundle)
		check(err == .None, "the cloned bundle does not load: %v", err)
		if err == .None {
			check(v.acoustic.voice != nil && len(v.speaker) == SPEAKER_DIM && infer.voice_info(&v, "voice") == "adapted" && infer.voice_info(&v, "name") == "ci", "the cloned bundle: voice %v, speaker %d values, info %v", v.acoustic.voice != nil, len(v.speaker), v.info[:])
			infer.voice_free(&v)
		}
	}
	r := run(exe, root, "bundle-info", bundle)
	if expect(r, 0, "bundle-info") {
		check(strings.contains(r.output, "checksum OK") && strings.contains(r.output, "adapted"), "bundle-info output:\n%s", r.output)
	}
	out := join(root, "say.wav")
	r = run(exe, root, "say", "--voice", bundle, "-o", out, "Hello world. This is a test, again!")
	if expect(r, 0, "say") {
		check_wav(out, "say")
		check(strings.contains(r.output, "real-time factor") && strings.contains(r.output, "2 sentence(s)"), "say output:\n%s", r.output)
	}

	// zero-shot: the multi-speaker model with a recording's embedding, f64
	zs := join(root, "zero_shot.skald")
	if expect(run(exe, root, "bundle", "--voice", join(rec, "ci_0001.wav"), "--precision", "f64", "-o", zs), 0, "bundle (zero-shot)") {
		out2 := join(root, "say_zs.wav")
		if expect(run(exe, root, "say", "--voice", zs, "-o", out2, "A good day."), 0, "say (zero-shot)") {check_wav(out2, "say (zero-shot)")}
	}
	expect(run(exe, root, "bundle", "-o", join(root, "no_voice.skald")), 2, "bundle of a multi-speaker model without --voice")

	// a damaged bundle is refused
	b, rerr := os.read_entire_file(bundle, context.temp_allocator)
	if rerr == nil && len(b) > 100 {
		b[len(b) / 2] ~= 1
		damaged := join(root, "damaged.skald")
		_ = os.write_entire_file(damaged, b)
		r = run(exe, root, "say", "--voice", damaged, "-o", join(root, "x.wav"), "Hello.")
		if expect(r, 1, "say with a damaged bundle") {
			check(strings.contains(r.output, "checksum"), "the damaged bundle's message does not name the checksum:\n%s", r.output)
		}
	}
	expect(run(exe, root, "say", "Hello."), 2, "say without --voice")

	// eval: a benchmark list of the takes (two speakers, so there is an EER),
	// scored with the cloned voice, then the recordings against themselves
	list := join(root, "bench.tsv")
	if !write_bench_list(list) {
		check(false, "cannot write %s", list)
	} else {
		ev := join(root, "eval")
		r = run(exe, root, "eval", list, "--voice", fmt.tprintf("ci=%s", bundle), "-o", ev)
		if expect(r, 0, "eval (synthesis)") {
			check(strings.contains(r.output, "real-time factor") && strings.contains(r.output, "EER"), "eval output:\n%s", r.output)
			check_wav(join(ev, "ci", "ci_0011.wav"), "eval")
			check(os.is_file(join(ev, "sentences.tsv")) && os.is_file(join(ev, "summary.txt")) && os.is_file(join(ev, "enrol", "ci2.wav")), "eval wrote no sentences.tsv, summary.txt or enrol/ci2.wav")
		}
		self := join(root, "eval_self")
		r = run(exe, root, "eval", list, "--wavs", rec, "-o", self)
		if expect(r, 0, "eval (--wavs, the recordings themselves)") {
			b, err := os.read_entire_file(join(self, "sentences.tsv"), context.temp_allocator)
			rows := 0
			zero := err == nil
			if err == nil {
				lines := strings.split_lines(strings.trim_space(string(b)), context.temp_allocator)
				for l in lines[1:] {
					f := strings.split(l, "\t", context.temp_allocator)
					rows += 1
					zero = zero && len(f) == 13 && f[2] == "0.0000" && f[4] == "0.000" && f[7] == "0.0000"
				}
			}
			check(rows == BENCH_TESTS && zero, "the recordings against themselves: %d rows (want %d), all MCD, F0 RMSE and VDE zero: %v", rows, BENCH_TESTS, zero)
		}
		expect(run(exe, root, "eval", list), 2, "eval without --voice or --wavs")
		expect(run(exe, root, "eval", list, "--voice", fmt.tprintf("nobody=%s", bundle)), 2, "eval with a speaker not in the list")
	}

	if failures > 0 {
		fmt.printfln("\n%d check(s) FAILED", failures)
		exit_code = 1
	} else {
		fmt.println("\nAll checks passed")
	}
}

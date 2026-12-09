# Audio guide

skald reads, writes, records and conditions audio in three packages:

| Package | Contents | Links |
|---|---|---|
| `skald/audio` | the `Audio` buffer, WAV reading and writing, downmixing, resampling, loudness, silence trimming and splitting, checks of recorded takes | pure Odin |
| `skald/audio_decode` | FLAC and MP3 decoding | `vendor:miniaudio` |
| `skald/audio_device` | microphone recording and playback | `vendor:miniaudio` |

Programs that only handle WAV files import `skald/audio` alone and need no C library. `skald/audio_decode` and `skald/audio_device` need miniaudio, which Odin ships prebuilt for Windows; on macOS and Linux build it once with `make -C "$(odin root)/vendor/miniaudio/src"`.

Import them by relative path, for example from a top-level folder:

```odin
import audio "../skald/audio"
import audio_decode "../skald/audio_decode"
import device "../skald/audio_device"
```

## The Audio buffer

```odin
Audio :: struct {
	samples:     []f64, // frames * channels values, interleaved by frame
	channels:    int,
	sample_rate: int,
	format:      Sample_Format, // PCM16, PCM24, PCM32 or Float32
	info:        [dynamic]Info_Entry, // WAV LIST/INFO metadata
	allocator:   runtime.Allocator,
}
```

Samples are float64 at full scale ±1, interleaved: sample `c` of frame `i` is `samples[i * channels + c]`. Integer PCM converts as `code / 2^(bits-1)`, the same scaling soundfile and librosa use, so every PCM bit depth up to 32 bits survives a read and a write unchanged. `format` records the encoding of the source file and is what you pass to the writer to keep it.

Each buffer owns its memory; free it with `audio_destroy(&a)`. Other helpers: `audio_make(frames, channels, rate)` (silence), `audio_clone`, `audio_slice(a, start, end)` (frames, clamped), `channel_samples(a, c)`, `frame_count`, `duration_seconds`, and `downmix(a)` (mono by averaging the channels, as `librosa.to_mono`).

## WAV files

```odin
a, err := audio.wav_read("speech.wav")
if err != .None { /* Wav_Error says why: File_Read_Failed, Not_A_Wav_File, Unsupported_Encoding, ... */ }
defer audio.audio_destroy(&a)

audio.info_set(&a, "ICMT", "made by skald")
err = audio.wav_write("out.wav", a, a.format)
```

- Reading accepts PCM 16, 24 and 32 bit and float32, in the plain and the `WAVE_FORMAT_EXTENSIBLE` layout, with any number of channels. Unknown chunks are skipped; a `data` chunk whose size field overruns the file (as streaming writers leave it) is read to the end of the file. `wav_decode` does the same from bytes in memory.
- Writing (`wav_write`, or `wav_encode` to bytes) uses the minimal layout scipy and libsndfile write: a 16-byte `fmt ` chunk for PCM, an 18-byte one plus a `fact` chunk for float, the `LIST`/`INFO` chunk if there is metadata, then `data`. Integer formats round to the nearest code (ties to even) and clip to the format's range; float32 rounds to the nearest f32.
- Metadata: `info_get(a, "INAM")` and `info_set(&a, id, value)` with four-character INFO ids (`INAM` title, `IART` artist, `ICMT` comment, `ISFT` software, ...).

## FLAC and MP3

```odin
a, ok := audio_decode.decode_file("p225_001_mic1.flac")
b, ok2 := audio_decode.load("anything.wav")   // .wav through audio.wav_read, the rest through decode_file
```

FLAC is decoded to integers and converted exactly, so the samples equal what soundfile reads; `format` is set to the smallest PCM width that holds them. MP3 is decoded to float32 (`format` is `Float32`); the encoder delay and padding recorded in the file are removed, so the length matches the original audio and soundfile's decode, and samples agree with soundfile's to about 1e-5 (two float decoders, not bit-exact). MP3 is lossy; prefer lossless sources for training data.

## Resampling

```odin
r, ok := audio.resample(a, 24000)  // every channel; false for rates <= 0
y := audio.resample_poly(x, up, down)  // one channel, rational factor up/down
```

A polyphase windowed-sinc filter that reproduces `scipy.signal.resample_poly` with its default Kaiser window (beta 5): the low-pass filter has `20 * max(up, down) + 1` taps and its cutoff at the lower of the two Nyquist frequencies. The output has `ceil(n * up / down)` frames, with frame 0 aligned to input frame 0. 44.1 kHz to 24 kHz is `up = 80, down = 147`: about 37 multiply-adds per output sample.

## Loudness

| Procedure | Result |
|---|---|
| `peak(a)`, `peak_db(a)` | largest absolute sample; in dBFS |
| `rms_db(a)` | RMS over all samples in dBFS (a full-scale sine is -3.01 dB) |
| `integrated_loudness(a) -> (lufs, ok)` | ITU-R BS.1770-4 integrated loudness |
| `apply_gain_db(&a, db)` | scale by `10^(db/20)` |
| `normalize_peak(&a, target_db)`, `normalize_loudness(&a, target_lufs)` | scale to a target; false and unchanged when the level is undefined (silence) |

`integrated_loudness` applies the K-weighting filters, takes the mean square in 400 ms blocks with 75 % overlap, gates blocks below -70 LUFS and then those more than 10 LU below the gated mean, and weights channels 1, 1, 1, 1.41, 1.41 (L, R, C, Ls, Rs). Filters and block boundaries follow pyloudnorm, so the values agree with it. It needs at least 400 ms of audio and at most five channels (`ok` is false otherwise) and returns -inf when every block is gated out. `normalize_loudness` can push peaks above full scale; check `peak` afterwards if the result is written as integer PCM.

## Silence trimming and splitting

```odin
params := audio.DEFAULT_SILENCE  // top_db 60, frame_length 2048, hop_length 512 (librosa's defaults)
params.top_db = 40
start, end := audio.trim_range(a, params)      // frames to keep
t := audio.trim(a, params)                      // the trimmed copy
parts := audio.split_on_silence(a, params)      // [][2]int of non-silent [start, end) ranges
defer delete(parts)
```

These reproduce `librosa.effects.trim` and `librosa.effects.split`. The clip is cut into frames of `frame_length` samples every `hop_length` samples (centred, zero-padded at the edges); a frame is silent when its RMS level is more than `top_db` below the loudest frame. Boundaries are therefore multiples of `hop_length`, clamped to the clip. With several channels a frame is non-silent if any channel is.

Silence is relative to the loudest frame, so a clip of all zeros counts as non-silent throughout and is kept whole, as in librosa. Use `peak(a) == 0` to reject such clips. skald computes the frame levels in float64 where librosa uses float32; the two give different boundaries only if a frame's level lies within float32 rounding of the threshold.

## Checking a recorded take

`take_check(samples, rate, limits)` judges one mono take for the recording mode (`skald record`) and returns a `Take_Report`: duration, peak, speech and noise levels, signal-to-noise ratio, clipped samples, the speech span, and a set of problems.

```odin
r := audio.take_check(samples, 48000)          // TAKE_LIMITS_DEFAULT
for p in r.problems {fmt.println(audio.TAKE_PROBLEM_TEXT[p])}
```

- **Levels** come from non-overlapping 20-ms frames: the noise level is the 10th percentile of the frame RMS levels (dBFS), the speech level the 95th percentile, the signal-to-noise ratio their difference. Percentiles interpolate between ranks as `numpy.percentile` does; frame levels are floored at -200 dB.
- **The speech span** is `trim_range` at 40 dB, the trimming the data preparation applies.

| Problem | When (defaults) |
|---|---|
| `Empty` | no samples, or digital silence |
| `Clipped` | any sample at ±0.999 or beyond |
| `Too_Quiet` | speech level below -35 dBFS |
| `Noisy` | signal-to-noise ratio below 25 dB |
| `No_Speech` | speech span shorter than 0.5 s |
| `Cut_Start`, `Cut_End` | speech within 50 ms of the start or end of the take |

A take whose noise is within 40 dB of its speech has no silent edges, so it is also reported as cut off at both ends.

## Recording and playback

```odin
rec, ok := device.recorder_open(48000)        // the default microphone; device_index from list_capture_devices
defer device.recorder_close(rec)
device.recorder_start(rec)                    // a new take
// ... the speaker reads ...
samples := device.recorder_stop(rec)          // []f64, mono, at the requested rate
device.play(samples, 48000)                   // returns when played
```

- miniaudio captures on its own thread into a buffer behind a mutex, as float32 mono at the requested rate (it converts from the device's format). The buffer lives on the heap allocator, which that thread may use.
- `list_capture_devices` lists the microphones; `skald record --list-devices` prints them.
- `Backend.Null` uses miniaudio's null device, which captures silence in real time and plays nothing. The tests use it so they run without audio hardware.

## Datasets

`skald/data` knows where datasets are: under the folder named by the environment variable `SKALD_DATA`, or `data/` in the working directory if it is unset. `data.libritts_r_dir("dev-clean")` returns `<root>/LibriTTS_R/dev-clean` and whether it exists. Datasets are large; keep the root outside cloud-synced folders.

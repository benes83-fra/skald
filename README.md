# skald

Voice cloning in Odin: text-to-speech models trained from scratch with [wotan](https://github.com/benes83-fra/wotan), cloned to a new voice from minutes of consented recordings. [SPEC.md](SPEC.md) describes the plan and its work packages.

So far skald has its audio layer (WAV reading and writing, FLAC and MP3 decoding, resampling, loudness normalisation, silence trimming; [docs/audio_guide.md](docs/audio_guide.md)) and its signal processing (FFT, STFT, log-mel features, F0 by pYIN, Griffin-Lim, DTW and mel-cepstral distortion; [docs/dsp_guide.md](docs/dsp_guide.md)). The command-line tool only reports its version; the test suites also check that wotan trains correctly on the machine.

## Requirements

- The Odin compiler, release `dev-2026-11` (the version CI uses).
- wotan, included as a git submodule at a fixed commit.
- For the GPU tests: the wgpu-native library, version v29.0.1.1, which Odin's `vendor:wgpu` bindings are written for. Odin's Windows release includes it. On macOS and Linux, download `wgpu-macos-aarch64-release.zip` or `wgpu-linux-x86_64-release.zip` from the [wgpu-native release](https://github.com/gfx-rs/wgpu-native/releases/tag/v29.0.1.1) and unzip it into `<odin root>/vendor/wgpu/lib/<zip name without .zip>/` (`odin root` prints the Odin root).
- On macOS and Linux, build the miniaudio library once: `make -C "$(odin root)/vendor/miniaudio/src"`. FLAC/MP3 decoding (`skald/audio_decode`) and the real-data tests need it.
- For the real-data tests: the datasets under a data root, see [Data](#data).

## Getting the code

```
git clone --recurse-submodules <skald repository>
```

In an existing clone, `git submodule update --init` fetches wotan.

## Building and testing

All commands run from the repository root and need no extra flags:

```
odin build cmd/skald -out:build/skald.exe    # build/skald on macOS and Linux
build/skald.exe --version

odin run tests -debug        # CPU tests
odin run gpu_tests -debug    # GPU tests; print SKIP without a GPU
odin run data_tests -debug   # tests on real datasets (see Data)
```

The test programs exit with code 1 if a check fails. Debug builds also report leaked memory. A missing dataset counts as a failed check in `data_tests`, never as a skip.

Packages import wotan by relative path (`../wotan/wotan/tensor` from a top-level folder), so no `-collection` flags are needed.

To type-check for another platform: `odin check tests -target:darwin_arm64` (or `linux_amd64`, `windows_amd64`). Checking `gpu_tests` for a target needs that target's wgpu-native library installed, and `data_tests` needs the target's miniaudio library (Odin's release ships it for Windows and macOS; for Linux run `build_miniaudio.sh` on Linux).

## Data

Datasets live under one data root: the folder named by the environment variable `SKALD_DATA`, or `data/` in the repository when it is unset (git ignores it). They are large, so keep the root outside cloud-synced folders such as OneDrive. Unpack each archive into the root as it comes:

| Dataset | Licence | Download | Expected path |
|---|---|---|---|
| LibriTTS-R dev-clean (1.3 GB packed, 24 kHz WAV) | CC BY 4.0 | [openslr.org/141](https://www.openslr.org/141/) `dev_clean.tar.gz` | `<root>/LibriTTS_R/dev-clean/` |

`data_tests` also reads files derived from the datasets under `<root>/derived/`; `python tools/ref/audio_data_ref.py <root>` and `python tools/ref/dsp_data_ref.py <root>` write them (see the scripts).

## Layout

| Folder | Contents |
|---|---|
| `skald/` | the library packages (audio, DSP, text, data, models, training, inference, safety, evaluation as they are built) |
| `cmd/skald/` | the command-line tool |
| `tests/` | CPU tests, one program; `tests/common/` holds code shared with the GPU tests |
| `gpu_tests/` | GPU tests, a separate program because only it links wgpu-native |
| `data_tests/` | tests on real datasets, a separate program because CI has no datasets |
| `docs/` | guides ([audio](docs/audio_guide.md), [DSP](docs/dsp_guide.md)) |
| `tools/ref/` | Python scripts that compute reference values for the tests (development only; plain `python` with torch 2.1.0) |
| `wotan/` | the wotan submodule |

CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) builds the tool, runs `tests` and `gpu_tests`, and builds `data_tests` on Windows, macOS (arm64) and Linux.

## Tests

| Program | Test | Checks |
|---|---|---|
| `tests` | `mlp_training_test` | three Adam steps of a 3-4-2 tanh MLP on the CPU give torch's losses and parameters (float64, within 1e-12; [tools/ref/mlp_step.py](tools/ref/mlp_step.py)) |
| `tests` | `audio_buffer_test` | downmix averages channels; slice, clone and channel extraction keep format and metadata |
| `tests` | `wav_read_test` | WAV fixtures written by scipy and libsndfile (PCM 16/24/32, float32, extensible, LIST/INFO) decode to exactly the samples soundfile reads; missing and non-WAV files give their errors |
| `tests` | `wav_round_trip_test` | decode then encode reproduces those files byte for byte; every format survives a write and read through a file exactly; ties round to even, full scale clips |
| `tests` | `resample_test` | the resampler equals `scipy.signal.resample_poly` on 44.1→24, 16→24 and 24→16 kHz and on a 10-sample input (within 1e-12); stereo equals per-channel |
| `tests` | `loudness_test` | integrated loudness equals pyloudnorm (BS.1770-4) on stereo 24 kHz and mono 44.1 kHz within 1e-9 dB; loudness and peak normalisation hit their targets; short and silent input are handled |
| `tests` | `trim_test` | silence trimming and splitting give `librosa.effects.trim`/`split`'s intervals at 20, 40 and 60 dB, including an all-zero clip |
| `tests` | `fft_test` | complex FFT, inverse FFT, real FFT and inverse real FFT equal `numpy.fft` on lengths 1 to 4096, including primes (within 1e-12 of the largest output) |
| `tests` | `stft_test` | STFT (reflect and constant padding, short window, uncentred with n_fft 1000), iSTFT at three lengths and frame energy equal librosa's (1e-10 relative); `istft(stft(x))` gives back `x` |
| `tests` | `mel_test` | Slaney and HTK mel filterbanks and the 100-band log-mel features equal librosa's (float64) |
| `tests` | `f0_test` | YIN and pYIN equal `librosa.yin`/`pyin` on a harmonic glide: every frame's F0, voicing and voicing probability |
| `tests` | `griffin_lim_test` | Griffin-Lim after 8 and 32 iterations gives librosa's waveform and spectral convergence |
| `tests` | `dtw_mcd_test` | the DTW path and cost equal `librosa.sequence.dtw`'s; mel cepstrum and MCD-DTW equal a scipy/numpy computation |
| `gpu_tests` | `gpu_mlp_training_test` | the same steps on the GPU agree with torch to 1e-5 (the GPU computes in f32), with no CPU fallback |
| `data_tests` | `libritts_audio_test` | on three LibriTTS-R dev-clean utterances: WAV samples equal soundfile's; resampling to 16 and 44.1 kHz equals scipy; loudness equals pyloudnorm; trim and split equal librosa |
| `data_tests` | `flac_mp3_decode_test` | the same utterances, written as FLAC and MP3 by soundfile: the FLAC decodes to exactly the original WAV samples; the MP3 has soundfile's length, samples within 1e-4 and energy within 1e-5 of soundfile's decode |
| `data_tests` | `dsp_speech_test` | on the same utterances: pYIN agrees with `librosa.pyin` on at least 98 % of voicing decisions and within 1 % on F0; log-mel equals librosa's (1e-10 relative); 32 Griffin-Lim iterations reach librosa's spectral convergence, and the MCD-DTW to the original equals the reference |

Reference values come from [tools/ref/mlp_step.py](tools/ref/mlp_step.py), [tools/ref/audio_ref.py](tools/ref/audio_ref.py) (which also writes the WAV fixtures in `tests/data/audio/`), [tools/ref/dsp_ref.py](tools/ref/dsp_ref.py), and, for `data_tests`, [tools/ref/audio_data_ref.py](tools/ref/audio_data_ref.py) and [tools/ref/dsp_data_ref.py](tools/ref/dsp_data_ref.py).

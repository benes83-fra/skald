<p align="center">
  <img src="skald-logo-small.jpg" width="240" alt="Skald logo">
</p>
<h1 align="center">Skald</h1>

<p align="center">
  TTS voice cloning written in <a href="https://odin-lang.org/">Odin</a> and powered by <a href="https://github.com/benes83-fra/wotan">Wotan</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/language-Odin-1e90ff.svg" alt="Odin">
  <img src="https://img.shields.io/badge/status-active%20development-orange.svg" alt="Status: active development">
</p>

Voice cloning in Odin: text-to-speech models trained from scratch with [wotan](https://github.com/benes83-fra/wotan), cloned to a new voice from minutes of consented recordings. [SPEC.md](SPEC.md) describes the plan and its work packages.

**Start here:** [docs/getting_started.md](docs/getting_started.md) (install, build, first voice), [docs/training_guide.md](docs/training_guide.md) (downloads, the data root, training every model), [docs/example_vctk.md](docs/example_vctk.md) (an end-to-end run with results) and [docs/safety_guide.md](docs/safety_guide.md) (consent and misuse; read it before cloning anyone's voice).

So far skald has its audio layer (WAV reading and writing, FLAC and MP3 decoding, resampling, loudness normalisation, silence trimming; [docs/audio_guide.md](docs/audio_guide.md)), its signal processing (FFT, STFT, log-mel features, F0 by pYIN, Griffin-Lim, DTW and mel-cepstral distortion; [docs/dsp_guide.md](docs/dsp_guide.md)), its English text front end (normalisation, CMUdict, a transformer G2P model trained with wotan; [docs/text_guide.md](docs/text_guide.md)), its data pipeline (dataset preparation into a feature store, splits and length-bucketed batches; [docs/data_guide.md](docs/data_guide.md)), its acoustic model (FastSpeech 2 with a learned aligner; [docs/acoustic_guide.md](docs/acoustic_guide.md)), its neural vocoder (Vocos, trained as a GAN; [docs/vocoder_guide.md](docs/vocoder_guide.md)), its speaker encoder (a GE2E d-vector model; [docs/speaker_guide.md](docs/speaker_guide.md)), voice bundles: one `.skald` file per voice that `skald say` speaks with ([docs/voice_guide.md](docs/voice_guide.md)), and an evaluation harness with fixed benchmark lists ([docs/evaluation_guide.md](docs/evaluation_guide.md)). The command-line tool records your voice, clones it into a bundle and speaks text in it; it also prepares datasets, trains every model and evaluates them.

## Requirements

- The Odin compiler, release `dev-2026-12` (the version CI uses).
- wotan, included as a git submodule at a fixed commit.
- The wgpu-native library, version v29.0.1.1, which Odin's `vendor:wgpu` bindings are written for (skald's GPU support links it). Odin's Windows release includes it. On macOS and Linux, download `wgpu-macos-aarch64-release.zip` or `wgpu-linux-x86_64-release.zip` from the [wgpu-native release](https://github.com/gfx-rs/wgpu-native/releases/tag/v29.0.1.1) and unzip it into `<odin root>/vendor/wgpu/lib/<zip name without .zip>/` (`odin root` prints the Odin root).
- The miniaudio library (FLAC/MP3 decoding, recording and playback). Odin ships it prebuilt for Windows and macOS; on Linux build it once with `sh "$(odin root)/vendor/miniaudio/src/build_miniaudio.sh"`.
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
odin run cli_tests -- build/skald.exe   # the command-line flows on tiny models
odin run gpu_tests -debug    # GPU tests; print SKIP without a GPU
odin run data_tests -debug   # tests on real datasets (see Data)
```

The test programs exit with code 1 if a check fails. Debug builds also report leaked memory. A missing dataset counts as a failed check in `data_tests`, never as a skip.

Packages import wotan by relative path (`../wotan/wotan/tensor` from a top-level folder), so no `-collection` flags are needed.

To type-check for another platform: `odin check tests -target:darwin_arm64` (or `linux_amd64`, `windows_amd64`). Checking `gpu_tests` for a target needs that target's wgpu-native library installed, and `data_tests` needs the target's miniaudio library (Odin's release ships it for Windows and macOS; for Linux run `build_miniaudio.sh` on Linux).

## Commands

Cloning a voice and speaking with it:

```
skald record my_voice                     # read prompts aloud; each take is checked
skald clone my_voice -o me.skald          # prepare, adapt the multi-speaker model, bundle (about 10 min on a GPU)
skald say --voice me.skald "Some text." -o out.wav     # CPU; --gpu for the GPU
skald bundle --voice clip.wav -o clip.skald            # a zero-shot voice from a few recordings
skald bundle-info me.skald                # check a bundle and print its description
```

Evaluating voices on a fixed benchmark list ([docs/evaluation_guide.md](docs/evaluation_guide.md)):

```
skald eval benchmarks/ljspeech.tsv --voice lj.skald             # MCD, F0 RMSE, voicing error, similarity, RTF
skald eval benchmarks/vctk.tsv --voice p225=p225.skald --voice p226=p226.skald   # one voice per speaker; EER
skald eval benchmarks/vctk.tsv --wavs other_system/            # score WAVs made elsewhere
```

Training and the steps behind those commands (`skald train acoustic|vocoder|speaker|g2p` runs the `*-train` commands):

```
skald phonemize "Dr. Smith paid $5.50."   # text to phonemes (CMUdict, then the G2P model)
skald g2p-train                           # train the G2P model; resumes a checkpoint in the run folder
skald g2p-eval --split test               # phoneme and word error rates of the G2P model
skald prepare ljspeech                    # prepare a dataset into <data root>/prepared/ljspeech; resumes
skald dataset-info <folder>               # summary of a prepared dataset
skald tts-train --hours 8                 # train the acoustic model for one session; run again to continue
skald tts-fit-pitch                       # fit a new pitch predictor to a trained model, stopping early
skald tts-say "Some text." -o out.wav     # synthesise from model files (Griffin-Lim)
skald voc-train --hours 2                 # train the vocoder for one session; run again to continue
skald vocode in.wav -o out.wav            # copy synthesis: audio -> log-mel -> vocoder
skald tts-say "Some text." --vocoder <data root>/runs/vocoder/vocoder.bin -o out.wav
skald spk-prepare train-clean-100 train-clean-360 dev-clean test-clean   # speaker-encoder features
skald spk-train --hours 2                 # train the speaker encoder for one session; run again to continue
skald spk-eval                            # equal error rates on dev-clean and test-clean
skald spk-similarity a.wav b.wav          # cosine similarity of two speakers' embeddings
skald record <folder>                     # recording mode: read prompts aloud, each take checked
skald prepare user <folder> me            # prepare your recordings (then spk-embed --audio <folder>)
skald tts-adapt p225 --mode cln           # clone a voice: adapt the multi-speaker model to one speaker
skald tts-say --model <data root>/runs/adapt/p225_cln/acoustic.bin --vocoder <data root>/runs/vocoder/vocoder.bin "Some text." -o out.wav
```

`skald --help` lists the options. Training uses the GPU when one is available; `say` uses the CPU unless given `--gpu`.

## Data

Datasets live under one data root: the folder named by the environment variable `SKALD_DATA`, or `data/` in the repository when it is unset (git ignores it). They are large, so keep the root outside cloud-synced folders such as OneDrive. Unpack each archive into the root as it comes:

| Dataset | Licence | Download | Expected path |
|---|---|---|---|
| LJSpeech 1.1 (2.6 GB packed, 3.6 GB unpacked; 13,100 clips, 24 h, one speaker, 22.05 kHz WAV) | public domain | [keithito.com/LJ-Speech-Dataset](https://keithito.com/LJ-Speech-Dataset/) `LJSpeech-1.1.tar.bz2` | `<root>/LJSpeech-1.1/` |
| LibriTTS-R dev-clean (1.3 GB packed, 24 kHz WAV), test-clean (1.3 GB) | CC BY 4.0 | [openslr.org/141](https://www.openslr.org/141/) `dev_clean.tar.gz`, `test_clean.tar.gz` | `<root>/LibriTTS_R/dev-clean/`, `<root>/LibriTTS_R/test-clean/` |
| LibriTTS-R train-clean-100 (8.1 GB packed, 54 h, 247 speakers), train-clean-360 (29 GB) | CC BY 4.0 | [openslr.org/141](https://www.openslr.org/141/) `train_clean_100.tar.gz`, `train_clean_360.tar.gz` | `<root>/LibriTTS_R/train-clean-100/` and so on |
| VCTK 0.92 (about 11 GB packed; 110 speakers, 48 kHz FLAC) | CC BY 4.0 | [datashare.ed.ac.uk/handle/10283/3443](https://datashare.ed.ac.uk/handle/10283/3443) `VCTK-Corpus-0.92.zip` | unzipped into `<root>/VCTK-Corpus-0.92/` (holding `txt/` and `wav48_silence_trimmed/`) |
| CMU Pronouncing Dictionary (3.6 MB) | BSD-style | `cmudict.dict` and `LICENSE` from [cmusphinx/cmudict](https://github.com/cmusphinx/cmudict) (tested with commit 74790861) | `<root>/cmudict/cmudict.dict` |
| CMU ARCTIC prompt list (77 KB; 1,132 phonetically balanced sentences from out-of-copyright Project Gutenberg texts), for `skald record` | free, from CMU's permissive ARCTIC distribution | `cmuarctic.data` from [festvox.org/cmu_arctic](http://festvox.org/cmu_arctic/) | `<root>/cmu_arctic/cmuarctic.data` |

LJSpeech, CMUdict, VCTK and the LibriTTS-R subsets dev-clean, test-clean, train-clean-100 and train-clean-360 are needed (the vocoder trains on train-clean-100, the speaker encoder on train-clean-100 and train-clean-360; VCTK's speakers are the cloning benchmark). The VCTK download (`DS_10283_3443.zip`, 11.7 GB) holds `VCTK-Corpus-0.92.zip`, which unpacks into `<root>/VCTK-Corpus-0.92/`. `skald prepare` writes prepared datasets to `<root>/prepared/` (LJSpeech takes about 3 GB there), `skald spk-prepare` writes the speaker encoder's feature caches to `<root>/prepared/speaker/` (about 14 GB for train-clean-100 and train-clean-360), training runs write to `<root>/runs/` (for example `<root>/runs/g2p`).

`data_tests` also reads files derived from the datasets under `<root>/derived/`; `python tools/ref/audio_data_ref.py <root>` and `python tools/ref/dsp_data_ref.py <root>` write them (see the scripts). The preparation tests also need the trained G2P model (`<root>/runs/g2p/g2p.bin`, from `skald g2p-train`) and the full LJSpeech and VCTK preparations (`skald prepare ljspeech`, `skald prepare vctk`).

## Layout

| Folder | Contents |
|---|---|
| `skald/` | the library packages (audio, DSP, text, data, the models and their training, inference, evaluation) |
| `cmd/skald/` | the command-line tool |
| `benchmarks/` | the fixed benchmark lists of `skald eval` (LJSpeech and VCTK held-out sentences), made by `tools/make_benchmarks` |
| `tests/` | CPU tests, one program; `tests/common/` holds code shared with the GPU tests |
| `cli_tests/` | the command-line flows: runs the built `skald` binary on tiny models and generated recordings in a temporary data root |
| `gpu_tests/` | GPU tests, a separate program because only it links wgpu-native |
| `data_tests/` | tests on real datasets, a separate program because CI has no datasets |
| `throughput/` | the S5 timing program: training steps of the planned models at three sizes (`odin run throughput -o:speed -- fs2 base gpu`); results in [docs/decisions/s5_throughput.md](docs/decisions/s5_throughput.md) |
| `docs/` | guides ([audio](docs/audio_guide.md), [DSP](docs/dsp_guide.md), [text](docs/text_guide.md), [data](docs/data_guide.md), [acoustic](docs/acoustic_guide.md), [vocoder](docs/vocoder_guide.md), [speaker encoder](docs/speaker_guide.md), [voices](docs/voice_guide.md), [evaluation](docs/evaluation_guide.md)), [getting started](docs/getting_started.md), [training](docs/training_guide.md), the [end-to-end example](docs/example_vctk.md) and the [safety guide](docs/safety_guide.md) |
| `tools/ref/` | Python scripts that compute reference values for the tests, and the dev-only ECAPA and Whisper checks (development only; plain `python` with torch 2.1.0) |
| `tools/make_benchmarks/` | rebuilds `benchmarks/` from the prepared datasets (`odin run tools/make_benchmarks -- benchmarks`) |
| `wotan/` | the wotan submodule |

CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) builds the tool, runs `tests`, `cli_tests` and `gpu_tests`, and builds `data_tests` on Windows, macOS (arm64) and Linux.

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
| `tests` | `take_check_test` | the recording mode's take checks on seven generated takes: peak, noise and speech levels and the speech span equal numpy's and `librosa.effects.trim`'s (6e-13), and each take gets the problems it was made with (clipped, too quiet, noisy, cut off, too short); digital silence is empty |
| `tests` | `audio_device_test` | recording and playback on miniaudio's null backend (no audio hardware needed): two takes of 0.3 s return silence of about the right length; playback returns |
| `tests` | `fft_test` | complex FFT, inverse FFT, real FFT and inverse real FFT equal `numpy.fft` on lengths 1 to 4096, including primes (within 1e-12 of the largest output) |
| `tests` | `stft_test` | STFT (reflect and constant padding, short window, uncentred with n_fft 1000), iSTFT at three lengths and frame energy equal librosa's (1e-10 relative); `istft(stft(x))` gives back `x` |
| `tests` | `mel_test` | Slaney and HTK mel filterbanks and the 100-band log-mel features equal librosa's (float64) |
| `tests` | `f0_test` | YIN and pYIN equal `librosa.yin`/`pyin` on a harmonic glide: every frame's F0, voicing and voicing probability |
| `tests` | `griffin_lim_test` | Griffin-Lim after 8 and 32 iterations gives librosa's waveform and spectral convergence |
| `tests` | `dtw_mcd_test` | the DTW path and cost equal `librosa.sequence.dtw`'s; mel cepstrum and MCD-DTW equal a scipy/numpy computation |
| `tests` | `mel_inverse_test` | the pseudo-inverse of the 100-band filterbank equals `numpy.linalg.pinv` (within 1e-14), and so does the magnitude it gives |
| `tests` | `normalize_test` | the text normaliser turns each of 73 inputs (numbers, years, ordinals, dates, times, currency, units, abbreviations, punctuation) into its expected text |
| `tests` | `phoneme_lexicon_test` | the 69 ARPAbet symbols round-trip; the dictionary parser handles alternatives, comments, case and bad lines |
| `tests` | `frontend_test` | text becomes lexicon phonemes, word boundaries and punctuation; an unknown word without a G2P model fails |
| `tests` | `g2p_metrics_test` | edit distance with and without stress |
| `tests` | `g2p_parity_test` | the G2P transformer equals a PyTorch copy with the same weights: loss (exact), every gradient (4e-14), the first 60 of 150 Adam steps (1e-12) and the greedy decoding afterwards |
| `tests` | `g2p_resume_test` | training resumed from a checkpoint (with dropout) ends with bit-identical parameters; the model file round-trips |
| `tests` | `data_pipeline_test` | generated recordings (four sample rates, mono and stereo) are prepared; the stored log-mel, F0 and energy equal the S2 features computed again; a too-short clip and an unknown word are left out with their reason; a preparation stopped after one shard and resumed writes identical files; other settings in the same folder are refused; batches hold every utterance once, masks exactly on the real frames, zero padding |
| `tests` | `prompts_test` | prompt lists in Festival form (CMU ARCTIC) and as plain sentences parse; malformed and empty lists are refused |
| `tests` | `data_split_test` | utterance and speaker splits (speakers never on both sides), epoch plans (deterministic, every kept utterance once, within the batch limits, under 10 % padding) |
| `tests` | `acoustic_align_test` | the alignment prior equals the reference (which matches scipy's beta-binomial); monotonic alignment search gives the reference durations (which equal a brute-force search) |
| `tests` | `acoustic_parity_test` | the acoustic model equals a PyTorch copy with the same weights: the aligner's durations, every loss term (5e-16), every gradient (8e-14) and 40 Adam steps |
| `tests` | `acoustic_speaker_parity_test` | the multi-speaker model (speaker projection, conditional layer norms) equals the PyTorch copy: losses, every gradient (4e-14), 40 Adam steps |
| `tests` | `acoustic_adapt_parity_test` | adaptation in each mode (embedding, cln, decoder) equals the PyTorch copy with the same parameters frozen: gradients of the trained parameters (1e-15) and 40 Adam steps; every frozen parameter unchanged |
| `tests` | `acoustic_resume_test` | acoustic training (with dropout) resumed from a checkpoint ends with bit-identical parameters, single- and multi-speaker |
| `tests` | `acoustic_warm_start_test` | a multi-speaker model started from a single-speaker model computes exactly what that model computes |
| `tests` | `acoustic_voice_file_test` | an adapted model computes what the base model computes with its voice as the speaker embedding, synthesises in its voice, and its file round trip (voice included) is exact |
| `tests` | `acoustic_adapt_test` | adaptation on generated recordings: the speaker split is disjoint and fills the minutes asked for; two runs give identical parameters and saved models; frozen parameters unchanged; the saved model has the lowest dev mel L1 |
| `tests` | `acoustic_pitch_reset_test` | the pitch predictor reset renews only the pitch predictor and clears only its Adam state |
| `tests` | `acoustic_pitch_fit_test` | the pitch-fit loss equals the full forward pass's pitch term, and only the pitch predictor gets gradients |
| `tests` | `acoustic_encoder_symbols_test` | a new base model's encoder output depends on the symbols, not only on the positions |
| `tests` | `run_log_columns_test` | a run log with other columns is rewritten under the new header, values kept by column name |
| `tests` | `vocoder_parity_test` | the vocoder (generator, period and resolution discriminators, mel, hinge and feature-matching losses, the AdamW step of both networks) equals a PyTorch copy with the same weights that uses `torch.istft`, `torch.stft` and librosa's filterbank: the generated audio (2e-13), every loss term (3e-15), every gradient (1e-13) and 10 GAN steps |
| `tests` | `vocoder_resume_test` | vocoder training on generated recordings resumed from a checkpoint ends with bit-identical generator and discriminators |
| `tests` | `speaker_parity_test` | the speaker encoder (3 LSTM layers, linear, ReLU, normalisation), the GE2E loss and the training step (0.01 gradient scaling of the similarity parameters, clipping at 3, Adam) equal a PyTorch copy with the same weights that uses `torch.nn.LSTM`: the embeddings (6e-16), the loss (5e-16), every gradient (2e-14) and 5 steps |
| `tests` | `speaker_eer_test` | the equal error rate and its threshold equal the crossing of `sklearn.metrics.roc_curve`'s ROC (with a tie between classes); separated scores give 0, identical ones 0.5 |
| `tests` | `speaker_features_test` | the encoder's features (silence trimmed, scaled to -30 dBFS RMS, 40-band log-mel at 16 kHz) equal librosa's (2e-14 relative) |
| `tests` | `speaker_windows_test` | the positions of the 160-frame windows over utterances of several lengths |
| `tests` | `speaker_cache_test` | the feature cache of generated recordings (3 speakers, 2 chapters, 16 and 24 kHz) holds every utterance with its speaker and chapter, skips a silent file, stores exactly the features computed again (as float32), and is reused by a second build |
| `tests` | `speaker_resume_test` | speaker-encoder training resumed from a checkpoint ends with bit-identical parameters |
| `tests` | `speaker_augment_test` | the generated noise mels (β 0 and 2) match the log-mel of real white and brown noise per band; augmented training batches are reproducible from the seeds and their unaugmented windows equal the batch without augmentation |
| `tests` | `bundle_round_trip_test` | a tiny voice bundled in f32 and f64: saving the loaded bundle gives the same bytes; f64 weights equal the model files', f32 weights equal them rounded to f32; description, speaker embedding, dictionary and an unknown (later-version) section survive |
| `tests` | `bundle_errors_test` | a flipped weight or checksum byte, a truncated, foreign or newer file are refused with their reason; a zero-shot voice without (or with a wrong-length) speaker embedding, a vocoder of other mel bands, a non-CMUdict dictionary and a wrong model file are refused |
| `tests` | `sentence_spans_test` | text is split after . ? !, a long sentence after , ; : or else at a word boundary or a cut; the pauses between parts |
| `tests` | `speak_test` | speaking a two-sentence text from a bundle equals the front end, acoustic model and vocoder run by hand per sentence, with the pauses |
| `tests` | `eval_scores_test` | the per-utterance scores of two harmonic glides (different timing, pitch range and level) equal a librosa/numpy computation: MCD-DTW and F0 RMSE (Hz, cents) within 1e-9, DTW path length, voiced pairs and voicing decision error exactly; a signal against itself scores zero |
| `tests` | `eval_f0_errors_test` | F0 RMSE and voicing decision error on a hand-made path; no pair voiced in both gives NaN |
| `tests` | `eval_benchmark_test` | benchmark lists parse into rows, roles and speakers; a wrong header, a short row, an unknown role, bad sample positions, an empty text or a repeated test id are refused with their line |
| `tests` | `eval_trials_test` | enrolments and target / non-target trials by cosine |
| `cli_tests` | (one program) | on tiny models and 14 generated takes, the built binary: `record --check`, `prepare user`, `train acoustic` (resuming a tiny checkpoint), `clone`, `bundle-info`, `say` (WAV and real-time factor), a zero-shot f64 `bundle` and `say` with it, `eval` of the cloned voice on a two-speaker list (WAVs, EER, RTF) and of the recordings against themselves with `--wavs` (all scores zero); a damaged bundle, `say` without `--voice`, a multi-speaker `bundle` without `--voice`, an unknown `train` model, `eval` without voices and with a speaker not in the list fail with their exit codes |
| `gpu_tests` | `gpu_mlp_training_test` | the same steps on the GPU agree with torch to 1e-5 (the GPU computes in f32), with no CPU fallback |
| `gpu_tests` | `gpu_g2p_parity_test` | the G2P parity run on the GPU agrees with torch to f32 precision (loss, gradient norms, the first 30 training losses), with no CPU fallback |
| `gpu_tests` | `gpu_acoustic_parity_test` | the acoustic parity run on the GPU: the same durations, losses and gradient norms to f32 precision, the first 20 training losses, no CPU fallback |
| `gpu_tests` | `gpu_acoustic_speaker_parity_test` | the same for the multi-speaker model |
| `gpu_tests` | `gpu_acoustic_adapt_parity_test` | the adaptation parity runs (three modes) on the GPU: gradient norms and the first 20 training losses to f32 precision, frozen parameters unchanged, no CPU fallback |
| `gpu_tests` | `gpu_vocoder_parity_test` | the vocoder parity run on the GPU: audio, losses and gradient norms to f32 precision, 10 GAN steps, no CPU fallback; a second run is bitwise identical |
| `gpu_tests` | `gpu_speaker_parity_test` | the speaker-encoder parity run on the GPU: embeddings, loss and gradient norms to f32 precision, 5 steps, no CPU fallback; a second run is bitwise identical |
| `gpu_tests` | `gpu_speak_test` | a tiny voice bundle speaks a text on the GPU as on the CPU: same parts and length, samples within 1e-4 of the peak, no CPU fallback |
| `data_tests` | `libritts_audio_test` | on three LibriTTS-R dev-clean utterances: WAV samples equal soundfile's; resampling to 16 and 44.1 kHz equals scipy; loudness equals pyloudnorm; trim and split equal librosa |
| `data_tests` | `flac_mp3_decode_test` | the same utterances, written as FLAC and MP3 by soundfile: the FLAC decodes to exactly the original WAV samples; the MP3 has soundfile's length, samples within 1e-4 and energy within 1e-5 of soundfile's decode |
| `data_tests` | `dsp_speech_test` | on the same utterances: pYIN agrees with `librosa.pyin` on at least 98 % of voicing decisions and within 1 % on F0; log-mel equals librosa's (1e-10 relative); 32 Griffin-Lim iterations reach librosa's spectral convergence, and the MCD-DTW to the original equals the reference |
| `data_tests` | `eval_speech_test` | on the same utterances: a recording against a copy slowed to 1.1 times its length, and two different speakers; MCD-DTW and path length equal the librosa/numpy computation, F0 RMSE within 1 % and voicing decision error within 0.01 (pYIN's voicing on real speech agrees with librosa's on at least 98 % of frames) |
| `data_tests` | `cmudict_test` | the real CMUdict loads (over 120,000 words), known words have their pronunciations, the train/dev/test split has its 93/2/5 % shares, and a sentence converts fully |
| `data_tests` | `ljspeech_prepare_test` | LJSpeech lists 13,100 utterances; preparing the first 48 stores exactly the S2 features of each WAV file, stopped after one shard and resumed gives identical files, batches have exact masks; the full preparation in `<root>/prepared/ljspeech` (`skald prepare ljspeech`) accounts for all 13,100 utterances and a sample of them equals the S2 features |
| `data_tests` | `libritts_prepare_test` | LibriTTS-R dev-clean lists its utterances and 40 speakers; every 100th utterance is prepared with exactly the S2 features; the speaker split keeps speakers apart |
| `data_tests` | `vctk_prepare_test` | VCTK lists the 44,283 mic1 utterances with transcripts of 109 speakers (as a Python walk of the folders counts); the full preparation (`skald prepare vctk`) accounts for all of them, and a sample decoded from the 48 kHz FLAC files equals the S2 features |
| `data_tests` | `speaker_cache_data_test` | the speaker feature cache of LibriTTS-R dev-clean holds all 5,736 utterances of its 40 speakers; on the three utterances of `libritts_audio_test` the encoder's features equal librosa's after `scipy.signal.resample_poly` to 16 kHz (1e-10 relative; stored as float32, 1e-6) |
| `data_tests` | `speaker_augment_data_test` | the encoder's mel-domain channel EQ, noise mixing and reverberation on a dev-clean utterance are much closer to the log-mel of the same done on audio than the clean log-mel is; `augment_window` keeps the energy and the floor |

Reference values come from [tools/ref/mlp_step.py](tools/ref/mlp_step.py), [tools/ref/audio_ref.py](tools/ref/audio_ref.py) (which also writes the WAV fixtures in `tests/data/audio/`), [tools/ref/dsp_ref.py](tools/ref/dsp_ref.py), [tools/ref/g2p_ref.py](tools/ref/g2p_ref.py), [tools/ref/acoustic_ref.py](tools/ref/acoustic_ref.py), [tools/ref/take_ref.py](tools/ref/take_ref.py), [tools/ref/vocoder_ref.py](tools/ref/vocoder_ref.py), [tools/ref/speaker_ref.py](tools/ref/speaker_ref.py), [tools/ref/mel_inverse_ref.py](tools/ref/mel_inverse_ref.py), [tools/ref/bundle_ref.py](tools/ref/bundle_ref.py) (an independent reader of voice bundles, run on real bundles), [tools/ref/eval_ref.py](tools/ref/eval_ref.py), and, for `data_tests`, [tools/ref/audio_data_ref.py](tools/ref/audio_data_ref.py), [tools/ref/dsp_data_ref.py](tools/ref/dsp_data_ref.py), [tools/ref/speaker_data_ref.py](tools/ref/speaker_data_ref.py) and [tools/ref/eval_ref.py](tools/ref/eval_ref.py) with the data root.

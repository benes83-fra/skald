# Skald: voice cloning in Odin on wotan

Status (2026-12-11): Part W is done. The wotan extensions W1–W7 are implemented, tested and committed in the wotan repo (section 5 lists what each one delivered). Part S (skald itself) has started: S0 is done locally and waits for its first CI run (see S0); S1 (audio I/O), S2 (DSP core) and S3 (text front end, G2P trained) are done locally; S4 (data pipeline, LJSpeech prepared) is done locally; S5 (throughput gate) is done: model sizes and datasets are decided in `docs/decisions/s5_throughput.md`. S6 (single-speaker TTS with Griffin-Lim) is done: milestone M1 is reached. S7 (neural vocoder) is done: milestone M2 is reached. S8 (speaker encoder) is done. S9 (multi-speaker acoustic model) is done: milestone M3 (zero-shot) is reached. S10 (cloning by adaptation, recording mode) is done: milestone M4 (voice cloning) is reached. S11 (consent and watermark) is optional and deferred. S12 (voice bundles and the user-facing CLI) is done, CI green on all three platforms. S13 (evaluation harness) and S14 (guides and the end-to-end example) are done locally. Working name "skald" (Norse court poet), changeable.

## 1. Goal

A command-line tool and library, written in Odin, that

1. trains text-to-speech models from scratch with **wotan** as the training backbone (autograd, layers, optimizers, WebGPU backend),
2. clones a voice: given 5–30 minutes of consented recordings of a target speaker, produces a model that speaks arbitrary English text in that voice,
3. optionally does zero-shot cloning from a short reference clip (lower quality, same models),
4. runs on Windows, macOS (Intel and Apple Silicon) and Linux, on CPU everywhere and on GPU wherever WebGPU has an adapter.

### Non-goals (for this spec)

- Speech recognition. Training transcripts come from the user or from the recording mode (WP S10), not from an ASR model.
- Languages other than English. The text front end has a language interface so others can be added later.
- Using pretrained third-party weights at runtime. Every model is trained by skald on openly licensed data; pretrained models may only be used at development time as validation references.
- Real-time streaming synthesis. Batch synthesis comes first; streaming is listed as a later extension.

### Dependencies

| Dependency | Why it is needed | Where used |
|---|---|---|
| Odin compiler + `core:` | language | everywhere |
| wotan (git submodule, pinned commit) | tensors, autograd, layers, optimizers, GPU | training and inference |
| `vendor:wgpu` (already used by wotan) | GPU training/inference; Metal on macOS, Vulkan on Linux, D3D12/Vulkan on Windows | optional at runtime: CPU fallback when no adapter |
| `vendor:miniaudio` (ships with Odin) | decode FLAC/MP3 datasets, microphone recording, playback | isolated in one package (`skald/audio_device`, `skald/audio_decode`); WAV works without it |

Nothing else at runtime. Python (NumPy, SciPy, librosa, torch, torchaudio) is used only at development time to produce reference values for tests, exactly as in wotan.
Note: on Linux and macOS, `vendor:miniaudio` needs its C library built once (`make -C vendor/miniaudio/src`); the build docs and CI must cover this.

## 2. Architecture

Pipeline (TTS with speaker conditioning, FastSpeech 2–style acoustic model, Vocos-style vocoder):

```
text ─► normaliser ─► G2P (CMUdict + trained G2P model) ─► phoneme IDs
                                                              │
reference audio ─► speaker encoder (GE2E d-vector) ──────────►│ speaker embedding
                                                              ▼
            acoustic model: phoneme encoder → variance adaptor (duration, pitch, energy)
                            → length regulator → mel decoder     ──► log-mel (100 bins, 24 kHz, hop 256)
                                                                        │
                                                    vocoder (Vocos: ConvNeXt → STFT mag/phase → iSTFT)
                                                                        ▼
                                                              waveform ─► (watermark, S11) ─► WAV
```

Training-only components:

- **Aligner**: an attention between phonemes and mel frames with a diagonal prior, trained with a forward-sum (CTC-style) loss, then hard alignments by monotonic alignment search (MAS, a dynamic programme in plain Odin). This gives phoneme durations without an external forced aligner.
- **Vocoder discriminators**: multi-period (MPD) and multi-resolution spectrogram (MRD) discriminators, with feature-matching, least-squares GAN and mel L1 losses.

### Why these choices

- **Text-to-speech rather than speech-to-speech conversion.** Good voice conversion needs a speaker-independent content encoder, which in practice means a large self-supervised model (HuBERT/WavLM class). Training one from scratch is out of reach for this backbone. TTS needs only transcripts, which the recording mode supplies. Conversion stays a later extension that can reuse the speaker encoder and vocoder.
- **Non-autoregressive acoustic model (FastSpeech 2 style).** It trains stably, is fast at inference and fits wotan's existing blocks (transformer encoder, conv1d, layer norm). Autoregressive or diffusion models need far more compute.
- **Vocos rather than HiFi-GAN.** Vocos runs at frame rate (one STFT frame per mel frame) and has no deep stack of transposed-convolution upsampling, so fewer and larger ops. wotan's GPU path costs about 1.35 µs of encoding per kernel launch, so fewer, larger launches suit it better. Vocos is also cheaper on CPU at inference. HiFi-GAN stays as a fallback if Vocos quality is not reached (WP S7 decision point).
- **Cloning by adaptation, with zero-shot as a bonus.** Fine-tuning a speaker-conditioned base model on minutes of target audio gives far better similarity than zero-shot embedding alone, at modest compute. Both use the same models.
- **24 kHz, 100 mel bins, n_fft 1024, hop 256** (about 94 frames per second). This matches LibriTTS-R and the published Vocos 24 kHz configuration, so the reference comparisons are like for like.

## 3. What wotan provides and what is missing

Present before this project (checked in the wotan source, 2026-11-22):

- Tensors: f64 on the host, f32 on the device, rank ≤ 4 (`shape: [4]int`), autograd, graph scopes.
- `tensor_conv1d` (channels-last `[B, T, C]`, dilation, asymmetric padding, with GPU kernel); `tensor_conv2d`.
- Transformer encoder/decoder blocks, multi-head and masked attention, flash attention, layer/RMS norm, LSTM/GRU (GPU kernels), embedding, dropout, GELU/leaky ReLU/tanh/sigmoid/softplus/exp/log/sqrt.
- AdamW with warmup/cosine schedules, `clip_grad_norm`, GAN scaffolding (`nn/gan.odin`), checkpoint persistence (`nn/persistence.odin`).
- Portable SIMD in `linalg` with an AVX2 path gated on `ODIN_ARCH == .amd64`, so arm64 builds take the portable path.

The gaps skald needed were general tensor features, so they went into **wotan** (library-API rule), each with CPU and GPU kernels, torch reference tests and guide updates. All are closed:

| Gap | Needed for | Closed by |
|---|---|---|
| `abs`, `sin`, `cos`, `sign`, L1 loss, masked mean/sum | mel L1 loss, Vocos phase output, masked losses on padded batches | W1 |
| conv1d **stride** and **groups** (depthwise) | STFT as a strided conv with a fixed DFT basis; ConvNeXt depthwise convs | W2 |
| overlap-add (fold) | iSTFT in the Vocos head | W3 (`conv_transpose1d` only if the HiFi-GAN fallback is taken) |
| conv2d with rectangular kernel and stride (`(k,1)`, `(s,1)`) | MPD and MRD discriminators | W4 |
| gather / index-select along time with scatter-add backward | length regulator (expand phonemes by durations) | W5 |
| slice and pad along time | random segment training for the vocoder, batch padding | W5 |
| CTC / forward-sum loss | aligner training | W6 |
| rank-4 shape limit | `[B, T, C]` with an extra head or period axis must fit in 4 dims | a layout rule, not an op: the W7 model sketches of FastSpeech 2, Vocos and the MPD/MRD discriminators all fit |

Known wotan issues that may bite: constant-only graphs cannot be freed by `tensor_free_graph` (relevant for fixed DFT/mel bases; keep them outside graphs as plain constants), and f32 drift of parameters with zero gradient under Adam on the GPU (documented in the wotan GPU guide).

## 4. Repository layout

```
skald/
  wotan/                 git submodule, pinned
  skald/
    audio/               WAV read/write, resampling, loudness, trimming (pure Odin)
    audio_decode/        FLAC/MP3 via vendor:miniaudio
    audio_device/        mic recording and playback via vendor:miniaudio
    dsp/                 FFT, STFT/iSTFT, mel filterbank, F0, DTW, MCD, Griffin-Lim
    text/                normalisation, phoneme set, CMUdict, G2P model
    data/                dataset preparation, feature cache, bucketing, batching
    models/              aligner, acoustic, speaker encoder, vocoder, discriminators
    train/               training loops, checkpoints, logging
    infer/               synthesis pipeline, model bundle format
    safety/              consent, watermark, metadata (S11, optional)
    eval/                objective metrics
  cmd/skald/             CLI
  tests/                 CPU tests (one entry point)
  gpu_tests/             GPU tests (SKIP without adapter)
  data_tests/            tests on real datasets (built in CI, run locally)
  tools/ref/             Python scripts that produce reference values (dev only)
  docs/
```

Builds run from the repo root with no extra flags: packages import wotan by relative path (`../wotan/wotan/tensor` from a top-level folder), as wotan's own examples do.

## 5. Work packages

Each WP is self-contained: it ends with code, tests, docs and an acceptance check, and leaves the tool in a working state. Sizes: S ≈ days, M ≈ 1–2 weeks, L ≈ several weeks (wall-clock training time excluded).

Conventions for every WP:

- Validation against an outside reference (NumPy/SciPy, librosa, torch/torchaudio, or the published reference implementation of a model, run with the same weights). Tolerances are stated in the test.
- Real data stays real: a missing dataset is a counted test failure, never mocked.
- Docs describe current behaviour for newcomers.
- Training runs are reproducible from a fixed seed and a config file stored with the checkpoint.

### Part W: wotan extensions (in the wotan repo, under wotan's own rules)

All seven are done (2026-11-22/23). Each entry below keeps the original plan and adds a **Done** paragraph: what was built, how it was validated, the wotan commit, and where the result differs from the plan. The wotan guides (`tensor_guide.md`, `gpu_guide.md`) describe the APIs; `test_catalog.md` lists the tests.

**W1. Elementwise ops and masked reductions (S)**
`tensor_abs`, `tensor_sin`, `tensor_cos`, `tensor_sign`, `tensor_l1_loss`, `tensor_masked_mean`/`sum` (mask as a `[B, T]` constant). CPU and GPU kernels.
Accept: forward and gradients match torch to 1e-12 (CPU) and 1e-5 (GPU) on random inputs, including the non-differentiable point of `abs` (torch convention: gradient 0).
**Done** (commit 88f6a1e). Ops `.Abs`, `.Sin`, `.Cos`, `.Sign`, `.L1Loss` and `.MaskedSum` (behind `tensor_masked_sum` and `tensor_masked_mean`; the mask is a `[]f64` of weights), plus `sequence_mask(lengths, T)`. `math_ops_reference_test` matches torch to about 1e-16; the GPU agrees with the CPU to f32 precision.

**W2. Strided and grouped conv1d (M)**
Add `stride` and `groups` to `tensor_conv1d` and `Conv1dLayer`; GPU im2col kernel updated.
Accept: matches `torch.nn.functional.conv1d` (stride 1–4, groups 1 / C_in, dilation, padding) forward and backward; a strided conv with a fixed DFT basis reproduces `torch.stft` (centred, Hann window) magnitudes to 1e-10.
Speed: A/B in `-o:speed`; stride-1 groups-1 must not get slower.
**Done** (commit 51b8f4d). `tensor_conv1d` and `Conv1dLayer` take `stride` and `groups`; checkpoints store them. GPU: groups 1 runs through im2col with the stride, groups > 1 through direct grouped kernels. `conv1d_reference_test` matches torch conv1d to 1e-15 and `torch.stft` magnitudes to 5e-14. The stride-1, groups-1 A/B was neutral.

**W3. Overlap-add / transposed conv1d (M)**
`tensor_overlap_add` (frames `[B, F, n_fft]` → signal with hop and window-sum normalisation), and `tensor_conv_transpose1d` if the HiFi-GAN fallback is taken.
Accept: overlap-add of an iDFT matches `torch.istft` to 1e-10; gradient check against torch.
**Done** (commit 76b06bc; `start` added in W7). `tensor_overlap_add(frames [B, F, N], hop, window, center, length, start)` → `[B, L]`, with window-sum normalisation; `start` sets where the first frame begins (Vocos uses "same" padding, so its first frame starts before sample 0). `overlap_add_reference_test` matches `torch.istft` to 9e-16, `F.fold` exactly, and an STFT → iSTFT round trip to 3e-15. `tensor_conv_transpose1d` was not built: Vocos is the primary vocoder, so it is needed only if S7 falls back to HiFi-GAN.

**W4. Rectangular conv2d (S)**
`kH ≠ kW`, `stride_h ≠ stride_w`, `pad_h ≠ pad_w`.
Accept: torch match for the MPD shapes (`(5,1)` kernels, `(3,1)` strides) and MRD shapes.
**Done** (commit 23d7b93). `tensor_conv2d` takes `stride_w` and `pad_w` (default: same as height); `Conv2dLayer` has `kernel_w`, `stride_w` and `padding_w`, and checkpoints store them. `conv2d_rect_reference_test` matches torch on the MPD and MRD shapes to 2.4e-15. The square-conv A/B was neutral.

**W5. Time indexing ops (M)**
`tensor_index_select_time` (gather frames by an index list, scatter-add backward), `tensor_slice_time`, `tensor_pad_time`, and `tensor_concat` along time if not already covered.
Accept: torch `index_select`/`narrow`/`pad` forward and backward match; length regulator built from these matches a reference `repeat_interleave`.
**Done** (commit 22fea61). One op, `.IndexSelectTime`, behind `tensor_index_select_time` (index −1 gives a zero step), `tensor_slice_time`, `tensor_pad_time` (zero, reflect, replicate), `length_regulator_indices` and `tensor_length_regulate(x, durations, max_len)` (returns the lengths too). Concatenation along time was already there (`tensor_concat(dim = 1)`). The GPU backward uses an inverse index map built on the CPU, so it is deterministic. `time_index_reference_test` matches torch exactly.

**W6. CTC / forward-sum loss (M)**
`tensor_ctc_loss` (log-space dynamic programme, blank index, variable target and input lengths, `reduction` mean/sum, zero-infinity option).
Accept: matches `torch.nn.functional.ctc_loss` forward and gradient to 1e-9 on random batches, including impossible alignments.
**Done** (commit ad90482). `tensor_ctc_loss(log_probs [N, T, C], targets, input_lengths, target_lengths, blank, reduction, zero_infinity)` and `tensor_log_softmax`. The gradient with respect to `log_probs` is the true one (minus the posterior); torch's `ctc_loss` returns that plus `exp(log_probs)`, and the two agree once a log-softmax is in front. GPU: one workgroup per sample for the alpha and beta passes. `ctc_reference_test` (11 cases) matches torch to 4.9e-15, including impossible alignments (+inf, or 0 with `zero_infinity`).

**W7. Memory and throughput check for audio-sized graphs (S)**
Profile a FastSpeech 2–sized and a Vocos-sized training step (batch 16, 10-s clips) on CPU and GPU: peak memory, step time, launches per step. Fix leaks found. Results feed the S5 gate.
**Done** (commits c4065f9, 792950c, 977b474, 9c3ec06). The profiler is `examples/audio_profile` in wotan (`fs2`, `vocos`, `vocos_gan`; CPU or GPU; steps; batch). It builds the models from wotan layers at their published sizes: FastSpeech 2 (34.7 M parameters, 120 phonemes and 938 frames per clip), the Vocos generator with a mel L1 loss (13.5 M) and a full Vocos GAN step with MPD and MRD (55.2 M, 1-s segments). It prints step time, peak memory, launches and CPU fallbacks, and checks for leaks.

Results on the developer's laptop (RTX 3060 Laptop GPU with 6 GB, Ryzen 7 6800H, 31 GB). Every run is leak-free with no CPU fallback:

| Step | Batch | CPU: time, peak memory | GPU: time, memory pool |
|---|---|---|---|
| FastSpeech 2, 10 s | 4 | 5.9 s, 4.4 GB | 0.46 s, 2.2 GB |
| FastSpeech 2, 10 s | 8 | 11.0 s, 7.7 GB | 0.93 s, 3.9 GB |
| Vocos generator, 10 s | 4 | 4.3 s, 5.1 GB | 0.19 s, 2.4 GB |
| Vocos generator, 10 s | 8 | 8.0 s, 9.7 GB | 0.38 s, 4.5 GB |
| Vocos GAN step, 1 s | 4 | 16.8 s, 5.7 GB | 0.74 s, 3.1 GB |
| Vocos GAN step, 1 s | 8 | 31.1 s, 9.7 GB | 1.5 s, 5.3 GB |

Findings for S5:
- **Batch 16 does not fit on a 6 GB GPU** for any of the three: they need about 7.4 GB (FastSpeech 2), 8.8 GB (Vocos) and 9.7 GB (GAN) in use. Batch 8 fits all three. On the CPU, batch 16 needs 14 to 19 GB of host memory.
- The GPU is 12 to 23 times faster than the CPU on these steps. A CPU step takes 4 to 31 s, so full training runs need the GPU.

Fixed in wotan along the way:
- CPU `conv1d` with groups 1 now uses im2col and the SIMD matrix product (it had been about 250 times slower than an equivalent product).
- The graph arena reuses the smallest free chunk that fits (the GAN step's arena had grown without bound), and conv2d temporaries live on the heap.
- Attention takes a `key_padding` mask of `[batch, seq_k]` values instead of a full `[batch·heads, S, S]` mask; FastSpeech 2's GPU step at batch 8 went from 1.51 to 0.92 s.
- GPU training keeps no f64 host copies of parameters, gradients or optimizer state (32 bytes per parameter saved).
- The GPU buffer pool rounds to four size classes per doubling instead of powers of two (pools 12–26 % smaller), gives memory back when shapes change from step to step, retries after freeing its cache when the device runs out of memory, and reports a plain out-of-memory message. This made the GAN step fit at batch 8.
- `graph_end` returns buffers so that each step gets the same ones, so kernel bindings are reused from the cache.

### Part S: skald

**S0. Skeleton, build and CI on three platforms (S)**
Repo, wotan submodule, test entry points, a trivial CLI (`skald --version`), GitHub Actions on `windows-latest`, `macos-latest` (arm64) and `ubuntu-latest`: build, CPU tests, GPU tests (they SKIP without an adapter). The miniaudio C library is built in CI on Linux (Odin ships it for Windows and macOS). Cross-target type checks (`odin check -target:darwin_arm64`, `linux_amd64`) run locally too.
Accept: green CI on all three platforms; a test that runs on all three proves that a wotan training step works (tiny MLP).
**Done locally** (2026-11-23), CI not yet run: git repository with wotan as a submodule at 9c3ec06 (`https://github.com/benes83-fra/wotan.git`); `cmd/skald` (`--version`, `--help`); `tests/` with `mlp_training_test` (three Adam steps of a 3-4-2 tanh MLP against torch: 2e-17 on Windows) and `gpu_tests/` with the same on the GPU (8.5e-7 on an RTX 3060, no CPU fallback; SKIP without an adapter); `.github/workflows/ci.yml` for Windows, macOS 14 (arm64) and Ubuntu (Odin dev-2026-11 via `laytan/setup-odin`, wgpu-native v29.0.1.1 downloaded into Odin's vendor folder, miniaudio built on macOS and Linux). Cross-target type checks pass for `cmd/skald` and `tests` on `darwin_arm64` and `linux_amd64`; `gpu_tests` needs the target's wgpu-native library to type-check. All text files use LF (`.gitattributes`). Open: push to GitHub and confirm green CI on all three platforms.

**S1. Audio I/O (S)**
WAV read/write (PCM 16/24/32-bit, float32, mono and stereo, `LIST`/`INFO` metadata), downmix, polyphase windowed-sinc resampler, peak and RMS/LUFS-style loudness normalisation, energy-based silence trimming and splitting. FLAC/MP3 decoding via `audio_decode`.
Accept: round trip is bit-exact; resampler matches `scipy.signal.resample_poly` (Kaiser window) to 1e-6 RMS on 44.1→24 kHz and 16→24 kHz; decoded LibriTTS-R FLAC equals `soundfile` output exactly.
**Done locally** (2026-11-23). `skald/audio` (pure Odin): the `Audio` buffer (float64, interleaved, ±1 full scale, so PCM up to 32 bits converts exactly), WAV read/write (PCM 16/24/32, float32, plain and extensible, any channel count, LIST/INFO; the writer uses scipy's and libsndfile's minimal layout), downmix, `resample` (a port of `resample_poly` with firwin and Kaiser β 5), peak/RMS levels, BS.1770-4 integrated loudness (filters and gating as pyloudnorm) with peak and loudness normalisation, and `trim`/`split_on_silence` (as `librosa.effects.trim`/`split`). `skald/audio_decode`: FLAC and MP3 through miniaudio (FLAC decoded as integers). `skald/data`: the data root (`SKALD_DATA`, else `data/`). Guide: `docs/audio_guide.md`.
Validation. CPU suite (`tests/`, fixtures written by `tools/ref/audio_ref.py`): 7 WAV files from scipy and libsndfile decode to soundfile's samples exactly, 6 re-encode byte-identical and all formats round-trip exactly through a file; the resampler matches scipy to 1.8e-14 (44.1→24, 16→24, 24→16 kHz, a 10-sample input); loudness matches pyloudnorm to 3.6e-15 dB; trim/split intervals equal librosa's at 20/40/60 dB. New program `data_tests/` (real data, `tools/ref/audio_data_ref.py`), on three LibriTTS-R dev-clean utterances: samples equal soundfile's, resampling to 16 and 44.1 kHz within 5.5e-13 of scipy, loudness within 7.1e-15 dB, trim/split equal librosa's.
Differs from the plan: LibriTTS-R ships 16-bit WAV, not FLAC (VCTK is the planned dataset that needs FLAC). The FLAC check therefore uses lossless FLAC copies of the same utterances written by soundfile: they decode to exactly the original WAV samples. MP3 copies decode with soundfile's length, samples within 1.5e-5 of soundfile's decoder. Two details follow librosa rather than intuition: silence is relative to the loudest frame, so an all-zero clip is kept whole; and frame levels are computed in float64 (librosa: float32). CI builds `data_tests` but does not run it (no datasets on CI). Open: confirm green CI together with S0.

**S2. DSP core (M)**
Real FFT (radix-2/4 plus Bluestein for other sizes), STFT/iSTFT (centred, reflect padding, Hann), Slaney-style mel filterbank, log-mel, F0 by pYIN (or YIN as the first step), energy, Griffin-Lim, DTW, mel-cepstral distortion.
Accept: FFT vs `numpy.fft` to 1e-12 relative; STFT/iSTFT and mel vs `librosa` (same parameters) to 1e-10; F0 vs `librosa.pyin` (voicing agreement ≥ 98 %, F0 within 1 % on voiced frames) on real speech; Griffin-Lim reaches the same spectral convergence as `librosa.griffinlim` after 32 iterations.
**Done locally** (2026-11-23). `skald/dsp` (pure Odin, float64, frames-major `[time, bin]`): FFT plans (iterative radix-2 for powers of two, Bluestein otherwise; real FFT through a half-length complex FFT), STFT/iSTFT (librosa semantics, reflect or constant padding), Slaney/HTK mel filterbanks and log-mel features (`MEL_24K`: 24 kHz, n_fft 1024, hop 256, 100 Slaney bands, magnitude, ln floored at 1e-5), frame energy, YIN and pYIN (a port of `librosa.pyin` including its HMM), fast Griffin-Lim with momentum, DTW and MCD-DTW. Guide: `docs/dsp_guide.md`.
Validation. CPU suite (`tools/ref/dsp_ref.py`): 27 FFTs within 3e-15 of numpy relative to the largest output; STFT/iSTFT within 6.2e-14 of librosa; filterbanks within 3.1e-14 and log-mel within 1.2e-13; YIN and pYIN equal librosa on every frame of a harmonic glide; Griffin-Lim after 8 and 32 iterations equals librosa's waveform (1.6e-10) and spectral convergence; DTW path and cost equal librosa's. Real speech (`data_tests`, three LibriTTS-R utterances, `tools/ref/dsp_data_ref.py`): pYIN agrees with librosa on 2259 of 2259 voicing decisions with identical F0; log-mel within 9.2e-15; Griffin-Lim spectral convergence within 6.3e-15 of librosa (0.052–0.060 after 32 iterations). Throughput on one laptop core (`-o:speed`): log-mel about 220x real time, pYIN 21x, 32 Griffin-Lim iterations 14x.
Differs from the plan: the FFT is radix-2 (with the half-length real trick) rather than radix-2/4; it is fast enough that radix-4 was not needed. MCD uses the filterbank mel cepstrum (DCT of the log-mel), not an SPTK mel-cepstrum of a WORLD envelope (S13 adds a comparison with a pymcd-style computation); so it is checked against a scipy/numpy computation of the same definition, and its values are not comparable with published MCDs. Two librosa details carried over on purpose: `librosa.filters.mel` defaults to float32 weights, so the references use float64; librosa's STFT defaults to constant padding, skald's to reflect.

**S3. English text front end (M)**
Normaliser (numbers, dates, currency, abbreviations, ordinals), ARPAbet phoneme set with stress and punctuation tokens, CMUdict lookup (BSD-style licence, file shipped with the tool), and a G2P model for out-of-vocabulary words: a small transformer encoder-decoder trained in wotan on CMUdict.
Accept: G2P phoneme error rate on a 5 % held-out CMUdict split is reported and below 10 %, word error rate below 30 % (published small transformers reach roughly 6 % / 25 %); normaliser has a table-driven test suite.
First real wotan training job: shakes out the training loop, checkpointing and logging used later.
**Done locally** (2026-11-24). `skald/text`: the normaliser (numbers, years and decades, ordinals, dates, times, currency, percent, units, abbreviations, initialisms), 77 symbols (padding, word boundary, six punctuation marks, the 69 stressed ARPAbet phonemes), a CMUdict lexicon (cmusphinx/cmudict at 74790861: 126,052 words, 135,166 pronunciations), the G2P model (transformer encoder-decoder from wotan layers: 3+3 post-LN layers, width 256, 4 heads, feed-forward 1024, dropout 0.1, 5.57 M parameters; key padding in self- and cross-attention; greedy decoding), its training loop and model files, and `text_to_symbols` (dictionary first, G2P for the rest). `skald/train`: the CSV run log and atomic file replacement. CLI: `skald phonemize`, `skald g2p-train` (resumes from `checkpoint.bin`), `skald g2p-eval`. Guide: `docs/text_guide.md`.
Validation. The normaliser is checked on a table of 73 cases (`tests/text_test.odin`). G2P against torch 2.1.0 (`tools/ref/g2p_ref.py`, the same model at a tiny size with closed-form weights): CPU loss exact, gradients within 4e-14, the first 60 Adam steps within 4.3e-16, greedy decoding equal; GPU loss within 7e-8, gradients within 7.8e-6, the first 30 losses within 3.4e-6, no CPU fallbacks. A run interrupted at a checkpoint and resumed ends with bit-identical parameters. Training run (30,000 steps of 256 pronunciations, 61 epochs, about 0.14 s per step on the RTX 3060 Laptop GPU): on the 5 % test split (6,351 words, split by word hash) **PER 7.00 %, WER 26.85 %** (without stress 5.45 % / 22.80 %); dev PER fell from 15.5 % at step 2,000 to 7.5 % at 30,000 and levelled off after step 22,000.
Differs from the plan: CMUdict is not shipped with the tool; it is downloaded into the data root like the datasets (README). Checkpoints needed a wotan addition: `nn.save_parameters`/`load_parameters` with the Adam state and metadata, and counter-based dropout masks computed on the GPU (wotan 63f627d), which brought a training step from 0.27 s to 0.15 s, the same as without dropout. WER is scored against the closest of a word's dictionary pronunciations.

**S4. Data pipeline (M)**
Dataset preparers in the library API (`data.prepare_ljspeech`, `prepare_vctk`, `prepare_libritts_r`, `prepare_user_recordings`): read transcripts, resample to 24 kHz, trim, compute and cache log-mel, F0 and energy in a binary feature store; manifests with speaker IDs; length-bucketed batching with padding and masks; deterministic shuffling; train/validation split by utterance and, for speaker work, by speaker. Download is manual and documented (sizes, licences: LJSpeech public domain; VCTK and LibriTTS-R CC BY 4.0).
Accept: feature cache equals S2 features recomputed on the fly; a batch's masks cover exactly the real frames; preparing LJSpeech finishes and is resumable after interruption.

**Done locally** (2026-11-24). `skald/data`: listers for LJSpeech, VCTK 0.92, LibriTTS-R and the user's recordings (`list_*`), and `prepare` with the `prepare_ljspeech`/`prepare_vctk`/`prepare_libritts_r`/`prepare_user_recordings` wrappers. Text goes through the S3 front end, with words outside CMUdict pronounced by the G2P model in advance. Audio is resampled to 24 kHz and trimmed at 40 dB. Log-mel, pYIN F0 and energy are computed on one thread per core and stored as float32 in shard files with a TSV manifest (speaker, trimmed span, per-utterance F0/energy sums). Shards are written atomically, so an interrupted preparation resumes. On top of the store: hash splits by utterance or by speaker, length-bucketed epoch plans with a fixed SplitMix64 shuffle, padded batches with frame and symbol masks, and F0/energy statistics. The text package gained `lexicon_make`/`lexicon_add`, `unknown_words` and an `extra` lexicon in the front end. CLI: `skald prepare`, `skald dataset-info`. Guide: `docs/data_guide.md`.
Validation. Generated recordings (`tests`) and 48 LJSpeech plus 58 LibriTTS-R dev-clean utterances (`data_tests`, 33 speakers): every stored value equals the float32 rounding of `dsp.log_mel_spectrogram`, `frame_energy` and `pyin` on the same signal (66,539 real frames). A preparation stopped after one shard and resumed writes byte-identical files. Every batch's masks are 1 exactly on the real frames and symbols, with zero padding. The speaker split keeps speakers apart. Full LJSpeech preparation (`skald prepare ljspeech`): all 13,100 utterances prepared, none left out, 23.64 h after trimming, 7,990,589 frames (60.9 % voiced, mean F0 211 Hz), 1,242 words from the G2P model, 3.1 GB, 1,010 s (84x real time on the 8-core, 16-thread laptop CPU; one thread manages about 16x). A sample of 14 of its utterances equals the S2 features recomputed.
Differs from the plan: VCTK was downloaded and prepared only in S10. Waveforms are not stored; the manifest keeps each utterance's trimmed span, so the vocoder (S7) can cut segments from the source audio.

**S5. Throughput gate (S, decision point)**
Using W7 results, time real training steps of the planned models at three sizes on the developer's hardware (CPU and GPU, each OS where available). Estimate wall-clock to convergence from published step counts.
Output: a decision record fixing model sizes and dataset subsets (for example LibriTTS-R `train-clean-100`, 54 h, 247 speakers, versus the full 585 h). If even the smallest configuration is out of reach, the fallback is single-speaker plus adaptation only (S6, S7, S10), skipping zero-shot (S8, S9).

**Done** (2026-11-24); decision record `docs/decisions/s5_throughput.md`, confirmed by the project owner.

The program is `throughput/`. It times full training steps of FastSpeech 2, the Vocos GAN step and the LSTM speaker encoder at three sizes, built from wotan layers. FastSpeech 2 runs on real LJSpeech batches from the S4 store.

GPU (RTX 3060 Laptop GPU, 6 GB), at the largest batch that fits:

| Model | small | base | large |
|---|---|---|---|
| FastSpeech 2 | 15.0 M, batch 16, 15,400 frames/s | 34.7 M, batch 8, 8,900 frames/s | 85.3 M, batch 4, 5,200 frames/s |
| Vocos GAN step, 16384-sample segments | batch 8, 1.04 s | published size, batch 8, 1.11 s | batch 8, 1.18 s |
| Speaker encoder | LSTM 256 at 64 × 10, 0.97 s | LSTM 512 at 32 × 10, 2.03 s | LSTM 768 at 16 × 10, 2.34 s |

- None of the models fits its published batch on 6 GB, except the speaker encoder at its small (Real-Time-Voice-Cloning) size.
- The CPU is 9–22 times slower.

Scaled to the published amounts of data:

| Work package | Estimate |
|---|---|
| S6 (FastSpeech 2, 160k × 48 utterances) | 6.1 days at the base size |
| S7 (Vocos) | 3.9 days per 300k steps; the published 1M steps would take 12.9 days at batch 8 |
| S8 (speaker encoder) | 27 hours per 100k steps |
| S9 (AdaSpeech pre-training amount) | 7.6 days at the base size |

Decisions:
- base FastSpeech 2 for S6 and S9, with frame-budget batches;
- Vocos at the published size, batch 8, for 300k–500k steps, with the HiFi-GAN fallback if quality stalls;
- the Real-Time-Voice-Cloning speaker encoder at 64 × 10;
- LibriTTS-R train-clean-100 plus train-clean-360 (245 h, 1,151 speakers) for S8 and S9.

The long runs come to about 20–24 GPU-days (480–580 hours), so zero-shot stays in the plan. They run in sessions: each training command resumes from its checkpoint (as in S3), and a `--hours N` limit makes it stop cleanly. At 8 hours a day that is about 2–2.5 months.

Found along the way: large GPU LSTM steps ran past Windows' 2-second GPU timeout and lost the device (`docs/wotan_tickets/gpu_lstm_device_lost.md`). wotan d676085 fixed it by running recurrent passes in blocks of time steps, and skald now uses that commit. The larger speaker encoders are still limited by the memory the LSTM saves for backward.

**S6. Single-speaker TTS with Griffin-Lim (L) → milestone M1**
Aligner (phoneme/mel attention with diagonal prior, forward-sum loss via W6, MAS hard durations), FastSpeech 2–style acoustic model (phoneme encoder, duration/pitch/energy predictors, length regulator via W5, mel decoder), masked losses, training on LJSpeech, synthesis via Griffin-Lim.
Validation: each module checked against a PyTorch reference implementation of the same layer definitions with weights copied across (forward and gradients); MAS vs a reference implementation on random inputs (exact).
Accept: intelligible speech from arbitrary text (listening check plus held-out mel L1 and MCD-DTW reported); alignments diagonal on validation plots; the training run is restartable from a checkpoint with identical loss curve.

**Done** (2026-11-27); milestone M1. The guide is `docs/acoustic_guide.md`.

`skald/acoustic` is a FastSpeech 2 at the S5 base size (35.1 M parameters) with the RAD-TTS aligner. The commands are `tts-train` (sessions with `--hours`, resumed from checkpoints), `tts-fit-pitch` and `say` (Griffin-Lim).

Validation:
- The whole model at a tiny size matches a hand-written PyTorch copy on the CPU: every loss term within 5e-16, every gradient within 8e-14, 40 Adam steps within 5e-16. On the GPU it matches to float32 precision.
- Monotonic alignment search matches a brute-force search exactly; the alignment prior matches `scipy.stats.betabinom`.
- Restarts: on LJSpeech, 400 GPU steps resumed at step 200 give the same log rows and a byte-identical checkpoint. This needed deterministic embedding gradients on the GPU (wotan 8594967).

LJSpeech run: 54,771 steps (about 32 epochs, four 2-hour sessions). Scores on the first 64 validation utterances:

| Step | mel L1 | postnet L1 | MCD-DTW (4 utterances from text) |
|---|---|---|---|
| 40,000 | 0.568 | 0.572 | 40.9 |
| 50,000 | 0.564 | 0.571 | 40.3 |

- The MCD uses S2's filterbank mel cepstrum and is not comparable with published values.
- The alignment plots are sharp and diagonal.
- Listening (project owner): speech from arbitrary text is clearly intelligible from step 25,000 on, with a few unnatural inflections, and metallic from Griffin-Lim. Further training gains little: mel L1 improved by 0.004 over the last 10,000 steps.
- No ASR word error rate: the wav2vec2 download stalled.

The result model is the step-50,000 model with its pitch predictor refitted by `tts-fit-pitch` (`<data root>/runs/acoustic/pitch_fit/acoustic.bin`). The pitch predictor overfits during training (its validation error was lowest at step 10,000). A new predictor fitted on the frozen model with early stopping lowers the pitch error over the whole validation split from 0.660 to 0.603.

Differences from the plan, and findings:
- The first run (55k steps) gave unintelligible speech from text. wotan's default embedding initialisation is 20 times weaker than the positional encoding, so the encoder ignored the symbols. Symbol embeddings now start as N(0, 1), as in PyTorch, and `acoustic_encoder_symbols_test` guards against the collapse.
- Pitch targets leave out voiced frames more than 4 standard deviations above the mean F0, because pYIN outliers made the pitch predictor collapse to a constant.
- Added for the pitch predictor: `--reset-pitch` and `tts-fit-pitch`.

**S7. Neural vocoder (L) → milestone M2**
Vocos generator (ConvNeXt backbone over mels, magnitude and phase heads, iSTFT via W3), MPD and MRD discriminators (W4), losses (multi-resolution mel L1 via W2-based STFT, feature matching, least-squares GAN). Train on LibriTTS-R (multi-speaker so it generalises to unseen voices), random 1-s segments.
Validation: component-level torch parity as in S6; training stability checks (no discriminator collapse over the first 50k steps).
Accept: on held-out speakers, copy synthesis (real mel → vocoder) beats Griffin-Lim clearly on MCD and on a blind listening check; inference RTF on CPU measured and below 0.5 on a recent laptop core.
Decision point: if quality stalls, switch to HiFi-GAN V2 (needs W3 transposed conv).

**Done** (2026-12-05); milestone M2. The guide is `docs/vocoder_guide.md`.

`skald/vocoder` is the Vocos generator at the published size (13.5 M parameters) on skald's 100-band log-mel, trained against MPD and a multi-band complex MRD (42.5 M) with hinge GAN, feature-matching and mel L1 losses. The commands are `voc-train` (sessions with `--hours`, resumed from checkpoints), `vocode` (copy synthesis) and `say --vocoder`.

Validation:
- The whole training step at a tiny size matches a hand-written PyTorch copy on the CPU: audio within 2e-13, every gradient within 1e-13, 10 GAN steps within 6e-16. On the GPU it matches to float32 precision, and a second run is bitwise identical.
- Restarts: a run resumed from a checkpoint gives identical generator and discriminators.
- Stability: the discriminator loss stayed between 0.78 and 1.23 after the first 1,000 steps (about 1.0 at the end) and never collapsed.

LibriTTS-R train-clean-100 run: 300,000 steps at batch 4 in fifty 2-hour sessions (2026-11-27 to 2026-12-05). Copy synthesis on 32 dev-clean utterances from speakers not seen in training:

| | mel L1 | MCD-DTW (dB) | LSD (dB) |
|---|---|---|---|
| Griffin-Lim | 0.115 | 6.78 | 5.81 |
| Vocoder, 50,000 steps | 0.315 | 12.42 | 7.85 |
| Vocoder, 300,000 steps | 0.228 | 8.75 | 7.38 |

- Blind listening check (project owner, 2 utterances, three versions each in shuffled order): the recording and the vocoder were close and in one case impossible to tell apart; Griffin-Lim sounded metallic and buzzy, and the vocoder was preferred over it in both utterances.
- CPU speed: real-time factor 0.12 on one Ryzen 7 6800H core (0.04 on 16 threads); the GPU reaches 0.004.
- The result model is `<data root>/runs/vocoder/vocoder.bin` (step 300,000). It also has the best LSD; the 290,000-step validation was within 0.0001 dB.

Differences from the plan, and findings:
- Batch 4 instead of S5's batch 8: the faithful MRD needs more memory than the S5 sketch, and batch 8 does not fit in 6 GB.
- Acceptance was moved (agreed with the project owner) from MCD to LSD plus the listening check. Neither score shows the vocoder ahead: Griffin-Lim reconstructs the very magnitudes these distances compare, so it scores well while sounding worse. The listening check decided acceptance, and the scores serve to track training.
- Listing the 33,000 training files took 8 minutes per session start with Odin's `core:os` directory reader on Windows, which opens every entry. `skald/vocoder/dir_windows.odin` lists names only and takes 1 second.

**S8. Speaker encoder (M)**
3-layer LSTM d-vector model on 40-bin log-mel, GE2E loss, trained on LibriTTS-R plus Common Voice English (CC0) for speaker variety.
Validation: GE2E loss vs a reference implementation with copied weights.
Accept: equal error rate on held-out speakers reported and below 5 %; embeddings of the same speaker across sessions are closer than across speakers (t-SNE plot in docs).

**Done** (2026-12-07). The guide is `docs/speaker_guide.md`.

`skald/speaker` is the Real-Time-Voice-Cloning encoder (3 LSTM layers of 256, 1.4 M parameters) on GE2E's 40-band log-mel at 16 kHz, trained with the GE2E softmax loss on 64 speakers × 10 utterances. The commands are `spk-prepare` (feature caches), `spk-train` (sessions with `--hours`, resumed from checkpoints), `spk-eval` and `spk-similarity`. The encoder is `<data root>/runs/speaker/encoder_best.bin` (step 15,000).

Validation:
- The encoder, the GE2E loss and the training step at a tiny size match a PyTorch copy: embeddings within 6e-16, every gradient within 2e-14, 5 Adam steps within 2e-15. On the GPU they match to float32 precision.
- The features match librosa within 1e-10, and the equal error rate matches sklearn's ROC.
- The mel-domain augmentation is compared with the same processing done on audio (table in the guide).
- Restarts: a run resumed from a checkpoint gives identical parameters.

Results on held-out speakers:
- **test-clean:** EER 13.6%, and 15.2% across recording sessions.
- **dev-clean:** EER 12.2%.
- **Against an enrolment of 60 utterances, as the consent check will compare:** EER 6.1% for a 17-s test sample. At 1% false acceptance, 18% of genuine samples are rejected.
- **t-SNE plot:** most speakers form one cluster. Some split into one cluster per session.

Differences from the plan, and findings:
- **The 5% EER target is not met; accepted by the project owner.** Every training run levelled off at about 10% validation EER after 5,000–10,000 steps, so the limit seems to be the 1,068 LibriTTS-R speakers. skald's main path is cloning by adaptation (S10), where fine-tuning on the target speaker does most of the work. The encoder mostly limits zero-shot (S9), which the plan already treats as the lower-quality bonus.
- **Common Voice English was tried and dropped:** 22,587 speakers, 477 h, with `tools/cv_subset.py`. With uniform batches (95% Common Voice speakers), dev-clean EER rose to about 18–20%; with half of each batch from Common Voice it was 13.8% at step 15,000. LibriTTS-R alone gave 9.8%. Each Common Voice speaker is a single recording session, so the encoder learns microphone and room.
- **Augmentation instead:** reverberation, coloured noise and channel EQ on half of the windows, done on the cached log-mels. It ended the overfitting (the training loss stays high) but not the plateau. It was kept because the encoder is better on test-clean (13.6% against 14.8% without it) and has seen varied channels, which suits users' own recordings.
- **test-clean is held out entirely:** dev-clean validates and chooses checkpoints.
- **More speakers recorded across several sessions are the way to improve the encoder later**, for example from Multilingual LibriSpeech English, which shares LibriTTS-R's speaker IDs. Changing the encoder means retraining or fine-tuning the S9 model.

**S9. Multi-speaker acoustic model (L) → milestone M3: zero-shot**
Acoustic model conditioned on the speaker embedding (added to the encoder output and through conditional layer norm in the decoder, AdaSpeech style). Train on the LibriTTS-R subset fixed in S5.
Accept: zero-shot from a 10-s clip of an unseen speaker: speaker cosine similarity (S8 encoder and, at dev time, an independent ECAPA model) reported against the ground-truth similarity ceiling; intelligibility holds (dev-time Whisper WER reported, never a runtime dependency).

**Done** (2026-12-09); milestone M3. The guide is `docs/acoustic_guide.md`.

The S6 FastSpeech 2 at the base size now takes an optional S8 speaker embedding. The embedding is projected and added to the encoder output, and it sets the scale and shift of every decoder layer norm (AdaSpeech's conditional layer norm); this adds 1.6 M parameters. The commands are `spk-embed` (an embedding per utterance), `tts-train` (multi-speaker when the data has embeddings; `--init` starts from the S6 model), `say --voice` (zero-shot synthesis) and `tts-zero-shot` (evaluation). `tools/ref/zero_shot_check.py` adds the dev-time ECAPA and Whisper scores. The model is `<data root>/runs/acoustic_multi/acoustic.bin` (step 30,000).

Validation:
- The multi-speaker model at a tiny size matches a PyTorch copy on the CPU: every loss term within 5e-16, every gradient within 4e-14, 40 Adam steps within 7e-15. On the GPU it matches to float32 precision.
- Warm start: a model initialised from the S6 model computes exactly what the S6 model computes, for any speaker embedding.
- Restarts: a resumed multi-speaker run is bitwise identical to the uninterrupted one.

Training: LibriTTS-R train-clean-100 + train-clean-360, from the S6 pitch-fitted model, 30,331 steps (1.6 epochs, three 2-hour sessions). Validation mel L1 went 0.746, 0.721, 0.703, 0.688, 0.678, 0.683 at steps 5,000 to 30,000.

Zero-shot on test-clean (36 unseen speakers, 10-s reference clips, 5 synthesised sentences each, vocoded with the S7 vocoder):

| | Synthesised | Recordings (the ceiling) |
|---|---|---|
| S8 encoder, cosine to the same speaker / other speakers | 0.671 / 0.129 | 0.729 / 0.140 |
| S8 encoder, EER | 8.1% | 6.7% |
| ECAPA (SpeechBrain, VoxCeleb), cosine to the reference clip, same / other speakers | 0.450 / 0.187 | 0.698 / 0.191 |
| ECAPA, EER | 15.6% | 6.1% |
| Whisper small, word error rate | 3.1% | 3.8% |

- **Intelligibility holds:** Whisper recognises the synthesised sentences as well as the recordings.
- **Similarity is partial, and the S8 encoder overstates it.** The model is conditioned on the S8 embedding, so the S8 encoder scores the synthesis close to the ceiling (and its cosine to the reference clip, 0.816, above it). On ECAPA, the synthesis is about two-thirds of the way from another speaker to the ceiling. It varies by speaker: some reach 0.55–0.66, others stay at 0.15–0.35.
- MCD-DTW against the recordings: 38.2 (S2's filterbank cepstrum, not comparable with published values).

Differences from the plan, and findings:
- **Training stopped at 30,000 steps, not the S5 estimate of 7.6 days; accepted by the project owner.** Validation mel L1 levelled off after 25,000 steps, and S8-encoder similarity barely changed from step 10,000 on (same-speaker cosine 0.649, 0.639, 0.671 at 10k, 20k, 30k). The limit seems to be the speaker encoder (S8, 10% EER), not training time. Cloning by adaptation (S10) is the main path, and these numbers are its baseline.
- **The independent encoder matters:** the S8 numbers alone would have suggested near-ceiling similarity.
- **ECAPA is loaded from local files:** huggingface_hub 0.10.1 hangs on the Hub's weak ETags, so the five model files are downloaded directly (see the guide).

**S10. Cloning by adaptation and recording mode (M) → milestone M4: voice cloning**
- Recording mode (`skald record`): presents phonetically balanced prompts, records via `audio_device`, checks level and clipping, stores audio with its transcript. Imported recordings with transcripts are also accepted.
- Adaptation: fine-tune the S9 model on the target data. Options in order of cost: speaker embedding only; conditional-layer-norm parameters only (AdaSpeech); full decoder; optional vocoder fine-tune.
Accept: with 10 minutes of target audio, similarity and MCD clearly better than S9 zero-shot for the same speaker on held-out sentences; adaptation time on CPU and GPU reported; held-out sentences from VCTK speakers form the standard benchmark.

**Done** (2026-12-09); milestone M4. The guides are `docs/acoustic_guide.md` (adaptation) and `docs/audio_guide.md` (recording).

- Recording mode: `skald record DIR` reads the CMU ARCTIC prompts (or any list given with `--prompts`) and records each take through miniaudio. It checks every take for clipping, level, noise and speech cut off at either end; the user can redo, keep or play it. Each take is saved as `<id>.wav` with `<id>.txt`, and prompts already recorded are skipped. `--check` runs the same checks over a folder, including imported WAV, FLAC or MP3 files. `skald prepare user DIR SPEAKER` turns the folder into training data.
- Adaptation: `tts-adapt` fine-tunes the S9 model on one speaker's 10 minutes. An adapted model holds its own trainable voice embedding (file format version 3), so `say` speaks in it without `--voice`. Three modes: `embedding` (the voice only), `cln` (the voice, speaker projection and conditional layer norms) and `decoder` (those plus decoder, mel layer and postnet). The model with the best dev mel L1 is kept. `tts-adapt-eval` compares the modes with zero-shot on held-out sentences; `tools/ref/adapt_check.py` adds ECAPA and Whisper.
- Data: VCTK 0.92 is prepared (mic1, 109 speakers, 41.3 h), with S8 embeddings.

Validation:
- Adaptation in all three modes matches a PyTorch copy on the CPU: gradients within 1e-15, 40 Adam steps within 4e-16, frozen parameters unchanged. On the GPU it matches to float32 precision.
- An adapted model's file restores the voice exactly; the take checks match numpy/librosa within 6e-13.

Benchmark: VCTK, 8 speakers (4 female, 4 male) not used for tuning, 10 minutes of training audio each, 20 held-out sentences each:

| | Zero-shot (10-s clip) | `embedding` | `cln` | `decoder` | Recordings (the ceiling) |
|---|---|---|---|---|---|
| ECAPA cosine, same / other speakers | 0.133 / 0.061 | 0.192 / 0.069 | 0.342 / 0.065 | 0.530 / 0.062 | 0.762 / 0.074 |
| ECAPA EER | 36.3% | 20.6% | 5.0% | 1.3% | 0.6% |
| S8 encoder cosine, same speaker | 0.690 | 0.631 | 0.700 | 0.698 | 0.781 |
| MCD-DTW | 39.7 | 35.8 | 33.3 | 33.2 | |
| Whisper small, word error rate | 2.8% | 3.8% | 4.4% | 3.3% | 3.3% |

- **Similarity:** the `decoder` mode is clearly better than zero-shot for every speaker on ECAPA (0.46–0.64 against 0.05–0.25), closing about 63% of the gap to the recordings.
- **MCD:** 6.5 lower than zero-shot with `cln` or `decoder`, lower for every speaker.
- **Intelligibility holds.**
- **Time per speaker, default steps:** on the GPU (RTX 3060 Laptop) 6.5 minutes (`embedding`), 9.5 (`cln`) and 9 (`decoder`). On the CPU (Ryzen 7 6800H, 20 steps measured, extrapolated) about 65, 95 and 95 minutes.

Differences from the plan, and findings:
- **The S8 encoder cannot judge adaptation.** It scores zero-shot near the ceiling, because the model is conditioned on S8 embeddings, so it barely separates the systems (0.690 against 0.700). ECAPA is the independent judge, as in S9.
- **The vocoder fine-tune was not done.** It is optional in the plan, and the acceptance is met without it; the S7 vocoder is used unchanged.
- The mode defaults were tuned on one VCTK speaker (p227) outside the benchmark. The `decoder` mode overfits quickly, often peaking at step 250–500, so keeping the best dev point matters.
- Listing VCTK with `core:os` took over 25 minutes; `list_vctk` now uses the fast lister.

**S11. Consent and provenance (M), optional, deferred**
Not required for the first release (decision 5). It can be done at any time after S8; until then, skald does not check consent and does not watermark its output.
- Consent: cloning a voice requires a consent recording in which the speaker reads a generated statement with a random phrase; skald checks the phrase was recorded in the same session and that the consent clip's speaker embedding matches the training data. The consent clip is stored inside the voice bundle.
- Watermark: an inaudible spread-spectrum watermark in every synthesised waveform, keyed per installation, plus a `skald detect` command. Robustness tested against resampling, MP3 round trip, gain changes and added noise.
- Metadata: synthesised WAVs carry an `INFO` tag marking them as synthetic.
Accept: watermark detection ≥ 99 % true positive and ≤ 0.1 % false positive on the robustness set; listening check shows no audible artefact; bundles without a valid consent record cannot be used for synthesis.

**S12. Inference, bundles and CLI (M)**
Voice bundle format (versioned: acoustic and vocoder weights, speaker data, config, checksum, and an optional consent record that S11 fills in). CLI: `skald prepare`, `skald train`, `skald record`, `skald clone`, `skald say "text" --voice v.skald -o out.wav`, `skald eval`; `skald detect` comes with S11. CPU by default, `--gpu` when an adapter exists. Sentence-level batching for long texts.
Accept: the CLI flows work end to end on all three CI platforms with a tiny test bundle; bundle round trip is bit-exact; synthesis RTF reported.
**Done locally** (2026-12-11), CI not yet run:
- **Bundle** (`skald/infer`, [docs/voice_guide.md](docs/voice_guide.md)): one `.skald` file with the acoustic model, vocoder, G2P model, CMUdict text, the speaker embedding, an `info` description (name, voice kind, date, version, precision, licence lines) and a SHA-256 over the whole file. Weights are stored as f32 (default, 227 MB for the stock models) or f64 (450 MB). Unknown sections are kept, which leaves room for S11's consent record.
- **CLI:** `clone DIR` (prepare, speaker embeddings, `decoder` adaptation on all recordings but 10 dev ones, bundle), `bundle` (adapted, zero-shot from `--voice` recordings, or single-speaker), `bundle-info`, `say --voice v.skald` (CPU, `--gpu`, `--text FILE`, prints the RTF), `train acoustic|vocoder|speaker|g2p`. The earlier commands stay as advanced commands; the old `say` is now `tts-say`.
- **Long texts** are split into sentences on the symbols and synthesised one sentence at a time, joined with pauses.
- **Round trip:** saving a loaded bundle gives identical bytes (f32 and f64). `tools/ref/bundle_ref.py`, a Python reader written from the format, confirms the checksum with hashlib and finds all 55.8M weights of the real bundles equal to the model files (f64) or to numpy's f32 rounding (f32).
- **Synthesis:** `say` from an f64 bundle gives the same 16-bit WAV as `tts-say` with the model files, and so does the zero-shot bundle with `tts-say --voice`. RTF on a 28.6-s text: 0.102 on the CPU, 0.010 on the GPU; the GPU agrees with the CPU to 1.5e-4.
- **Tests:** CPU tests (bundle round trip, damaged and inconsistent bundles, sentence split, `speak` against the steps by hand), a GPU test (`speak` on the GPU), and `cli_tests`. That program runs the built binary through `record --check`, `prepare`, `train`, `clone`, `bundle-info`, `say` and a zero-shot `bundle` on tiny models and generated recordings; it takes 9 s on Windows and is a new CI step.
- **Real clone:** 200 VCTK p227 recordings took 9 min 14 s on the GPU. ECAPA similarity of unseen sentences was 0.465 (zero-shot 0.039, recordings 0.801).

Differences from the plan:
- `skald eval` comes with S13, which defines its metrics.
- "Sentence-level batching" is sentence-by-sentence synthesis, not padded batches: memory stays bounded and the CPU already runs at 0.1 RTF.
- The bundle also holds the G2P model and the dictionary, so a voice works without a data root.

CI is green on all three platforms (2026-12-11).

**S13. Evaluation harness (S)**
`skald eval`: MCD-DTW, F0 RMSE and voicing error, speaker cosine similarity, EER, RTF. Dev-only scripts in `tools/ref/` for Whisper WER and ECAPA similarity. A fixed benchmark list (LJSpeech and VCTK held-out sentences) so results are comparable across WPs.
Accept: each metric matches a reference implementation (MCD vs pymcd-style computation, EER vs sklearn ROC) on fixed inputs.
**Done locally** (2026-12-11):
- **Package `skald/eval`:**
  - `score_audio` scores synthesis against its recording. It computes MCD-DTW on the log-mel cepstra, and along the same DTW path the F0 RMSE in Hz and cents (pYIN, frames voiced in both) and the voicing decision error.
  - It also handles speaker enrolments and verification trials for similarity and EER (`speaker.eer`), and benchmark lists.
- **`skald eval LIST`:**
  - It synthesises each test sentence with `--voice [SPEAKER=]FILE.skald`, or reads `--wavs DIR`.
  - It reports per speaker and overall: MCD, F0 RMSE, VDE, S8 cosine to the speaker's enrolment, and the same for the recordings as the ceiling. With two or more enrolled speakers it adds the EER; for synthesis it adds the RTF.
  - It writes the WAVs, `sentences.tsv` and `summary.txt`.
  - Guide: [docs/evaluation_guide.md](docs/evaluation_guide.md).
- **Benchmark lists** (`benchmarks/`, made by `tools/make_benchmarks` from the prepared datasets):
  - `ljspeech.tsv`: 100 sentences of the acoustic model's validation split.
  - `vctk.tsv`: the 20 held-out sentences of each of the 8 S10 benchmark speakers.
  - Each speaker has about 60 s of enrolment recordings that are never test sentences.
- **Dev-only check:** `tools/ref/eval_check.py` scores an output folder with ECAPA (similarity, EER) and Whisper (WER).
- **Validation:**
  - On two harmonic glides, MCD and F0 RMSE equal a librosa/numpy computation within 1e-9 (`tools/ref/eval_ref.py`). That computation uses `melspectrogram`, `scipy.fft.dct`, `sequence.dtw`, `pyin`, and the pymcd/Kubichek frame formula. Path length, voiced pairs and VDE are exactly equal.
  - On LibriTTS-R speech (`data_tests`), MCD and the path are exact. F0 RMSE agrees within 1 % and VDE within 0.01, the limit of pYIN's voicing agreement on real speech.
  - The EER is `speaker.eer`, checked against sklearn's ROC since S8.
  - `cli_tests` runs `eval` on a tiny voice, and on the recordings against themselves, where all scores are 0.
  - On the GPU the scores equal the CPU's to the printed digits.
- **Baseline** (CPU; each run 2–3 min):

| | LJSpeech | VCTK zero-shot | VCTK adapted (`decoder`) | VCTK recordings |
|---|---|---|---|---|
| MCD-DTW (dB) | 39.90 | 41.54 | 36.24 | |
| F0 RMSE (Hz / cents) | 48.4 / 383 | 24.4 / 316 | 20.8 / 286 | |
| VDE | 0.146 | 0.181 | 0.174 | |
| S8 cosine same / other, EER | 0.628 / – | 0.742 / 0.098, 0.62% | 0.669 / 0.106, 1.52% | 0.768 / 0.118, 1.88% |
| RTF (CPU) | 0.105 | 0.132 | 0.135 | |
| ECAPA cosine, same / other speakers (`eval_check.py`) | 0.692 / – | 0.137 / 0.057 | 0.530 / 0.062 | 0.763 / 0.073 (LJSpeech 0.791) |
| ECAPA EER | – | 32.1% | 1.25% | 0.62% |
| Whisper small WER | 2.42% (recordings 1.86%) | 2.62% | 3.61% | 3.07% |

Differences from the plan, and findings:
- **"pymcd-style" covers the frame formula, not pymcd's features.** pymcd computes WORLD/SPTK mel-cepstra (pyworld, pysptk); skald keeps the filterbank cepstrum decided in S2. Its values are comparable only with each other, and they are higher than S10's, which compared the acoustic model's mel with the prepared features rather than vocoded audio with the recording.
- **The S8 encoder ranks zero-shot above adaptation**, the conditioning effect found in S9 and S10. ECAPA (`eval_check.py`) ranks them the other way, as in S10, and remains the judge of similarity: adapted 0.530 against zero-shot 0.137 and recordings 0.763, which reproduces S10's 0.530 / 0.133 / 0.762 through the new path. Intelligibility holds (Whisper WER 2.6–3.6% against 3.1% for the recordings).
- The zero-shot VCTK bundles use each speaker's 60-s enrolment embedding, not the 10-s clip of S10.
- F0 RMSE is about 3 semitones (librosa gives the same on the WAVs). It is mostly intonation that differs from the reader's.
- A seeding fix in `cli_tests`: unseeded tiny models sometimes gave a short zero-shot sentence a single frame, so no audio. That was an intermittent failure since S12.

**S14. Documentation and an end-to-end example (S)**
Guides: getting started (install on each OS), data preparation, training each model, cloning a voice, evaluation, safety design. One end-to-end example: prepare VCTK, adapt to one speaker, synthesise, evaluate, with honest results.
**Done locally** (2026-12-11):
- **New guides:**
  - [docs/getting_started.md](docs/getting_started.md): install and build on Windows, macOS and Linux (wgpu-native, miniaudio), tests, the data root, the ways to a first voice.
  - [docs/training_guide.md](docs/training_guide.md): how the five models depend on each other; downloads with commands for PowerShell and sh; the data root's layout and sizes; each training step with its command, settings and measured time; running long jobs in sessions.
  - [docs/example_vctk.md](docs/example_vctk.md): the end-to-end example.
  - [docs/safety_guide.md](docs/safety_guide.md): what skald does not do yet (S11), what it records, the user's responsibilities, the S11 plan.
- **Already covered:** cloning ([docs/voice_guide.md](docs/voice_guide.md)) and evaluation ([docs/evaluation_guide.md](docs/evaluation_guide.md)). Data preparation is covered by the training guide's steps and [docs/data_guide.md](docs/data_guide.md).
- **The README** now points to the new guides. Its requirements are corrected: skald itself links wgpu-native, and miniaudio is built on Linux only.
- **End-to-end example**, run with the documented commands: prepare VCTK, add speaker embeddings, adapt to p226 (`decoder`, 10.1 min of audio, 12 min on the GPU), bundle, `say`, `eval` on p226's 20 held-out sentences.
  - The adapted model is byte-identical to S10's p226 model.
  - ECAPA cosine 0.517 (zero-shot 0.137, recordings 0.726); ECAPA EER 0 % against the other 7 speakers.
  - MCD 36.45 (zero-shot 41.43). F0 RMSE and voicing error are not better than zero-shot (13.7 against 11.9 Hz).
  - Whisper WER 4.2 % (recordings 0.7 %); CPU RTF 0.15.

Differences from the plan:
- **No separate data-preparation guide:** the training guide carries the commands and the data guide the details.
- **The example starts from trained models.** It does not train the stock models again; their training times come from the earlier work packages.

### Later extensions (not scheduled)

- Streaming synthesis (chunked decoder and vocoder).
- Speech-to-speech voice conversion reusing the speaker encoder and vocoder.
- Further languages (phoneme set plus normaliser plus G2P data per language).
- Prosody and style control.

## 6. Order and milestones

Dependencies:

- S1 ← S0; S2 ← S1; S3 ← S0; S4 ← S2, S3
- W7 ← W1–W6 (it times both model families); S5 ← W7, S4
- W1–W7 are done, so S0 can start and S6/S7 have every wotan op they need
- S6 ← S5, W1, W5, W6
- S7 ← S6, W2, W3, W4
- S8 ← S4; S9 ← S7, S8
- S10 ← S9; S11 ← S8 (consent check uses speaker embeddings); S12 ← S10; S14 ← S12
- S13 runs alongside from S6
- S11 is optional and has no dependants

| Milestone | Delivers | Needs |
|---|---|---|
| M0 | builds and tests on three OSes; audio and DSP verified against librosa/SciPy | S0–S2 |
| M1 | text → intelligible single-speaker speech (Griffin-Lim) | W1–W7, S3–S6 |
| M2 | neural vocoder quality | S7 |
| M3 | zero-shot multi-speaker | S8, S9 |
| M4 | voice cloning from 10 minutes of audio | S10 |
| Release | CLI, evaluation, docs | S12–S14 |

The W packages and S0–S4 cost little or no training time (S3's G2P model is small), and the W and S tracks can run in parallel. The expensive part starts at S6; S5 gates it.

## 7. Risks

| Risk | Effect | Mitigation |
|---|---|---|
| Training compute: wotan trains in f64 on CPU, in f32 on WebGPU with per-launch overhead and no mixed precision or multi-GPU | weeks of wall clock for the vocoder and multi-speaker model | S5 gate fixes sizes early; Vocos over HiFi-GAN; adaptation path works without zero-shot |
| GPU memory for long sequences (rank-4 limit, full graphs kept for backward) | out-of-memory or forced small batches | W7 measured it: on a 6 GB GPU, batch 8 of 10-s clips fits FastSpeech 2 and Vocos, and batch 8 of 1-s segments fits the GAN step; batch 16 fits none. Plan for batch 8 or shorter clips (random segments, length bucketing), or a GPU with more memory; S5 decides |
| GAN instability | vocoder does not converge | published Vocos hyperparameters; parity tests make sure the losses are the published ones; HiFi-GAN fallback |
| WebGPU availability and driver differences across OSes | GPU tests differ or skip | CPU path is the reference; GPU tests check agreement to f32 tolerance; CI runs CPU everywhere |
| miniaudio build on macOS/Linux | install friction | WAV-only path works without it; CI builds it; documented |
| Misuse of cloned voices | harm to people | S11 (consent, watermark, metadata) is optional and deferred, so the first release has no technical safeguard; the docs state that cloning needs the speaker's consent |
| Dataset licences | redistribution limits | only CC0 / CC BY / public domain data; licences recorded in each bundle's metadata |

## 8. Decisions (confirmed 2026-11-22)

1. TTS-based cloning first; voice conversion later.
2. English only for the first release.
3. Vocos is the primary vocoder; HiFi-GAN is the fallback.
4. wotan is a pinned git submodule.
5. S11 (consent and watermark) is optional and deferred; it is not required for the first release (changed 2026-12-11).
6. The W packages are done one at a time, in order, before S0 starts (done 2026-11-23).

# Vocoder guide

`skald/vocoder` turns log-mel frames (the acoustic model's output, or the features of a recording) into 24 kHz audio. It replaces Griffin-Lim:

```
log-mel ─► conv1d ─► LayerNorm ─► 8 ConvNeXt blocks ─► LayerNorm ─► linear ─► log magnitude, phase ─► inverse STFT ─► audio
```

```odin
import vocoder "../skald/vocoder"
```

## The model

Vocos (Siuzdak 2023) at the size of the published 24 kHz model (`charactr/vocos-mel-24khz`). `VOCODER_BASE` has 13.5 million parameters. It works on skald's features: 100 Slaney mel bands, n_fft 1024, hop 256, natural log floored at 1e-5 (`dsp.MEL_24K`). The published model uses torchaudio's HTK bands instead, so its weights would not fit.

- **Input:** a convolution of kernel 7 from the 100 mel bands to width 512, then LayerNorm.
- **ConvNeXt blocks**, 8 of them, each:
  1. a depthwise convolution of kernel 7, then LayerNorm;
  2. a linear layer to width 1536, GELU, and a linear layer back to 512;
  3. multiplication by a learnt per-channel scale (starting at 1/8);
  4. addition of the block's input.
- **Output:** LayerNorm, then a linear layer to 1026 values per frame: the log magnitudes and the phases of 513 frequency bins.
- **Inverse STFT:**
  - the magnitude is exp(log magnitude), capped at 100;
  - the complex spectrum is magnitude × (cos phase + i sin phase);
  - each frame's inverse real DFT is a matmul with a fixed basis;
  - frames are overlap-added with a Hann window (`tensor_overlap_add`, as `torch.istft(center = True)`).
  - *T* mel frames give (*T* − 1) × 256 samples, the length the frames were computed from.
- **Initialisation** as Vocos: the backbone's convolutions and linear layers N(0, 0.02) with zero biases, the output layer as `torch.nn.Linear`.

`generator_parameters` lists the generator's tensors in a fixed order: for the optimizer, the device, model files and the PyTorch reference.

## Training

The generator trains as a GAN against two sets of discriminators (`DISC_BASE`, 42.5 million parameters). Only the generator is needed after training.

- **Multi-period discriminator** (HiFi-GAN), periods 2, 3, 5, 7 and 11:
  - each folds the audio into rows of its period;
  - 5 convolutions of kernel (5, 1): 32, 128, 512, 1024 and 1024 channels, stride 3 except the last;
  - leaky ReLU 0.1 after each, then a scoring convolution of kernel (3, 1).
- **Multi-resolution discriminator**, STFT sizes 2048, 1024 and 512 (hop a quarter):
  - the audio loses its mean and is scaled to a peak of 0.8;
  - its complex spectrogram (real and imaginary parts as two channels) is split into 5 frequency bands (0–10, 10–25, 25–50, 50–75 and 75–100 % of the bins);
  - each band has its own 5 convolutions (32 channels; kernels (3, 9) and (3, 3); strides 1 or 2 along frequency);
  - the bands' outputs are joined along frequency into a scoring convolution.
- Every discriminator convolution is weight-normalised: weight = g · v / ‖v‖ per output channel, with g and v trained.

Each step:
1. **Discriminator update:** hinge losses on real and generated audio, mean(max(0, 1 − real score)) + mean(max(0, 1 + generated score)). The total is the mean over the period discriminators plus 0.1 × the mean over the resolution discriminators.
2. **Generator update:**
   - hinge loss mean(max(0, 1 − score)) on the generated audio;
   - feature matching: the sum over layers of the mean |real − generated| feature difference;
   - 45 × the mean L1 distance between the log-mels of the generated and the real audio.
   - The terms are weighted as in step 1, with the resolution discriminators' at 0.1.

```
skald voc-train                 # LibriTTS-R train-clean-100, validated on dev-clean, into <data root>/runs/vocoder
skald voc-train --hours 2       # one session: stops after 2 hours with a checkpoint
```

Running the same command again continues from the checkpoint; `--fresh` starts over.

**Data**
- Every `.wav`, `.flac` or `.mp3` file under `--data` (any depth) is a training clip, read as mono at 24 kHz (`data.audio_files`, `data.load_mono`).
- Each epoch visits the clips in a shuffled order, `batch` per step.
- Each clip is scaled to a random peak level between −6 and −1 dB. A random window of 16,384 samples (0.68 s, 65 frames) is cut from it; shorter clips are repeated to that length.
- The window's log-mel is the generator's input and the mel loss's target.
- On a Ryzen 7 6800H, loading a batch of 4 takes about 18 ms.

**Optimizer**
- AdamW for each network: β 0.8 / 0.9, ε 1e-8, weight decay 0.01.
- The learning rate falls from 5e-4 to 0 on a cosine over `--steps` (default 300,000).
- No gradient clipping. The log reports each network's gradient norm.

**Batch and speed**
- Vocos trains with batch 16 for 1 million steps. On the 6 GB RTX 3060 Laptop GPU, batch 8 does not fit, so the default is batch 4: 0.94 s per step and 3.7 GB.
- Batch 6 fits (1.37 s, 4.7 GB) and leaves little room.
- A step costs about 0.24 s per segment whatever the batch, and the discriminators dominate.

**Memory**, because the discriminators' 41 million period-discriminator weights are large:
- `vocoder_step` computes each weight g · v / ‖v‖ once per graph (`bind_disc_weights`): in the discriminator update one weight serves the real and the generated pass.
- In the generator update the discriminators' weights are computed without a graph. Their gradients from that update are not used, so the generated pass back-propagates to its input only.
- The generated audio for the discriminator update and the real audio's feature maps for feature matching are computed in an outer no-grad scope.
- None of this changes the numbers; it keeps batch 4 at 3.7 GB instead of not fitting.

**Resuming**
- `checkpoint_gen.bin` (generator and its AdamW state) and `checkpoint_disc.bin` (discriminators and theirs) are written every 1,000 steps, at a session's end and at the end. Each goes through a temporary file and a rename.
- Both files must hold the same step.
- A resumed run repeats the uninterrupted one: the clip order comes from the seed and the epoch, the levels and windows from the seed and the step.

**Validation**, every 5,000 steps, on 32 held-out utterances spread over dev-clean (speakers not in train-clean-100), each scaled to a −3 dB peak and cut to 10 s:
- **Copy synthesis:** the recording's log-mel through the vocoder, scored against the recording:
  - `val_mel`, the mean log-mel L1;
  - `val_mcd`, MCD-DTW in dB (25 coefficients of S2's filterbank mel cepstrum, as S6);
  - `val_lsd`, the log-spectral distance in dB: per frame, the RMS over the 513 bins of the difference of 10 log₁₀ |STFT|², averaged over frames.
- **Griffin-Lim baseline:** the first validation in a run folder also runs Griffin-Lim (S6's synthesis) on the same mels. It writes `baseline.txt` and, for the first 2 utterances, `reference_<i>.wav` and `griffinlim_<i>.wav`. Each validation writes `sample_<step>_<i>.wav` and `vocoder.bin`.
- On these utterances Griffin-Lim scores `val_mel` 0.115, MCD 6.78 dB and LSD 5.81 dB. Its mel scores are good by construction: it reconstructs exactly the mel magnitudes they compare, and what it gets wrong (the phase, the metallic sound) changes them little. LSD compares the full-resolution spectrum instead, but Griffin-Lim's iterations also fit that spectrum closely.
- The trained vocoder (300,000 steps at batch 4) scores `val_mel` 0.228, MCD 8.75 dB and LSD 7.38 dB, worse than Griffin-Lim on all three, yet it sounds clearly better: in a blind listening check it was hard to tell from the recording, while Griffin-Lim sounded metallic and buzzy. These scores track the vocoder's progress during training but do not rank it against Griffin-Lim; listening does.

`vocoder_train` is the library form of the command; `vocoder_step` is one step.

## Synthesis

```
skald vocode recording.wav -o copy.wav                                   # copy synthesis
skald tts-say "Some text." --vocoder <data root>/runs/vocoder/vocoder.bin -o out.wav
```

`vocode(&g, mel)` turns a log-mel into audio on the CPU or the GPU, wherever the parameters are. `vocode --threads N` limits the CPU threads.

**Speed** (`skald vocode` on a 9.65 s LJSpeech clip):

| Device | Time | Real-time factor |
|---|---|---|
| Ryzen 7 6800H, 1 thread (float64) | 1.17 s | 0.12 |
| Ryzen 7 6800H, 16 threads | 0.39 s | 0.04 |
| RTX 3060 Laptop GPU | 0.036 s | 0.004 |

## Files

`generator_save(&g, path, opt, step)` writes a wotan parameter file whose metadata line holds the configuration and the step (`skald-vocoder 1 sample_rate=24000 n_mels=100 ...`). `generator_load(path, opt)` rebuilds the generator from it. The discriminator file (`skald-vocoder-disc 1 layout=... step=...`) records the discriminators' layout; loading it into another layout is refused.

## Validation against references

| Checked | Against | Result |
|---|---|---|
| The whole training step at a tiny size (generator, both discriminators, all losses, both AdamW updates), closed-form weights, on the CPU (`tools/ref/vocoder_ref.py`) | a hand-written PyTorch copy that uses `torch.istft`, `torch.stft`, `librosa.filters.mel` and torch's `max()` for the peak | generated audio within 2e-13, every loss term within 3e-15, every gradient within 1e-13, 10 GAN steps within 6e-16 (relative) |
| The same on the GPU | the same | float32 precision, no CPU fallback; a second run bitwise identical |
| Resuming | 6 steps against 3, a checkpoint and 3 more, on generated recordings of several sample rates | identical generator and discriminators |

The resolution discriminator's peak is |x| at the sample the host finds largest (a sign one-hot multiplied in), so its gradient is that of `torch.max`. The weight-normalised weights get their conv shape without a copy (`wn_weight`), because a reshape copies on the GPU.

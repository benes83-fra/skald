# Acoustic model guide

`skald/acoustic` turns phoneme symbols (from the text front end) into log-mel frames, and those into audio through Griffin-Lim:

```
symbols ─► embedding ─► encoder ─► duration, pitch, energy ─► length regulator ─► decoder ─► mel ─► postnet ─► Griffin-Lim ─► 24 kHz audio
               └─► aligner (with the recorded mel, training only) ─► durations
```

```odin
import acoustic "../skald/acoustic"
```

## The model

A FastSpeech 2 (Ren et al. 2021) with the alignment learning of Badlani et al. 2022, as in FastPitch and RAD-TTS. `ACOUSTIC_BASE` is the size fixed in S5 ([decision record](decisions/s5_throughput.md)): 35.1 million parameters.

- **Encoder and decoder:** 4 and 6 feed-forward transformer blocks of width 256.
  - Each block is post-LayerNorm: self-attention with 2 heads and a key-padding mask, then a convolution of kernel 9 to width 1024, ReLU, and a convolution of kernel 1 back to 256.
  - Dropout is 0.2.
  - Sinusoidal positions are added to the symbol embeddings and to the decoder input.
  - The symbol embeddings start as N(0, 1), as `torch.nn.Embedding` in FastSpeech 2. wotan's default, Uniform(±1/√256), is 20 times weaker than the positional encoding (rms 0.71): the encoder then learns from the positions alone, its output becomes the same for every symbol, every predictor gives one value for all symbols, and speech synthesised from text is unintelligible.
- **Variance predictors** for duration, pitch and energy:
  - each has two convolutions of kernel 3 (256 channels), each followed by ReLU, LayerNorm and dropout 0.5, then a linear layer to one value per symbol;
  - duration is predicted as log(1 + frames);
  - pitch and energy are per-symbol means, normalised with the training set's mean and standard deviation;
  - the pitch mean leaves out voiced frames more than 4 standard deviations above the mean F0 (`PITCH_OUTLIER_STD`; about 425 Hz on LJSpeech). pYIN occasionally marks a few frames of a consonant as voiced at 600–800 Hz, and targets of up to 10 standard deviations from such frames can make the pitch predictor collapse to a constant.
- **Pitch and energy embeddings:** a convolution of kernel 3 maps each symbol's pitch or energy to the model width, and the result is added to the encoder output (FastPitch).
- **Training targets:** the training uses the targets computed from the aligner's durations (teacher forcing), and inference uses the predictions.
- **Length regulator:** repeats each symbol's vector for its frames (`tensor_length_regulate`).
- **Output:**
  - a linear layer to the 100 mel bands;
  - a postnet of 5 convolutions (kernel 5, 512 channels, tanh and dropout 0.5 between them, no batch norm) whose output is added to the mel.
- **Aligner:**
  - **Keys:** two convolutions of the symbol embeddings, 256 → 512 → 80.
  - **Queries:** three convolutions of the recorded log-mel, 100 → 200 → 100 → 80.
  - **Attention logits:** −0.0005 × squared distance, log-softmax over the symbols, plus a beta-binomial prior that favours the diagonal (`alignment_log_prior`).
  - **Losses:** the forward-sum loss (a CTC loss over the attention, with a blank of log-probability −1) teaches the alignment. The binarisation loss pulls the soft attention towards the hard path.
  - **Durations:** monotonic alignment search (`monotonic_alignment`) turns the soft attention into whole frames per symbol, which sum to the utterance's frames.

`acoustic_parameters` lists every parameter tensor in a fixed order: for the optimizer, the device, model files and the PyTorch reference.

**Multi-speaker models** (`speaker_dim` > 0, 256 for the S8 encoder) take a speaker embedding per utterance and add 1.6 million parameters:
- A linear layer projects the embedding to the model width, and the result is added to the encoder output at every symbol, so the duration, pitch and energy predictors see the speaker.
- Every layer norm of the decoder is followed by a scale and a shift, each a linear layer of the embedding: AdaSpeech's conditional layer norm (Chen et al. 2021). Adapting to a new voice (S10) can train just these.
- The projection and shift layers start at 0, and the scale layers at weights 0 and bias 1. A new multi-speaker model therefore computes exactly what the same model without speakers computes. They still learn, because their weight gradients are the embedding times the gradient of their output.
- The speaker layers come last in `acoustic_parameters`, so the first parameters are those of the single-speaker model.

## Training

```
skald tts-train                 # LJSpeech from <data root>/prepared/ljspeech into <data root>/runs/acoustic
skald tts-train --hours 8       # one session: stops after 8 hours with a checkpoint
skald tts-train --reset-pitch   # resume with a new, untrained pitch predictor
```

Running the same command again continues from the checkpoint in the run folder; `--fresh` starts over.

`--reset-pitch` (`acoustic_reset_pitch_predictor`) gives the pitch predictor new random weights and clears its Adam state; everything else resumes as it was. The rest of the model never sees the predicted pitch during training (the pitch embedding gets the target), so only the predictor starts over. It is meant for one session, to recover a pitch predictor that stopped learning.

**What it trains on**
- The prepared dataset (S4, `skald prepare ljspeech`), split by utterance id: 98 % training, 2 % validation.
- Utterances with fewer frames than symbols, or more than 2,048 frames, are left out.

**Batches**
- Length-bucketed batches of at most 16 utterances and 5,000 padded frames (`data.epoch_batches`).
- On LJSpeech that is about 1,730 batches per epoch.

**Optimizer**
- Adam with β 0.9 / 0.98 and ε 1e-9.
- FastSpeech 2's Noam schedule: the rate rises for 4,000 steps to about 1e-3, then falls with 1/√step.
- Gradients are clipped to norm 1.

**Losses**
- L1 on the log-mel before and after the postnet (masked to the real frames).
- MSE on log-durations, pitch and energy (masked to the real symbols).
- The forward-sum loss.
- The binarisation loss: off for 10,000 steps, then ramping to full weight over the next 10,000.

**Speed:** on the RTX 3060 Laptop GPU a step takes about 0.5 s, so an LJSpeech epoch takes about 15 minutes. The default runs up to 1,000,000 steps; stop when the validation scores level off.

**Resuming**
- `checkpoint.bin` (model and Adam state) is written every 1,000 steps, at the end of a session and at the end.
- Written to a temporary file and renamed, so stopping at any moment loses at most the steps since the last checkpoint.
- A resumed run repeats the uninterrupted one: the batches of each epoch come from a seeded shuffle, and the random generator (dropout) is reseeded every step.
- `log.csv` is appended across sessions, so rows logged after the last checkpoint of an interrupted session appear twice.
- If the log's columns changed between sessions, `log.csv` is first rewritten with the new header: values move to their columns by name, and new columns are empty in older rows.

**Validation**, every 5,000 steps, on the first 64 validation utterances (by id):
- With teacher forcing: mel and postnet L1, the forward-sum loss, and `val_pitch`, the pitch predictor's error (MSE on normalised pitch). `val_pitch` stays near the variance of the targets (about 0.8 on LJSpeech) if the predictor has stopped learning.
- The first 4 are synthesised from their text alone (predicted durations, pitch and energy) and scored with MCD-DTW against the recording. The MCD uses S2's filterbank mel cepstrum, so its values are not comparable with published MCDs.
- Written to the run folder:
  - `acoustic.bin`, the model;
  - `align_<step>.png`, the soft alignment of the first validation utterance: frames left to right, symbols bottom to top, dark where attention is high;
  - `sample_<step>.wav`, that utterance synthesised through Griffin-Lim.

`acoustic_train` is the library form of the command.

## Fitting the pitch predictor

In a long run the pitch predictor overfits: its training error keeps falling while `val_pitch` rises. On LJSpeech, `val_pitch` was lowest (0.61) at step 10,000 and rose to 0.72 by step 40,000, while the mel scores were still improving. `tts-fit-pitch` replaces the pitch predictor of a trained model with one fitted on its own and stopped early:

```
skald tts-fit-pitch                       # <data root>/runs/acoustic/acoustic.bin into <data root>/runs/acoustic/pitch_fit
skald tts-say --model <data root>/runs/acoustic/pitch_fit/acoustic.bin "Some text." -o out.wav
```

- The pitch predictor gets new random weights; every other parameter is frozen. `pitch_fit_forward` detaches the encoder output (computed without dropout) before the predictor, so only the predictor gets gradients. Its targets are those of `acoustic_forward`, from the aligner's durations.
- Adam (β 0.9 / 0.98) at 5e-4 after a 500-step linear warmup, batches and gradient clipping as in training, pitch loss only.
- Every 500 steps the error is measured over the whole validation split, without dropout. The model is saved to `pitch_fit/acoustic.bin` whenever the error is the lowest so far.
- It stops after 6 validations without improvement, after 30,000 steps, or after `--hours`.
- `pitch_fit/log.csv` has the training and validation error of each validation.
- `--eval` only prints a model's pitch error over the whole validation split (`acoustic_pitch_error`), the measure the fit stops on. The training log's `val_pitch` uses the first 64 utterances only and comes out higher on LJSpeech.
- Results on LJSpeech, over the whole validation split. Both fits stopped after 3,500 steps (7 minutes) and had their best error at step 500.

  | Model | Pitch predictor trained with the model | Fitted |
  |---|---|---|
  | step 40,000 | 0.626 | 0.595 |
  | step 50,000 | 0.660 | 0.603 |
- A fit always starts over and replaces both files. The training run's `checkpoint.bin` and `acoustic.bin` are not touched: training continues with its own pitch predictor, and the fit is repeated on a later model.

`acoustic_fit_pitch` is the library form of the command.

## Multi-speaker training and zero-shot

A dataset becomes multi-speaker training data once it has speaker embeddings: `speaker_embeddings.bin` in its folder, one S8 embedding per utterance. `tts-train` then builds a multi-speaker model; without the file it trains a single-speaker one, as on LJSpeech.

```
skald prepare libritts-r train-clean-100 train-clean-360    # one store: <data root>/prepared/libritts-r-train-clean-100+train-clean-360
skald spk-embed <data root>/prepared/libritts-r-train-clean-100+train-clean-360
skald tts-train --data <data root>/prepared/libritts-r-train-clean-100+train-clean-360 --out <data root>/runs/acoustic_multi --init <data root>/runs/acoustic/pitch_fit/acoustic.bin --hours 2
```

- `prepare libritts-r` with several subsets makes one store; its audio paths start with the subset's name.
- `spk-embed` takes each utterance's log-mel from the S8 speaker feature caches (`prepared/speaker/<subset>`, matched by utterance id) and runs the encoder (`--model`, default the S8 result). Utterances that are in no cache are computed from the audio files when `--audio DIR` names the folder the dataset's audio paths are relative to.
- Each utterance is trained with its own embedding, as in SV2TTS (Jia et al. 2018). Utterances without an embedding are left out.
- `--init FILE` starts a new run from a trained single-speaker model of the same size (`acoustic_init_from`): all of its weights are copied, and the speaker layers start neutral, so training starts from that model's voice and alignment instead of from scratch. The pitch and energy statistics are recomputed from the new data.
- Pitch and energy are normalised with the statistics of all speakers together, so the pitch predictor learns each speaker's pitch from the embedding.

**Zero-shot synthesis:** `tts-say --voice FILE` speaks in the voice of a recording. With several files (comma-separated), the voice is the mean of their embeddings scaled to length 1.

```
skald tts-say --model <data root>/runs/acoustic_multi/acoustic.bin --vocoder <data root>/runs/vocoder/vocoder.bin --voice clip.wav "Some text." -o out.wav
```

**Zero-shot evaluation:** `tts-zero-shot` scores a multi-speaker model on speakers it has not seen, by default the prepared test-clean set (`skald prepare libritts-r test-clean`). Each speaker's utterances, in id order, are used three ways:
1. the first ones, up to at least 10 s of audio (`--ref-seconds`), form the reference clip the model is conditioned on;
2. the next 5 (`--sentences`) are synthesised from their text, vocoded, and compared with their recordings;
3. the rest form the speaker's enrolment, the mean of their embeddings.

The S8 encoder scores the synthesised and the real sentences alike against every speaker's enrolment. The real sentences give the ceiling. The command reports:
- the mean cosine to the same speaker and to the other speakers, for synthesis and recordings;
- the equal error rate of telling the speakers apart from these scores;
- the cosine of each synthesised sentence to its reference clip;
- MCD-DTW against the recordings.

Written to the output folder (default `zero_shot` beside the model): the reference clips and the synthesised and real sentences as WAVs, `sentences.tsv` and `summary.txt`.

**Dev-time check with independent models:** the S8 encoder is also what the model is conditioned on, so it is not an independent judge. `tools/ref/zero_shot_check.py` scores a `tts-zero-shot` folder with an ECAPA-TDNN speaker model (SpeechBrain, trained on VoxCeleb) and Whisper. Neither is a runtime dependency of skald.

```
python tools/ref/zero_shot_check.py <data root>/runs/acoustic_multi/zero_shot <data root>/LibriTTS_R/test-clean [--whisper small]
```

- ECAPA: the cosine of each synthesised and each real sentence to every speaker's reference clip; the mean for the same and for other speakers, the equal error rate, and the cosine of each synthesised sentence to its recording.
- Whisper: the word error rate against the LibriTTS-R normalised transcripts, with Whisper's English normaliser on both sides. The recordings' WER is Whisper's own error.
- Audio is resampled from 24 kHz to 16 kHz for both models.
- Written to the folder: `dev_check.tsv` (per sentence) and `dev_summary.txt`.
- It needs speechbrain 1.0.3 and openai-whisper 20250625 in a Python with torch 2.1. The ECAPA files (`hyperparams.yaml`, `embedding_model.ckpt`, `mean_var_norm_emb.ckpt`, `classifier.ckpt`, `label_encoder.txt` from huggingface.co/speechbrain/spkrec-ecapa-voxceleb) are read from `~/.cache/speechbrain/spkrec-ecapa-voxceleb`, because older huggingface_hub versions hang on the Hub's downloads. Whisper downloads its model itself into `~/.cache/whisper`.

**Results** (`runs/acoustic_multi/acoustic.bin`, step 30,000; LibriTTS-R train-clean-100 + train-clean-360, started from the S6 model; test-clean, 36 unseen speakers, 10-s reference clips, 5 sentences each):

| | Synthesised | Recordings (the ceiling) |
|---|---|---|
| S8 encoder, cosine to the same speaker / other speakers | 0.671 / 0.129 | 0.729 / 0.140 |
| S8 encoder, EER | 8.1% | 6.7% |
| ECAPA, cosine to the reference clip, same / other speakers | 0.450 / 0.187 | 0.698 / 0.191 |
| ECAPA, EER | 15.6% | 6.1% |
| Whisper small, word error rate | 3.1% | 3.8% |

- The synthesis is as intelligible as the recordings.
- The voice is partly captured. ECAPA puts the synthesis about two-thirds of the way from another speaker to the ceiling, with large differences between speakers (0.15 to 0.66). The S8 encoder scores it higher because the model was trained to match the S8 embedding.
- Validation mel L1 levelled off after 25,000 steps (0.678 at 25,000, 0.683 at 30,000), and S8-encoder similarity barely changed from step 10,000 on. Better zero-shot needs a better speaker encoder, not more training.

## Cloning a voice by adaptation

Adaptation fine-tunes the multi-speaker model on about 10 minutes of one speaker. The result is a model with its own voice: `tts-say` without `--voice` speaks in it. `skald clone` runs the whole path for a folder of your recordings and writes a voice bundle ([voice guide](voice_guide.md)).

```
skald tts-adapt p225 --mode decoder
skald tts-say --model <data root>/runs/adapt/p225_decoder/acoustic.bin --vocoder <data root>/runs/vocoder/vocoder.bin "Some text." -o out.wav
```

The speaker's data is a prepared dataset with speaker embeddings (`--data`, default `prepared/vctk`). For your own recordings: `skald record DIR` (see the audio guide), then `skald prepare user DIR SPEAKER` and `skald spk-embed` on the prepared folder.

**The voice:** an adapted model holds one trainable speaker embedding, `m.voice` (`acoustic_set_voice`). It replaces the per-utterance embedding wherever the model uses one. It starts as the mean S8 embedding of the training utterances, scaled to length 1.

**What trains** (`--mode`, `acoustic_adapt_setup`); everything else is frozen:

| Mode | Trains | Default steps, learning rate |
|---|---|---|
| `embedding` | the voice | 1000, 2e-3 |
| `cln` | the voice, the speaker projection and the conditional layer norms (AdaSpeech) | 1500, 5e-4 |
| `decoder` | those, the decoder blocks, the mel layer and the postnet | 1000, 2e-4 |

The defaults come from tuning on VCTK speaker p227, which is not in the benchmark. The vocoder is not fine-tuned; the S7 vocoder is used as it is.

**The split** (`adapt_split`): the speaker's utterances are ordered by a hash of their id. The first 20 (`--test`) are held out for evaluation. The next 10 (`--dev`) are the dev set. Training utterances follow until 10 minutes of audio (`--minutes`) are filled. The split depends only on the ids, so `tts-adapt-eval` finds the same held-out sentences.

**Training** (`acoustic_adapt`): Adam with 100 warmup steps, the training losses of the base model, dropout on. Every 250 steps, and once before the first step, the dev mel L1 is measured. The model with the lowest dev mel L1 is saved, so a mode that overfits keeps its best point; the decoder mode often peaks at step 250–500. Written to the output folder: `acoustic.bin`, `log.csv` and `split.tsv`.

**Evaluation:** `tts-adapt-eval SPEAKER...` synthesises each speaker's held-out sentences with each adapted model and, as the baseline, with the base model given a 10-s zero-shot reference clip cut from the training audio. It scores every sentence and the real recordings with the S8 encoder (cosine to each speaker's enrolment, the mean embedding of its training utterances, and the EER) and with MCD-DTW against the recordings. `tools/ref/adapt_check.py FOLDER` adds the independent scores: ECAPA cosine to each speaker's 60-s enrolment clip, and Whisper word error rate (same requirements as `zero_shot_check.py`).

**Results** (VCTK, 8 speakers, 4 female (p225, p234, p266, p294) and 4 male (p226, p237, p251, p345); 10 minutes of training audio each; 20 held-out sentences each; S7 vocoder):

| | Zero-shot | `embedding` | `cln` | `decoder` | Recordings (the ceiling) |
|---|---|---|---|---|---|
| ECAPA cosine, same / other speakers | 0.133 / 0.061 | 0.192 / 0.069 | 0.342 / 0.065 | 0.530 / 0.062 | 0.762 / 0.074 |
| ECAPA EER | 36.3% | 20.6% | 5.0% | 1.3% | 0.6% |
| S8 encoder cosine, same / other speakers | 0.690 / 0.112 | 0.631 / 0.126 | 0.700 / 0.115 | 0.698 / 0.118 | 0.781 / 0.127 |
| MCD-DTW | 39.7 | 35.8 | 33.3 | 33.2 | |
| Whisper small, word error rate | 2.8% | 3.8% | 4.4% | 3.3% | 3.3% |

- **The decoder mode clones best.** On ECAPA it closes about 63% of the gap between zero-shot and the recordings, and every speaker improves (per speaker 0.46–0.64, against 0.05–0.25 zero-shot).
- **MCD falls by 6.5** from zero-shot to `cln` or `decoder`, for every speaker.
- **Intelligibility holds**: the word error rate stays within about one point of the recordings'.
- **The S8 encoder cannot tell the systems apart.** The model is conditioned on S8 embeddings, so zero-shot already scores near the ceiling on S8, as in S9. ECAPA is the judge that matters here.
- The `embedding` mode alone helps little: the speaker information the model can express through one embedding is what zero-shot already uses.

**Time** for one speaker, 10 minutes of audio, the default steps:

| Mode | GPU (RTX 3060 Laptop, Vulkan) | CPU |
|---|---|---|
| `embedding` | 0.38 s per step, about 6.5 minutes | 3.8 s per step, about 65 minutes |
| `cln` | 0.38 s per step, about 9.5 minutes | 3.8 s per step, about 95 minutes |
| `decoder` | 0.55 s per step, about 9 minutes | 5.6 s per step, about 95 minutes |

The GPU times are the mean over the benchmark's 8 speakers and include the dev validations. The CPU times (AMD Ryzen 7 6800H, 16 threads) are measured over 20 steps and extrapolated; the CPU is about 10 times slower. A whole 8-speaker benchmark (24 runs) took 3 h 25 min on the GPU.

## Synthesis

```
skald tts-say "Printing, in the only sense with which we are at present concerned." -o out.wav
```

`synthesize(&m, symbols, pace, speaker)` runs the model on one symbol sequence and returns the log-mel and the predicted durations. A multi-speaker model needs `speaker`, the embedding of the voice.
- Durations are exp(prediction) − 1, rounded, times `pace` (> 1 speaks slower).
- It runs on the CPU or the GPU, wherever the parameters are.

`mel_to_audio(log_mel, iterations)` turns the log-mel into 24 kHz audio:
1. exp;
2. the pseudo-inverse of the 100-band filterbank (`dsp.mel_pseudo_inverse`, Wᵀ(WWᵀ)⁻¹; WWᵀ has a condition number of about 31);
3. negative values set to 0;
4. Griffin-Lim (S2) with momentum, 64 iterations by default.

Griffin-Lim speech sounds metallic; the neural vocoder of S7 replaces this step.

## Files

`acoustic_save(&m, path, opt, step)` writes a wotan parameter file whose metadata line holds:
- the configuration;
- the pitch and energy statistics;
- the step.

`acoustic_load(path, opt)` rebuilds the model from it. With `opt` it also restores the Adam state, for resuming. Files of single-speaker models from before `speaker_dim` existed (format version 1) still load. An adapted model's file (format version 3) also holds its voice, marked `voice=1` in the metadata; files of versions 1 and 2 still load.

`speaker_embeddings.bin` (`data.embeddings_write`, `data.embeddings_read`) holds a description line, the utterance ids and one float32 embedding per id.

## Validation against references

| Checked | Against | Result |
|---|---|---|
| Alignment prior | the reference script, which matches `scipy.stats.betabinom` to 4e-14 | within 8e-15 |
| Monotonic alignment search | a brute-force search over all monotonic paths, on random inputs | identical |
| The whole model, tiny size, closed-form weights (`tools/ref/acoustic_ref.py`), on the CPU | a hand-written PyTorch copy | every loss term within 5e-16, every gradient within 8e-14, the same durations, 40 Adam steps within 5e-16 |
| The same on the GPU | the same | float32 precision, no CPU fallback |
| Multi-speaker model (speaker projection and conditional layer norms, `acoustic_ref.py --speakers`), on the CPU | the PyTorch copy with the same layers | every loss term within 5e-16, every gradient within 4e-14, the same durations, 40 Adam steps within 7e-15 |
| The same on the GPU | the same | losses within 1.2e-7, gradient norms within 4.2e-6, no CPU fallback |
| Warm start (`acoustic_init_from`) | the single-speaker model it starts from | identical losses and synthesis for any speaker embedding; models of another size refused |
| Resuming multi-speaker training | the uninterrupted run, with speaker embeddings read from a file | bitwise identical; the utterance without an embedding is left out |
| Adaptation in each mode (`acoustic_ref.py --adapt`), on the CPU | the PyTorch copy with a trainable voice and the same frozen parameters | every gradient within 1e-15, 40 Adam steps within 4e-16, frozen parameters unchanged |
| The same on the GPU | the same | gradient norms within 2.4e-7, losses within 5.8e-6, no CPU fallback |
| Adapted model file | the model before saving; the base model given the same embedding | voice restored exactly; identical losses |
| Adaptation runs | a second run with the same seed | identical |
| Pitch targets without outlier frames | the reference, with one 600 Hz frame in the parity batch | part of the parity rows above (the pitch loss is 0.706 with the frame left out, 1.761 with it) |
| Encoder output depends on the symbols | a new base model on 24 random symbol sequences | the encoder output at each position varies by 0.42 of its size over the sequences (wotan's default embeddings: 0.02; the test requires 0.3) |
| Pitch predictor reset | two resets with the same seed; the model before the reset | identical new weights; Adam moments and step counts cleared; every other parameter and its Adam state unchanged |
| Reproducibility on the GPU | the same parity run (and the G2P one) a second time | bitwise identical; on LJSpeech, 400 steps resumed at step 200 end with the same log rows and a byte-identical checkpoint |
| Mel pseudo-inverse | `numpy.linalg.pinv` | within 1e-14 |

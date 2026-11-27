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
skald say --model <data root>/runs/acoustic/pitch_fit/acoustic.bin "Some text." -o out.wav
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

## Synthesis

```
skald say "Printing, in the only sense with which we are at present concerned." -o out.wav
```

`synthesize(&m, symbols, pace)` runs the model on one symbol sequence and returns the log-mel and the predicted durations.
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

`acoustic_load(path, opt)` rebuilds the model from it. With `opt` it also restores the Adam state, for resuming.

## Validation against references

| Checked | Against | Result |
|---|---|---|
| Alignment prior | the reference script, which matches `scipy.stats.betabinom` to 4e-14 | within 8e-15 |
| Monotonic alignment search | a brute-force search over all monotonic paths, on random inputs | identical |
| The whole model, tiny size, closed-form weights (`tools/ref/acoustic_ref.py`), on the CPU | a hand-written PyTorch copy | every loss term within 5e-16, every gradient within 8e-14, the same durations, 40 Adam steps within 5e-16 |
| The same on the GPU | the same | float32 precision, no CPU fallback |
| Pitch targets without outlier frames | the reference, with one 600 Hz frame in the parity batch | part of the parity rows above (the pitch loss is 0.706 with the frame left out, 1.761 with it) |
| Encoder output depends on the symbols | a new base model on 24 random symbol sequences | the encoder output at each position varies by 0.42 of its size over the sequences (wotan's default embeddings: 0.02; the test requires 0.3) |
| Pitch predictor reset | two resets with the same seed; the model before the reset | identical new weights; Adam moments and step counts cleared; every other parameter and its Adam state unchanged |
| Reproducibility on the GPU | the same parity run (and the G2P one) a second time | bitwise identical; on LJSpeech, 400 steps resumed at step 200 end with the same log rows and a byte-identical checkpoint |
| Mel pseudo-inverse | `numpy.linalg.pinv` | within 1e-14 |

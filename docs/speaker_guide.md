# Speaker encoder guide

`skald/speaker` turns speech into a speaker embedding: a vector of length 1 whose direction identifies the voice, whatever is said. Two recordings of the same speaker give embeddings with a high cosine similarity. The multi-speaker acoustic model is conditioned on these embeddings, and the consent check compares them.

```
40-band log-mel ─► 3 LSTM layers ─► last hidden state ─► linear ─► ReLU ─► L2 normalisation ─► embedding
```

```odin
import speaker "../skald/speaker"
```

## The model

The GE2E d-vector model (Wan et al. 2018) in the layout of the Real-Time-Voice-Cloning encoder (Jemine 2019). `ENCODER_BASE` has 1.4 million parameters:

- **Input:** windows of 160 frames (1.6 s) of 40-band log-mel.
- **3 LSTM layers** of width 256. wotan's LSTM has one bias per layer where PyTorch has two (`b_ih` and `b_hh`); the forward pass is the same.
- **Output:** the last layer's hidden state after the last frame, a linear layer to 256 values, ReLU, and division by the vector's length + 1e-5.
- **Initialisation** as PyTorch's `nn.LSTM` and `nn.Linear`: every weight U(±1/√256). The single LSTM bias is the sum of two such draws, as `b_ih + b_hh` would be.

`encoder_parameters` lists the tensors in a fixed order for the optimizer, the device, model files and the PyTorch reference. The last two are the loss's similarity scale and offset, which are trained too.

## Features

`utterance_mel` computes the features of mono audio at 16 kHz, as GE2E specifies them: 25 ms windows every 10 ms, 40 mel bands.

1. Resample to 16 kHz (`data.load_mono`, as `scipy.signal.resample_poly`).
2. Trim leading and trailing audio more than 40 dB below the loudest frame (frames of 512 samples every 160).
3. Scale to an RMS level of −30 dBFS, so the embedding does not depend on recording level.
4. Log-mel: n_fft 512 with a 400-sample Hann window, hop 160, centred frames with reflect padding, 40 Slaney bands of the magnitude spectrum over 0–8 kHz, natural log floored at 1e-5.

## Feature caches

A training step needs 640 windows from 640 utterances, too many to decode from audio each step. `skald spk-prepare` computes the features of a whole corpus once into a feature cache:

```
skald spk-prepare train-clean-100 train-clean-360 dev-clean test-clean
```

- A corpus is a LibriTTS-R subset name (under `<data root>/LibriTTS_R/`) or a folder.
- The speaker is the first folder level below the corpus and the chapter (the recording session) the second, as in LibriTTS-R's `<speaker>/<chapter>/<id>.wav`.
- The cache goes to `<data root>/prepared/speaker/<name>/`: `mels.bin` holds every utterance's log-mel as float32, and `index.tsv` lists speaker, chapter, id, frame count and offset. A complete cache with the same settings is kept.
- Files that cannot be read, are silent or are shorter than one window of audio after trimming are skipped.
- On a Ryzen 7 6800H with 16 threads, dev-clean (5,736 utterances, 8.9 hours) takes 8 seconds and 512 MB.

`cache_open`, `cache_read` (frames of one utterance) and `cache_mel` (a whole utterance) read a cache. Training reads the frames it needs from `mels.bin` at each step, so a cache need not fit in memory.

### Common Voice

LibriTTS-R's training sets have 1,068 speakers. Common Voice English (CC0, from the Mozilla Data Collective) adds tens of thousands more. Most of its speakers recorded only a few clips, so `tools/cv_subset.py` takes a subset from the downloaded archive, streaming it once without unpacking it:

```
python -I tools/cv_subset.py cv-corpus-27.0-2026-09-11-en.tar.gz <data root>/cv-en-27
skald spk-prepare <data root>/cv-en-27
```

- Only validated clips (`validated.tsv`) of at least 3 s (`clip_durations.tsv`) count.
- A speaker (`client_id`) takes part with at least 10 such clips, and keeps at most 20, chosen at random with a fixed seed (`--min-clips`, `--per-speaker`, `--min-seconds`, `--seed`).
- The clips are written as `<speaker>/cv/<id>.mp3`, the speaker folder being the first 16 hex digits of `client_id`. Common Voice records no sessions, so each speaker's clips are one chapter.
- `speakers.tsv` lists each speaker's client_id, clip count, gender and accent. `--dry-run` only reports the selection.

From version 27.0 (95 GB compressed, 1.93 million validated clips of 84,779 speakers), this gives 385,152 clips of 22,865 speakers. The stream takes 24 minutes. The cache holds 477 hours after trimming, takes 27.5 GB and 16 minutes to build, and 22,587 of its speakers have the 10 utterances of 160 frames training needs. Of the speakers who give a gender, 8,498 are male and 2,669 female; 11,692 give none.

Training on this subset next to LibriTTS-R made the encoder worse on dev-clean, both with uniform batches (95% Common Voice speakers: 20.4% EER at step 5,000, 18.4% at 15,000) and with half of each batch from each (16.1% at 5,000, 13.8% at 15,000), against 11.1% and 9.8% for LibriTTS-R alone. Each Common Voice speaker is one recording session, so the encoder can tell them apart by microphone and room, which does not carry over. The default training therefore uses LibriTTS-R only, with augmentation instead.

## Training

```
skald spk-train                 # train-clean-100 and train-clean-360, validated on dev-clean, into <data root>/runs/speaker
skald spk-train --hours 2       # one session: stops after 2 hours with a checkpoint
skald spk-train --no-augment --out <data root>/runs/speaker_noaug   # without augmentation
```

Running the same command again continues from the checkpoint; `--fresh` starts over. Options are not stored in the checkpoint, so every session of a run needs the same ones (`--no-augment` in particular). `--data` replaces the training caches with a comma-separated list of cache folders.

**Batches**
- Each step draws 64 different speakers and 10 different utterances of each, as Real-Time-Voice-Cloning does.
- Each utterance gives one random 160-frame window.
- Only speakers with at least 10 utterances of at least 160 frames take part, and only those utterances.
- The draws come from the seed and the step, so a resumed run repeats the uninterrupted one.

**Augmentation** (on by default, `--no-augment` turns it off; `AUGMENT_DEFAULT`, `augment.odin`). Without it, the encoder learns LibriTTS-R's 1,068 speakers by heart: the training loss keeps falling while the dev-clean EER is lowest at step 10,000 and rises after. With it, half of the windows are changed, each by a random non-empty combination of:
- **Reverberation:** RT60 0.2–0.8 s, direct-to-reverberant ratio −3 to 10 dB. Each band's power gets an exponentially decaying tail; up to 50 frames before the window supply the tail of its first frames.
- **Noise:** coloured Gaussian noise (power ∝ 1/f^β, β from 0 to 2) at 5–30 dB SNR, added in power. The noise mels are made once, when training starts: 8,192 frames for each of 5 values of β, as the STFT of windowed white noise would give them (complex Gaussian bins convolved with the Hann window's spectrum). A window takes a random stretch of one of them.
- **Channel EQ:** a smooth gain curve over the bands, a tilt of up to ±6 dB and three cosines of up to ±2 dB.

The cache holds log-mels, not audio, so all of this is done on the mel bands, ignoring phase; the tests compare each with the same done on audio. Afterwards a window is scaled back to its energy before (utterances are level-normalised) and floored at log 1e-5. The draws come from a second random stream of the seed and the step: the windows are the same as without augmentation, and a resumed run repeats the uninterrupted one. It adds about 1% to a step.

**Loss** (GE2E softmax, `ge2e_loss`), computed exactly as Real-Time-Voice-Cloning computes it:
- Each speaker's centroid is the mean of its 10 embeddings, divided by its length + 1e-5.
- Each embedding is compared by dot product with every other speaker's centroid, and with its own speaker's centroid computed without itself (the exclusive centroid of GE2E's equation 8).
- The similarities are multiplied by a trained scale w (starting at 10) and shifted by a trained offset b (starting at −5).
- The loss is the mean softmax cross-entropy against the own speaker. The offset adds the same value to every similarity, so its gradient is zero and b stays at −5.

**Optimizer**
- Adam at a constant learning rate of 1e-4.
- The gradients of w and b are multiplied by 0.01, then the global gradient norm is clipped to 3.
- The log reports the loss, the gradient norm before clipping, w and b.

**Validation**, every 5,000 steps, on up to 16 utterances of each dev-clean speaker (611 utterances of 40 speakers, none of them in training):
- Each utterance's embedding is computed from all its windows (see Embeddings).
- Every pair of utterances is a verification trial: a target trial if both are of one speaker, a non-target trial otherwise. Its score is the cosine of the two embeddings.
- `val_eer` is the equal error rate over all trials: the rate at which, at some threshold, as many target trials are rejected as non-target trials accepted.
- `val_eer_session` counts as target trials only pairs from different chapters, so they are recorded in different sessions.

**Files**, in the run folder:
- `log.csv`: one row every 100 steps, with the validation columns −1 between validations.
- `checkpoint.bin`: the encoder and its Adam state, every 1,000 steps, at a session stop and at the end.
- `encoder.bin`: the encoder alone, at each validation.
- `encoder_best.bin`: the encoder of the validation with the lowest `val_eer` so far. A resumed run keeps comparing with it; a run from step 0 replaces it.

`speaker_train` is the library form of the command and `encoder_step` is one step.

## Embeddings

`embed_utterances(&e, mels)` gives the embeddings of whole utterances:

- Windows of 160 frames start every 80 frames while a whole window fits. One more window ends at the last frame if the last frames are not covered yet.
- An utterance shorter than 160 frames has one window, padded with silence (log 1e-5).
- The utterance's embedding is the mean of its windows' embeddings, divided by its length.
- The windows run through the encoder 256 at a time, on the CPU or the GPU, wherever the encoder's parameters are.

```
skald spk-similarity enrolment.wav test1.wav test2.wav   # cosine of the first file's embedding to each other's
skald spk-eval                                           # equal error rates on dev-clean and test-clean
skald spk-eval --embeddings emb.tsv dev-clean            # also writes every utterance's embedding
skald spk-eval --enrol 60 --group 3                      # also verification against enrolments
python tools/speaker_tsne.py emb.tsv plot.png --corpus dev-clean   # t-SNE plot of the embeddings
```

Both commands use `<data root>/runs/speaker/encoder_best.bin` unless `--model` names another encoder.

`spk-eval` reports, for each held-out cache, the equal error rate over all trials and over cross-session trials, with the threshold there, and the mean cosine of same-speaker and different-speaker pairs.

With `--enrol K`, it also verifies speakers the way a consent check does (`enrolment_scores`). Each speaker's first K utterances, averaged, are its enrolment, standing in for the recordings a voice is cloned from. Its other utterances, averaged in groups of `--group G`, are test samples, like a consent clip. Every test sample is scored against every speaker's enrolment. Besides the equal error rate, it reports the share of true speakers rejected when at most 1% or 0.1% of other speakers are accepted (`miss_rate_at`).

## Results

The encoder in `runs/speaker` was trained with augmentation for 16,717 steps (two 4-hour sessions); `encoder_best.bin` is from step 15,000. Training loss and validation EER, on 16 utterances per dev-clean speaker:

| Step | Loss | val_eer | Without augmentation (`runs/speaker_noaug`): loss | val_eer |
|---|---|---|---|---|
| 5,000 | 1.23 | 10.5% | 0.74 | 11.1% |
| 10,000 | 0.98 | 10.8% | 0.54 | 9.6% |
| 15,000 | 0.84 | 10.4% | 0.43 | 9.8% |
| 25,000 | | | 0.27 | 10.3% |

Both runs level off at about 10% after 5,000–10,000 steps. Augmentation keeps the training loss high but does not lower the validation EER. The limit seems to be LibriTTS-R's 1,068 speakers.

On all utterances of the held-out sets, `spk-eval` gives:

| | Augmented, step 15,000 | Without augmentation, step 25,000 |
|---|---|---|
| dev-clean (40 speakers, 5,736 utterances): EER | 12.2% | 11.8% |
| dev-clean, across sessions | 13.8% | 13.3% |
| **test-clean** (39 speakers, 4,837 utterances): EER | **13.6%** | 14.8% |
| test-clean, across sessions | **15.2%** | 17.1% |

dev-clean chose the checkpoints, so test-clean is the fair comparison, and there the augmented encoder is better. Neither reaches the 5% that SPEC S8 asked for.

Enrolment of 60 utterances (about 5.6 minutes), test-clean:

| Test sample | EER | Rejected at 1% false acceptance | Rejected at 0.1% |
|---|---|---|---|
| 1 utterance (about 6 s) | 8.8% | 32% | 57% |
| 3 utterances (about 17 s) | 6.1% | 18% | 40% |

Averaging helps a great deal. As a consent check, the encoder can hold false acceptance at 1% if about one genuine clip in five has to be recorded again.

![t-SNE of test-clean embeddings](speaker_tsne.png)

20 test-clean speakers, one colour each and one marker per chapter. Most speakers form one cluster. Some (4446, 7127, 8463, 8555) form one per recording session, which is where cross-session trials lose.

**Speed** on the RTX 3060 Laptop GPU (Vulkan): a training step takes 1.6–1.7 s, so 15,000 steps take about 7 hours. `spk-eval` of dev-clean and test-clean (10,573 utterances, 28 million trials) takes about a minute. On the CPU (Ryzen 7 6800H), embedding 198 dev-clean utterances, about 18 minutes of speech, takes 13 s, start-up included.

## Files

`encoder_save(&e, path, opt, step)` writes a wotan parameter file whose metadata line holds the feature settings, the sizes and the step (`skald-speaker 1 sample_rate=16000 n_fft=512 ... step=25000`); a file saved after a validation also holds its equal error rate (`val_eer=0.1028`). `encoder_load(path, opt)` rebuilds the encoder from it. A feature cache records its feature settings, and training refuses caches whose settings differ from the encoder's.

## Validation against references

| Checked | Against | Result |
|---|---|---|
| The encoder, the GE2E loss and the training step at a tiny size (3 LSTM layers of 6, embedding 4, 3 speakers × 4 windows of 7 frames), integer-hash weights, on the CPU (`tools/ref/speaker_ref.py`) | a PyTorch copy that uses `torch.nn.LSTM` (with `b_hh` held at 0), `nn.Linear`, `cross_entropy` and `clip_grad_norm_`, written from Real-Time-Voice-Cloning's `encoder/model.py` | embeddings within 6e-16, loss within 5e-16, every gradient within 2e-14, 5 Adam steps within 2e-15 (relative) |
| The same on the GPU | the same | float32 precision, no CPU fallback; a second run bitwise identical |
| The equal error rate | `sklearn.metrics.roc_curve`, interpolated where 1 − TPR crosses FPR | equal |
| The features of a test signal and of three LibriTTS-R utterances | librosa (`effects.trim`, `feature.melspectrogram`) after `scipy.signal.resample_poly` | within 1e-10 (relative) |
| Resuming | 6 steps with augmentation against 3, a checkpoint and 3 more, on a generated corpus | identical parameters |
| Generated noise mels (β 0 and 2) | the log-mel of real white and brown Gaussian noise | per-band mean (up to a common offset) within 0.4 dB, per-band spread within 0.25 dB |
| Channel EQ (12 dB tilt, 3 dB ripple) on a dev-clean utterance | the utterance filtered by the gain curve interpolated over frequency | 0.13 dB mean difference (the clean log-mel differs by 3.5 dB) |
| Noise mixing at 10 dB SNR | the log-mel of the utterance plus white noise | 0.65 dB (clean: 16.8 dB) |
| Reverberation (RT60 0.5 s, DRR 3 dB) | the utterance convolved with a synthetic room response (direct sound and an exponentially decaying Gaussian tail) | 1.9 dB (clean: 7.7 dB) |
| Augmented batches | the batch without augmentation | the unaugmented windows identical; reproducible from the seeds |
| Enrolment scores and the miss rate at a false-acceptance rate | hand-computed values (averaged embeddings of 2/√5 and 1/√5 cosine, small score lists) | equal |

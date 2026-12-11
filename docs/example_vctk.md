# End-to-end example: cloning a VCTK speaker

This example clones VCTK speaker p226 (male, English accent, from Surrey) from 10 minutes of his recordings. It then speaks new text with the voice and measures how close the result is to his real recordings. The commands are the ones that produced the results below. They ran on 2026-12-11 on an RTX 3060 Laptop GPU and a Ryzen 7 6800H.

It needs:

- the stock models ([training guide](training_guide.md), steps 1–6);
- VCTK downloaded into `<data root>/VCTK-Corpus-0.92/`;
- `skald` on the PATH, as in the training guide.

## 1. Prepare VCTK and its speaker embeddings

**Windows** (PowerShell):

```powershell
skald prepare vctk
skald spk-embed "$env:SKALD_DATA\prepared\vctk" --no-cache --audio "$env:SKALD_DATA\VCTK-Corpus-0.92"
```

**macOS and Linux**:

```sh
skald prepare vctk
skald spk-embed "$SKALD_DATA/prepared/vctk" --no-cache --audio "$SKALD_DATA/VCTK-Corpus-0.92"
```

- **Prepare** reads the 44,283 FLAC recordings of the 109 speakers (microphone 1) into `prepared/vctk/`: 5.4 GB, 31 minutes.
- **spk-embed** gives every utterance its speaker embedding from the speaker encoder. VCTK is not in the encoder's feature caches, so `--no-cache --audio` computes them from the audio files.

Both are done once for all VCTK speakers.

## 2. Adapt the multi-speaker model to p226

**Windows** (PowerShell):

```powershell
skald tts-adapt p226 --mode decoder --out "$env:SKALD_DATA\runs\example\p226_decoder"
```

**macOS and Linux**:

```sh
skald tts-adapt p226 --mode decoder --out "$SKALD_DATA/runs/example/p226_decoder"
```

p226's utterances are split by a hash of their ids:

- 20 are held out for testing: the sentences of `benchmarks/vctk.tsv`;
- 10 are the dev set;
- the next 154 (10.1 minutes) train.

The `decoder` mode trains the voice embedding, the speaker layers and the decoder: 23.4 million of the model's parameters.

```
1000 steps in 725 s (0.725 s per step, validation excluded); dev mel L1 1.1517 before, best 0.7158 at step 500
```

- The dev mel L1 fell from 1.15 to 0.72 by step 500 and did not improve after: the model starts to overfit 10 minutes of audio.
- The model of step 500 is the one saved, `acoustic.bin`.
- The run took 12 minutes.
- Adaptation is deterministic: this model is byte for byte the one the S10 benchmark made for p226.

## 3. Bundle the voice and speak

**Windows** (PowerShell):

```powershell
skald bundle --model "$env:SKALD_DATA\runs\example\p226_decoder\acoustic.bin" --name p226 -o p226.skald
skald say --voice p226.skald "Please call Stella. Ask her to bring these things with her from the store." -o hello.wav
```

**macOS and Linux**:

```sh
skald bundle --model "$SKALD_DATA/runs/example/p226_decoder/acoustic.bin" --name p226 -o p226.skald
skald say --voice p226.skald "Please call Stella. Ask her to bring these things with her from the store." -o hello.wav
```

```
p226.skald: voice "p226" (adapted, f32 weights), 226.9 MB
hello.wav: 3.13 s of audio in the voice "p226", 2 sentence(s)
synthesis 0.42 s, real-time factor 0.135 (bundle load 1.01 s)
```

- The bundle is a single file and needs nothing else to speak: no data root, no model files.
- `say` ran on the CPU. Add `--gpu` to use the GPU.

## 4. Evaluate

```
skald eval benchmarks/vctk.tsv --voice p226=p226.skald -o p226_eval
python tools/ref/eval_check.py p226_eval          # optional, development only (ECAPA, Whisper)
```

`eval` speaks p226's 20 held-out sentences and compares each with his recording. The other seven speakers of the list are not synthesised, but their enrolments serve as other speakers in the similarity trials. It took 23 s; the ECAPA and Whisper check took under 3 minutes.

Results, with a zero-shot bundle of p226 for comparison. The zero-shot bundle is the same multi-speaker model, unadapted, given the mean embedding of p226's 60-s enrolment (`skald bundle --voice` with those recordings; see the evaluation guide):

| p226, 20 held-out sentences | Adapted | Zero-shot | Recordings |
|---|---|---|---|
| MCD-DTW (dB) | 36.45 | 41.43 | |
| F0 RMSE (Hz / cents) | 13.7 / 210 | 11.9 / 185 | |
| Voicing decision error | 0.157 | 0.147 | |
| ECAPA cosine to his enrolment | **0.517** | 0.137 | 0.726 |
| ECAPA cosine of other speakers' enrolments | 0.075 | | 0.064 |
| Whisper small WER | 4.2 % | | 0.7 % |
| S8 encoder cosine | 0.616 | 0.612 | 0.695 |
| RTF (CPU) | 0.15 | | |

What this shows:

- **The voice is recognisably p226's, but not fully.** On ECAPA, a speaker model skald was never trained with, adaptation moves the similarity from 0.137 (zero-shot) to 0.517. The recordings score 0.726. The ECAPA EER against the other seven speakers is 0 % for the adapted voice: every sentence is closer to p226's enrolment than to anyone else's.
- **The spectrum is closer to the recordings** (MCD 5 dB lower).
- **Pitch is not better than zero-shot.** The F0 RMSE and the voicing error are slightly higher for this speaker. Adaptation trains the decoder, not the pitch predictor, and the F0 RMSE mostly measures intonation that differs from the speaker's own reading.
- **Intelligibility is good but below the recordings.** Whisper misheard 4.2 % of the words against 0.7 % on the recordings. Over all 8 benchmark speakers the adapted voices give 3.6 % against 3.1 % (evaluation guide).
- **The S8 encoder cannot tell adapted from zero-shot** (0.616 against 0.612). The multi-speaker model is conditioned on its embeddings, so it rates any voice the model is given as close. Use ECAPA to judge cloning.
- p226 is typical of the benchmark: over its 8 speakers the adapted voices average 0.530 on ECAPA, zero-shot 0.137 and the recordings 0.763.

To listen, compare `p226_eval/p226/<id>.wav` (the clone) with `p226_eval/real/p226/<id>.wav` (the recording).

## Your own voice

The same path, with your recordings instead of VCTK's, is what `skald record` and `skald clone` do ([voice guide](voice_guide.md)). `clone` holds out no test sentences: all but 10 dev recordings train. To evaluate your voice, record a few extra sentences that `clone` does not get, and write them into a benchmark list with your enrolment recordings (evaluation guide). Read the [safety guide](safety_guide.md) before cloning anyone's voice but your own.

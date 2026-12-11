# Evaluation guide

`skald eval` scores voices on a fixed list of sentences, so results can be compared from one model to the next. Each test sentence is synthesised with a voice bundle, or read from a folder of WAVs that another system made, and compared with a recording of the same sentence. The code is in `skald/eval`; the command is in `cmd/skald/eval.odin`.

## Running it

```
skald eval benchmarks/ljspeech.tsv --voice ljspeech.skald
skald eval benchmarks/vctk.tsv --voice p225=p225.skald --voice p226=p226.skald ...
skald eval benchmarks/vctk.tsv --wavs other_system/
```

- `--voice SPEAKER=FILE` gives the bundle for one speaker of the list. Without `SPEAKER=`, the bundle is used for every speaker; that suits a single-speaker list.
- Speakers that have no voice are not synthesised. Their enrolments still count as other speakers in the similarity trials.
- `--wavs DIR` scores existing files instead of synthesising: `DIR/<speaker>/<id>.wav` or `DIR/<id>.wav` for every test sentence of the list.
- `--limit N` scores only the first N test sentences of each speaker.
- `--gpu` synthesises and embeds on the GPU. Synthesis runs on the CPU by default, as with `say`, so the real-time factor is the CPU's.
- `--no-similarity` skips the speaker encoder. Without the default encoder file, similarity is skipped with a note.
- The recordings are read from the data root (`SKALD_DATA`).

The output folder (default `<data root>/runs/eval/<list name>`) holds:

- `<speaker>/<id>.wav`: the synthesis;
- `real/<speaker>/<id>.wav`: the recording as it was scored (cut and resampled to 24 kHz);
- `enrol/<speaker>.wav`: the speaker's enrolment recordings joined;
- `sentences.tsv`: one row of scores per sentence;
- `summary.txt`: the means, per speaker and overall, which are also printed.

The WAVs are peak-normalised to -1 dBFS. The scores are computed on the samples before that.

## What is measured

All scores compare a synthesised sentence with its recording at 24 kHz, with skald's own analysis settings (`dsp.MEL_24K`, `dsp.F0_24K`).

- **MCD-DTW** (dB): the 100-band log-mel spectrograms are turned into mel cepstra c1–c24 (orthonormal DCT, c0 left out), aligned by DTW, and `(10 / ln 10) sqrt(2 Σ (a_k − b_k)²)` is averaged over the path. This is the frame formula of Kubichek (1993) and pymcd, but on the filterbank cepstrum, not the SPTK mel-cepstrum of a WORLD envelope. skald's values are therefore much larger than published MCDs: compare them only with each other. Lower is better.
- **F0 RMSE** (Hz and cents): pYIN finds the F0 of both signals. Its frames are the spectrogram's frames, so the DTW path above pairs them. The RMSE is taken over the pairs that both signals voice, in Hz and in cents (1200 log2 of the ratio). Cents weigh low and high voices alike. The score includes every difference in intonation: a sentence can be said well with a melody other than the reader's. It is a measure of distance from the recording, not of naturalness.
- **VDE** (voicing decision error): the share of path pairs voiced in one signal only (Nakatani et al. 2008).
- **Speaker similarity** (`cos`): the S8 speaker encoder's cosine between the sentence and the speaker's enrolment. The enrolment is the normalised mean embedding of the list's `enrol` recordings, which are never test sentences. `cos real` is the same for the recording, the ceiling.
- **EER**: with two or more enrolled speakers, every scored sentence is a target trial against its own speaker's enrolment and a non-target trial against each other speaker's. `speaker.eer` gives the equal error rate of the synthesis, and of the recordings as the ceiling.
- **RTF**: synthesis wall-clock time (text front end, acoustic model, vocoder) over the length of the audio, summed over the sentences.

The S8 encoder is a weak judge of cloning. The multi-speaker model is conditioned on S8 embeddings, so zero-shot synthesis scores close to the recordings on it (see the acoustic guide). Use the independent check below for similarity claims.

## The benchmark lists

A benchmark list is a tab-separated file (format in `skald/eval/benchmark.odin`). Lines starting with `#` are comments. The header is:

```
role	speaker	id	audio	start	end	text
```

- `role` is `test` (scored) or `enrol` (enrolment only).
- `audio` is a path relative to the data root.
- `start` and `end` are sample positions at 24 kHz after resampling, the part that is used (`end` 0: to the end).
- `text` is the sentence.

Two lists come with skald in `benchmarks/`:

| List | Test sentences | Enrolment |
|---|---|---|
| `ljspeech.tsv` | 100: the first, by id, of the acoustic model's validation split of LJSpeech 1.1 (2 % by id hash; training never saw them) | the first training utterances, 61 s |
| `vctk.tsv` | 160: the 20 held-out sentences of each of the 8 VCTK speakers of the adaptation benchmark (p225, p234, p266, p294 female; p226, p237, p345, p251 male), the split of `tts-adapt` | each speaker's adaptation recordings, 60–63 s |

The recordings are cut to the speech span that the preparation found. `tools/make_benchmarks` rebuilds both lists from the prepared datasets (`odin run tools/make_benchmarks -- benchmarks`). The lists are kept fixed so that results stay comparable; rebuild them only if the splits change.

Your own recordings can be a list too. Write the header and one row per recording, with `0 0` as the span.

## Independent checks (development only)

`tools/ref/eval_check.py FOLDER` scores an output folder with two models that skald never trained with:

- speaker similarity with SpeechBrain's ECAPA-TDNN (VoxCeleb), against the `enrol/` clips, with the EER (sklearn's ROC, as `speaker.eer`);
- intelligibility as Whisper's word error rate against the list's text.

It scores the synthesis and the recordings alike. It needs plain `python` with torch 2.1, speechbrain 1.0 and openai-whisper. The ECAPA files are read from `~/.cache/speechbrain/spkrec-ecapa-voxceleb`; see the acoustic guide for how to fetch them. It writes `dev_check.tsv` and `dev_summary.txt` into the folder. On the CPU it takes a few seconds per WAV with Whisper small, so a VCTK folder (320 WAVs) takes about 16 minutes and an LJSpeech folder (200 WAVs) about 12.

## Results

Baseline of the stock models (2026-12-11), on the CPU (Ryzen 7 6800H):

- **LJSpeech**: the single-speaker model (S6, pitch-fitted) with the S7 vocoder, as an f32 bundle.
- **VCTK**: the multi-speaker model (S9) two ways. *Zero-shot* bundles hold the mean S8 embedding of each speaker's enrolment recordings. *Adapted* bundles hold the S10 `decoder` adaptations, trained on 10 minutes of each speaker.

| | LJSpeech | VCTK zero-shot | VCTK adapted (`decoder`) | VCTK recordings |
|---|---|---|---|---|
| sentences | 100 | 160 | 160 | |
| MCD-DTW (dB) | 39.90 | 41.54 | 36.24 | |
| F0 RMSE (Hz / cents) | 48.4 / 383 | 24.4 / 316 | 20.8 / 286 | |
| VDE | 0.146 | 0.181 | 0.174 | |
| S8 cosine, same / other speakers | 0.628 / – | 0.742 / 0.098 | 0.669 / 0.106 | 0.768 / 0.118 (LJSpeech 0.699) |
| S8 EER | – | 0.62% | 1.52% | 1.88% |
| RTF (CPU) | 0.105 | 0.132 | 0.135 | |
| ECAPA cosine, same / other speakers (`eval_check.py`) | 0.692 / – | 0.137 / 0.057 | 0.530 / 0.062 | 0.763 / 0.073 (LJSpeech 0.791) |
| ECAPA EER | – | 32.1% | 1.25% | 0.62% |
| Whisper small WER | 2.42% (recordings 1.86%) | 2.62% | 3.61% | 3.07% |

Each `skald eval` run took 2–3 minutes; the ECAPA and Whisper rows come from `tools/ref/eval_check.py` on the same folders. With `--gpu` the scores are the same to the printed digits and the RTF falls to about 0.04 on these short sentences.

What the numbers say:

- **Adaptation is closer to the recordings** than zero-shot on every measure that compares with the recording: MCD 5.3 dB lower, F0 RMSE 3.7 Hz lower, slightly lower VDE.
- **The S8 encoder prefers zero-shot** (0.742 against 0.669) and gives it a lower EER than the recordings themselves. That is the conditioning effect described above, not better cloning. ECAPA ranks them the other way: adapted 0.530, zero-shot 0.137, recordings 0.763, with EERs of 1.25%, 32% and 0.62%. This reproduces S10's ECAPA results (0.530, 0.133, 0.762) through bundles and the full text-to-audio path.
- **Intelligibility holds**: Whisper's word error rate on the synthesis is 2.4–3.6%, against 1.9–3.1% on the recordings.
- **F0 RMSE is large** (about 3 semitones). librosa gives the same values on the same WAVs, so this is not a measuring fault. The errors are spread widely: on three LJSpeech sentences the middle half of the differences spans about 500 cents, and differences beyond 600 cents, mostly octave jumps, are 8–21 % of the frames. Most of it is intonation that differs from the reader's.
- These MCDs are higher than the S10 table's (33.2 adapted, 39.7 zero-shot). S10 compared the acoustic model's mel with the prepared features of the recording, synthesised from the prepared symbols. `skald eval` goes from the text through the vocoder and compares audio with audio, as a user hears it. Compare `skald eval` results only with each other.
- The RTF on VCTK is higher than `say`'s 0.10 on a long text, because the sentences are short (1.5 s on average) and each has a fixed cost.

## Validation

- `eval_scores_test`: on two harmonic glides with different timing, pitch range and level, MCD-DTW and F0 RMSE (Hz and cents) equal a librosa/numpy computation (`tools/ref/eval_ref.py`: `librosa.feature.melspectrogram`, `scipy.fft.dct`, `librosa.sequence.dtw`, `librosa.pyin`) within 1e-9. The path length, the voiced pairs and the VDE are exactly equal. A signal scored against itself gives zeros.
- `eval_speech_test` (`data_tests`): on LibriTTS-R speech, a recording against a copy slowed to 1.1 times its length, and two different speakers. MCD-DTW and the path equal the reference. F0 RMSE agrees within 1 % and VDE within 0.01, because pYIN's voicing on real speech agrees with librosa's on at least 98 % of frames, not all.
- The EER is `speaker.eer`, which equals the crossing of `sklearn.metrics.roc_curve` (`speaker_eer_test`). MCD-DTW and DTW alone are checked against scipy and librosa by `dtw_mcd_test`.
- `cli_tests` runs `eval` on a tiny cloned voice. It also scores the recordings against themselves with `--wavs`, where every MCD, F0 RMSE and VDE is zero.

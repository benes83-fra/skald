# Training guide

This guide trains skald's stock models from scratch: what to download, how the data root is laid out, which command trains what, how long each takes, and how the models fit together. Install and build skald first ([getting started](getting_started.md)).

The times below were measured on the development machine: an RTX 3060 Laptop GPU (6 GB) and a Ryzen 7 6800H with 31 GB of RAM. In total the stock models took about 5 days of GPU time, 4 of them for the vocoder. Every long command runs in sessions: `--hours N` stops it with a checkpoint, and running the same command again continues where it stopped.

## How the models fit together

skald speaks with four trained models, and a voice bundle packs them together with the pronunciation dictionary:

| Model | Trained on | Used for | File in the data root |
|---|---|---|---|
| G2P (text guide) | CMUdict | pronouncing words that are not in the dictionary | `runs/g2p/g2p.bin` |
| single-speaker acoustic model (FastSpeech 2; acoustic guide) | LJSpeech | the start of the multi-speaker model; a single-speaker voice | `runs/acoustic/pitch_fit/acoustic.bin` |
| vocoder (Vocos; vocoder guide) | LibriTTS-R train-clean-100 | mel spectrogram to audio, in every voice | `runs/vocoder/vocoder.bin` |
| speaker encoder (GE2E; speaker guide) | LibriTTS-R train-clean-100 + 360 | the speaker embeddings that condition the multi-speaker model | `runs/speaker/encoder_best.bin` |
| multi-speaker acoustic model | LibriTTS-R train-clean-100 + 360, with speaker embeddings | the base that every cloned voice is adapted from; zero-shot voices | `runs/acoustic_multi/acoustic.bin` |

The order follows from what each model needs:

```
CMUdict ──► 1 G2P ──┬──► 2 prepare LJSpeech ──► 3 acoustic model (LJSpeech) ──► fit pitch ──┐
                    │                                                                       │ --init
                    └──► 6 prepare LibriTTS-R 100+360 ──► spk-embed ──► 6 multi-speaker model ◄┘
                                                              ▲                    │
LibriTTS-R ──► 5 speaker features ──► 5 speaker encoder ─────┘                    ▼
LibriTTS-R ──► 4 vocoder ─────────────────────────────────────────────► clone / bundle / say / eval
```

Steps 3, 4 and 5 are independent of each other. On one GPU they run one after another; their sessions can be interleaved.

Every command finds these files at their default paths, so after training, `skald clone`, `skald bundle`, `skald say` and `skald eval` need no model options.

## Commands on Windows, macOS and Linux

The commands are the same on every system once `skald` is on your PATH.

**Windows** (PowerShell, from the repository root):

```powershell
$env:PATH = "$PWD\build;$env:PATH"
$env:SKALD_DATA = "C:\skald_data"         # if not set permanently (getting started)
```

**macOS and Linux**:

```sh
export PATH="$PWD/build:$PATH"
export SKALD_DATA=~/skald_data
```

Paths inside the data root are written `<data root>/...` below. Most commands need none, because their defaults point into the data root. Where a path is needed, the command is shown for both shells: PowerShell writes `"$env:SKALD_DATA\prepared\vctk"`, and sh writes `"$SKALD_DATA/prepared/vctk"`.

## Downloads

| What | Download | Packed | Unpacks to |
|---|---|---|---|
| CMU Pronouncing Dictionary (BSD-style) | [cmudict.dict](https://raw.githubusercontent.com/cmusphinx/cmudict/master/cmudict.dict) and [LICENSE](https://raw.githubusercontent.com/cmusphinx/cmudict/master/LICENSE); skald was tested with commit 74790861 | 3.6 MB | `cmudict/` |
| CMU ARCTIC prompts, for `skald record` | [cmuarctic.data](http://festvox.org/cmu_arctic/cmuarctic.data) | 77 KB | `cmu_arctic/` |
| LJSpeech 1.1 (public domain) | [LJSpeech-1.1.tar.bz2](https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2) | 2.7 GB | `LJSpeech-1.1/` |
| LibriTTS-R dev-clean, test-clean (CC BY 4.0) | [dev_clean.tar.gz](https://www.openslr.org/resources/141/dev_clean.tar.gz), [test_clean.tar.gz](https://www.openslr.org/resources/141/test_clean.tar.gz) | 1.4 + 1.3 GB | `LibriTTS_R/dev-clean/`, `LibriTTS_R/test-clean/` |
| LibriTTS-R train-clean-100, train-clean-360 (CC BY 4.0) | [train_clean_100.tar.gz](https://www.openslr.org/resources/141/train_clean_100.tar.gz), [train_clean_360.tar.gz](https://www.openslr.org/resources/141/train_clean_360.tar.gz) | 8.1 + 29 GB | `LibriTTS_R/train-clean-100/`, `LibriTTS_R/train-clean-360/` |
| VCTK 0.92 (CC BY 4.0), for cloning experiments and the benchmark | [DS_10283_3443.zip](https://datashare.ed.ac.uk/download/DS_10283_3443.zip), which holds `VCTK-Corpus-0.92.zip` | 11.7 GB | `VCTK-Corpus-0.92/` |

- **Needed:** CMUdict, LJSpeech, and the four LibriTTS-R subsets.
- **For `skald record` only:** CMU ARCTIC.
- **Needed only for experiments, the benchmark and `data_tests`:** VCTK. test-clean is the held-out set for the speaker encoder and zero-shot evaluation.

**Windows** (PowerShell; `curl.exe` and `tar` come with Windows 10 and 11, and this `tar` also unpacks `.bz2` and `.zip`):

```powershell
cd $env:SKALD_DATA
mkdir downloads, cmudict, cmu_arctic, VCTK-Corpus-0.92
curl.exe -L -o cmudict\cmudict.dict https://raw.githubusercontent.com/cmusphinx/cmudict/master/cmudict.dict
curl.exe -L -o cmudict\LICENSE https://raw.githubusercontent.com/cmusphinx/cmudict/master/LICENSE
curl.exe -L -o cmu_arctic\cmuarctic.data http://festvox.org/cmu_arctic/cmuarctic.data
curl.exe -L -o downloads\LJSpeech-1.1.tar.bz2 https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2
foreach ($s in "dev_clean", "test_clean", "train_clean_100", "train_clean_360") {
    curl.exe -L -o "downloads\$s.tar.gz" "https://www.openslr.org/resources/141/$s.tar.gz"
}
curl.exe -L -o downloads\DS_10283_3443.zip https://datashare.ed.ac.uk/download/DS_10283_3443.zip

tar -xf downloads\LJSpeech-1.1.tar.bz2                      # -> LJSpeech-1.1\
foreach ($s in "dev_clean", "test_clean", "train_clean_100", "train_clean_360") {
    tar -xf "downloads\$s.tar.gz"                             # -> LibriTTS_R\<subset>\
}
tar -xf downloads\DS_10283_3443.zip -C downloads            # -> downloads\VCTK-Corpus-0.92.zip
tar -xf downloads\VCTK-Corpus-0.92.zip -C VCTK-Corpus-0.92  # the zip has no top folder
```

**macOS and Linux**:

```sh
cd "$SKALD_DATA"
mkdir -p downloads cmudict cmu_arctic VCTK-Corpus-0.92
curl -L -o cmudict/cmudict.dict https://raw.githubusercontent.com/cmusphinx/cmudict/master/cmudict.dict
curl -L -o cmudict/LICENSE https://raw.githubusercontent.com/cmusphinx/cmudict/master/LICENSE
curl -L -o cmu_arctic/cmuarctic.data http://festvox.org/cmu_arctic/cmuarctic.data
curl -L -o downloads/LJSpeech-1.1.tar.bz2 https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2
for s in dev_clean test_clean train_clean_100 train_clean_360; do
    curl -L -o "downloads/$s.tar.gz" "https://www.openslr.org/resources/141/$s.tar.gz"
done
curl -L -o downloads/DS_10283_3443.zip https://datashare.ed.ac.uk/download/DS_10283_3443.zip

tar -xjf downloads/LJSpeech-1.1.tar.bz2                     # -> LJSpeech-1.1/
for s in dev_clean test_clean train_clean_100 train_clean_360; do
    tar -xzf "downloads/$s.tar.gz"                           # -> LibriTTS_R/<subset>/
done
unzip downloads/DS_10283_3443.zip -d downloads              # -> downloads/VCTK-Corpus-0.92.zip
unzip -q downloads/VCTK-Corpus-0.92.zip -d VCTK-Corpus-0.92 # the zip has no top folder
```

Once everything is unpacked, `downloads/` can be deleted (54 GB).

## The data root

After the downloads and all the steps below, the data root looks like this (sizes from the development machine):

```
<data root>/
├── downloads/                     archives, deletable after unpacking
├── cmudict/cmudict.dict           the dictionary (and LICENSE)
├── cmu_arctic/cmuarctic.data      prompts for skald record
├── LJSpeech-1.1/                  metadata.csv, wavs/                      3.6 GB
├── LibriTTS_R/
│   ├── dev-clean/                 <speaker>/<chapter>/<id>.wav             1.5 GB
│   ├── test-clean/                                                         1.5 GB
│   ├── train-clean-100/                                                    8.9 GB
│   └── train-clean-360/                                                    32 GB
├── VCTK-Corpus-0.92/              txt/, wav48_silence_trimmed/             12 GB
├── prepared/                      feature stores (skald prepare)
│   ├── ljspeech/                                                           3.1 GB
│   ├── libritts-r-train-clean-100+train-clean-360/   with speaker_embeddings.bin   32 GB
│   ├── libritts-r-test-clean/                        (optional)            1.1 GB
│   ├── vctk/                                         (optional)            5.4 GB
│   └── speaker/                   speaker-encoder feature caches (skald spk-prepare)
│       ├── train-clean-100/, train-clean-360/                              2.9 + 11 GB
│       └── dev-clean/, test-clean/                                         0.5 + 0.5 GB
└── runs/                          one folder per training run
    ├── g2p/g2p.bin
    ├── acoustic/acoustic.bin, checkpoint.bin, log.csv, pitch_fit/acoustic.bin
    ├── vocoder/vocoder.bin, checkpoint_gen.bin, checkpoint_disc.bin, log.csv
    ├── speaker/encoder_best.bin, checkpoint.bin, log.csv
    ├── acoustic_multi/acoustic.bin, checkpoint.bin, log.csv
    ├── adapt/<speaker>_<mode>/    adaptations (tts-adapt)
    ├── clone/<name>/              working folders of skald clone
    └── eval/<list>/               results of skald eval
```

In all about 125 GB: 60 GB of datasets, 56 GB of prepared features and caches, a few GB of runs. The archives add 54 GB until they are deleted.

## 1. The G2P model

```
skald g2p-train
```

- Trains a small transformer on CMUdict, 30,000 steps by default, into `runs/g2p/`.
- Took 70 minutes to 2.5 hours on the development machine, depending on what else used the GPU.
- It ends with the phoneme and word error rates on CMUdict's test words. The stock model reached a phoneme error rate (PER) of 7.0 % and a word error rate (WER) of 26.9 %; `skald g2p-eval --split test` prints them again.
- Every later step that turns text into phonemes uses it for words outside the dictionary.

## 2. Prepare LJSpeech

```
skald prepare ljspeech
```

- Writes the feature store `prepared/ljspeech/` (3.1 GB): per utterance, the log-mel spectrogram, pitch, energy and phoneme symbols ([data guide](data_guide.md)).
- Took 17 minutes for the 13,100 clips.
- An interrupted preparation resumes when run again.

## 3. The single-speaker acoustic model

```
skald tts-train --steps 50000 --hours 2      # repeat until it reaches step 50,000
skald tts-fit-pitch
```

- `tts-train` trains FastSpeech 2 on LJSpeech into `runs/acoustic/`, at about 0.5 s per step: 50,000 steps take about 7 hours, four 2-hour sessions.
- Every 5,000 steps it validates and saves `acoustic.bin`, with a sample WAV (Griffin-Lim) and an alignment picture.
- The stock model stopped at 50,000 steps, when the validation scores had levelled off. Without `--steps`, training runs up to 1,000,000; stop when `log.csv`'s validation columns stop improving.
- `tts-fit-pitch` (about 7 minutes) refits the pitch predictor, which overfits in long runs, and writes `runs/acoustic/pitch_fit/acoustic.bin`. That file is the single-speaker model and the start of step 6.
- To listen: `skald tts-say "Some text." -o test.wav` (Griffin-Lim until the vocoder exists, then add `--vocoder <data root>/runs/vocoder/vocoder.bin`).

## 4. The vocoder

```
skald voc-train --hours 2                    # repeat until it reaches step 300,000
```

- Trains Vocos as a GAN on the audio of LibriTTS-R train-clean-100, validated on dev-clean, into `runs/vocoder/`.
- The learning rate follows a cosine over `--steps` (default 300,000), so choose the length before the first session and give the same `--steps` every time.
- At batch 4 (the default, sized for 6 GB) a step takes 1.0–1.3 s, so 300,000 steps took about 50 two-hour sessions, roughly 4 days of GPU time.
- Every 5,000 steps it validates on dev-clean and writes `vocoder.bin` and sample WAVs.
- The validation scores improved slowly until the end of the 300,000 steps; the stock vocoder is the final one. Judge a vocoder by listening: the vocoder guide explains why its scores do not rank it against Griffin-Lim.

## 5. The speaker encoder

```
skald spk-prepare train-clean-100 train-clean-360 dev-clean test-clean
skald spk-train --steps 20000 --hours 4      # repeat until it reaches step 20,000
skald spk-eval                               # equal error rates on dev-clean and test-clean
```

- `spk-prepare` computes the encoder's features of the four subsets into caches under `prepared/speaker/`. A complete cache is reused.
- `spk-train` trains the encoder with augmentation (reverberation, noise, channel EQ) into `runs/speaker/`. About 1.7 s per step: the stock run of 16,717 steps took two 4-hour sessions.
- Every 5,000 steps it measures the equal error rate on dev-clean and keeps the best encoder as `encoder_best.bin`; the stock one is from step 15,000. The EER levels off at about 10 % after 5,000–10,000 steps. More steps do not help; more speakers would.
- `spk-eval` reported 13.6 % EER on test-clean for the stock encoder.

## 6. The multi-speaker acoustic model

The LibriTTS-R store gets one speaker embedding per utterance, then the model trains from the single-speaker model of step 3.

**Windows** (PowerShell):

```powershell
skald prepare libritts-r train-clean-100 train-clean-360
skald spk-embed "$env:SKALD_DATA\prepared\libritts-r-train-clean-100+train-clean-360"
skald tts-train --data "$env:SKALD_DATA\prepared\libritts-r-train-clean-100+train-clean-360" `
    --out "$env:SKALD_DATA\runs\acoustic_multi" `
    --init "$env:SKALD_DATA\runs\acoustic\pitch_fit\acoustic.bin" --steps 30000 --hours 2
```

**macOS and Linux**:

```sh
skald prepare libritts-r train-clean-100 train-clean-360
skald spk-embed "$SKALD_DATA/prepared/libritts-r-train-clean-100+train-clean-360"
skald tts-train --data "$SKALD_DATA/prepared/libritts-r-train-clean-100+train-clean-360" \
    --out "$SKALD_DATA/runs/acoustic_multi" \
    --init "$SKALD_DATA/runs/acoustic/pitch_fit/acoustic.bin" --steps 30000 --hours 2
```

- **Prepare** (2.9 hours): both subsets go into one 32 GB store of 149,683 utterances (243 hours).
- **spk-embed** reads the utterances' features from the caches of step 5, so it needs those caches and the encoder.
- **Train:** with `speaker_embeddings.bin` beside the data, `tts-train` builds a multi-speaker model, and `--init` copies the LJSpeech model's weights into it. Repeat the last command until step 30,000, about 0.7 s per step and three 2-hour sessions. The stock model stopped there: the validation mel had levelled off after 25,000 steps.
- **To try zero-shot:** `skald tts-say --model <data root>/runs/acoustic_multi/acoustic.bin --vocoder <data root>/runs/vocoder/vocoder.bin --voice clip.wav "Some text." -o test.wav`.
- **Optional evaluation** on 36 unseen speakers: `skald prepare libritts-r test-clean`, then `skald tts-zero-shot` (acoustic guide).

## 7. Using the models

All defaults now point at the trained files:

```
skald record my_voice                          # about 10 minutes of prompts
skald clone my_voice -o me.skald               # adapt the multi-speaker model, about 10 minutes on the GPU
skald say --voice me.skald "Some text." -o out.wav
skald eval benchmarks/vctk.tsv --voice p225=p225.skald    # with a VCTK voice (end-to-end example)
```

- `clone` runs prepare, spk-embed and `tts-adapt` on your recordings, then bundles the adapted model with the vocoder, the G2P model and the dictionary ([voice guide](voice_guide.md)).
- The [end-to-end example](example_vctk.md) does the same for a VCTK speaker and evaluates the result.
- **VCTK experiments** need the VCTK store and its embeddings. VCTK is not in the speaker caches, so the embeddings are computed from the audio:

  Windows (PowerShell):

  ```powershell
  skald prepare vctk
  skald spk-embed "$env:SKALD_DATA\prepared\vctk" --no-cache --audio "$env:SKALD_DATA\VCTK-Corpus-0.92"
  ```

  macOS and Linux:

  ```sh
  skald prepare vctk
  skald spk-embed "$SKALD_DATA/prepared/vctk" --no-cache --audio "$SKALD_DATA/VCTK-Corpus-0.92"
  ```

  `prepare vctk` took 31 minutes for the 44,283 utterances.

## Running long jobs

- **Sessions:** every training command writes a checkpoint at least every 1,000 steps and when `--hours` runs out. A run continues exactly where it stopped, and a resumed run gives the same result as an uninterrupted one. Stopping with Ctrl+C loses at most the steps since the last checkpoint.
- **Keep the options:** give a run the same options in every session. `--steps` sets the vocoder's schedule, and `spk-train --no-augment` is not stored in the checkpoint.
- **Watch `log.csv`** in the run folder: one row per logged step, with the validation scores every 5,000 steps.
- **Other GPU users** (games, other training) slow a step down by up to 2×. They do not change the result.
- **Start over** with `--fresh`, or by using a new `--out` folder.
- **Without a GPU** add nothing: training falls back to the CPU on its own, but it is 12–23 times slower. `--cpu` forces the CPU.

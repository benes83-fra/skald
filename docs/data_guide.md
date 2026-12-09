# Data guide

`skald/data` turns speech datasets into what the models train on:

```
audio files + transcripts ─► list ─► prepare (symbols, 24 kHz, trim, log-mel, F0, energy) ─► feature store
feature store ─► split (by utterance or speaker) ─► epoch plan (length buckets) ─► padded batches with masks
```

```odin
import data "../skald/data"
```

## Datasets

All datasets sit under the data root: the folder named by `SKALD_DATA`, or `data/` in the working directory. The README lists downloads, sizes and licences. A lister reads a dataset's layout into a `Source_List` (id, speaker, audio path, transcript per utterance, sorted by id):

| Lister | Layout | Speaker | Transcript |
|---|---|---|---|
| `list_ljspeech(dir)` | `metadata.csv`, `wavs/<id>.wav` | `LJ` | third column of `metadata.csv` (numbers and money written out), else the second |
| `list_vctk(dir, mic)` | `wav48_silence_trimmed/<spk>/<id>_mic1.flac`, `txt/<spk>/<id>.txt` | folder | `.txt`; utterances without one are left out |
| `list_libritts_r(dir)` | `<spk>/<chapter>/<id>.wav` with `<id>.normalized.txt` | first folder | `.normalized.txt` |
| `list_user_recordings(dir, speaker)` | `.wav`, `.flac` or `.mp3` files with a `.txt` of the same name | as given | `.txt` |

`ljspeech_dir`, `vctk_dir`, `libritts_r_dir(subset)` and `prepared_dir(name)` give the standard folders under the root.

On Windows the LibriTTS-R and VCTK listers read folders through `FindFirstFileW` (`dir_windows.odin`): `core:os` opens every entry, which over VCTK's 88,000 audio files takes over 25 minutes instead of seconds.

**Prompts for recording.** `read_prompts(path)` reads the sentences of the recording mode (`skald record`) into a `Prompt_List` of ids and texts. A file is either Festival lines, `( arctic_a0001 "Author of the danger trail, Philip Steels, etc." )` as in the CMU ARCTIC list, or one sentence per line, which get the ids `prompt_0001`, `prompt_0002`, and so on. `arctic_prompts_path()` gives `<root>/cmu_arctic/cmuarctic.data`. Each take is saved as `<id>.wav` with `<id>.txt`, the layout `list_user_recordings` reads.

## Preparing

```odin
fe := text.Frontend{lexicon = &lex, g2p = &g2p}   // see the text guide
report, ok := data.prepare_ljspeech(out_dir, fe)  // or prepare(&list, out_dir, fe, cfg)
```

or from the command line:

```
skald prepare ljspeech                    # into <root>/prepared/ljspeech
skald prepare libritts-r train-clean-100  # into <root>/prepared/libritts-r-train-clean-100
skald prepare vctk [--mic mic2]
skald prepare user <folder> <speaker>
skald dataset-info <root>/prepared/ljspeech
```

For each utterance:

1. **Text.** The transcript goes through the text front end: normalised, each word's first CMUdict pronunciation, symbol ids with word boundaries and punctuation. Words outside CMUdict are collected over the whole dataset first and pronounced by the G2P model in alphabetical batches; without a model, utterances with such words are left out.
2. **Audio.** Read (WAV, FLAC or MP3), averaged to mono, resampled to 24 kHz, and trimmed: leading and trailing audio more than 40 dB below the loudest frame goes (frames of 1024 samples every 256). Less than 1024 samples left (one FFT window) means the utterance is left out.
3. **Features** (`FEATURES_24K`), all on the same frames (hop 256, about 94 per second):
   - log-mel: `dsp.log_mel_spectrogram` with `MEL_24K` (n_fft 1024, 100 Slaney bands, magnitude, natural log floored at 1e-5);
   - F0: `dsp.pyin` with `F0_24K` (65–800 Hz), 0 on unvoiced frames;
   - energy: `dsp.frame_energy`, the L2 norm of the frame's magnitude spectrum.
   
   They are stored as float32: each value is the float32 rounding of the S2 function's float64 result.

The audio work runs on one thread per core (`Prepare_Config.threads`). Pitch tracking dominates: one thread prepares about 16 times faster than real time, a laptop CPU with 8 cores (16 threads) about 80 times, so LJSpeech's 24 hours take about 17 minutes (3.1 GB of features).

Utterances are prepared in shards of 256 (`shard_size`), each written to a temporary file and renamed when complete. A preparation started again in the same folder keeps every complete shard whose settings and utterances match and computes the rest, so an interrupted run resumes and ends with the same files as an uninterrupted one. A folder prepared with other settings is refused; `fresh` (`--fresh`) removes it first. `limit` prepares only the first utterances by id.

## The feature store

A prepared folder holds `shard_NNNNN.bin` files and, written last, `manifest.tsv`:

- The manifest starts with `# ` and the feature settings line, then the column names, then one row per utterance: shard, id, speaker, status, frames, symbols, record offset, trimmed range and length (samples at 24 kHz), voiced frames, sums of F0 and F0² over voiced frames and of energy and energy² over all frames, audio path (relative to the dataset folder), normalised text.
- Status `ok` marks a prepared utterance. `audio` means unreadable or too short, `text` a word without a pronunciation; such rows have no features.
- A shard holds the magic `SKALDSH1`, a header (the settings line and its rows), then per prepared utterance the mel (`frames × n_mels`), F0 and energy as little-endian float32 and the symbol ids as bytes.

```odin
ds, ok := data.dataset_open(dir)      // reads the manifest, opens the shards
defer data.dataset_close(&ds)
f, fok := data.read_features(&ds, i, allocator)   // i indexes ds.utterances (the ok rows)
defer data.features_destroy(&f)
```

`ds.speakers` lists the speakers sorted; each utterance has its `speaker_index`. `read_features` may be called from several threads at once. `dataset_hours` sums the trimmed audio.

## Splits, batches and statistics

`dataset_split(&ds, mode, val_percent)` splits the prepared utterances into training and validation index lists:

- `.By_Utterance` sends an utterance to validation when the FNV-1a hash of its id, modulo 10,000, is below `val_percent × 100`.
- `.By_Speaker` hashes the speaker name instead, so a speaker's utterances all land on one side (for the speaker encoder and zero-shot tests).

The split depends only on the names.

`epoch_batches(&ds, indices, cfg, epoch)` plans one epoch (`Batch_Config`, defaults in `BATCH_DEFAULT`):

1. Drop the utterances outside `min_frames`–`max_utt_frames`.
2. Shuffle with a seeded SplitMix64 generator (seed and epoch).
3. Cut the shuffled list into windows of `max_size × bucket` utterances and sort each window by length.
4. Cut each window into batches greedily: a batch may hold at most `max_size` utterances, and its size times its longest utterance may not exceed `max_frames`.
5. Shuffle the batches.

Every kept utterance appears once per epoch, and the same seed and epoch give the same plan.

`batch_load(&ds, data.batch_indices(plan, b))` reads a batch padded to its longest utterance:

- `mel` is `[size, frames, n_mels]`; `f0`, `energy` and `frame_mask` are `[size, frames]`; `symbols` (int32) and `symbol_mask` are `[size, n_symbols]`.
- Masks are 1 on real frames and symbols, 0 on padding. Padded values are 0 (`SYMBOL_PAD` for symbols).
- The lengths, speaker indices and utterance indices come along.

`dataset_stats(&ds, indices, speaker)` gives the mean and standard deviation of F0 (voiced frames) and energy from the manifest sums, over all utterances or one speaker. The pitch and energy predictors use them to normalise their targets.

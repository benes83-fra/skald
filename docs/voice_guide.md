# Voice guide

A voice is one file, a voice bundle (`.skald`). It holds everything `skald say` needs to speak in that voice: the acoustic model, the vocoder, the G2P model, the pronunciation dictionary, the speaker's embedding and a description. This guide covers making a voice (`clone`, `bundle`), speaking with it (`say`), and the bundle format (`skald/infer`).

## Cloning your voice

```
skald record my_voice                  # read prompts aloud into my_voice/
skald clone my_voice -o me.skald       # about 10 minutes on a GPU
skald say --voice me.skald "Some text." -o out.wav
```

`skald record` (see the [audio guide](audio_guide.md)) writes one take per prompt, `<id>.wav` with `<id>.txt` beside it, and checks each take. Imported recordings work too: any `.wav`, `.flac` or `.mp3` file with a `.txt` transcript beside it. `skald record --check DIR` checks a folder. About 10 minutes of speech is the amount the adaptation was tuned and measured on ([acoustic guide](acoustic_guide.md#cloning-a-voice-by-adaptation)).

`skald clone DIR` runs four steps. Each one is also a command of its own:

1. **Prepare** the recordings (`prepare user DIR NAME`) into `<work>/prepared`.
2. **Speaker embeddings** of every recording (`spk-embed --no-cache --audio DIR`).
3. **Adapt** the multi-speaker model (`tts-adapt`), mode `decoder` by default. No sentences are held out for testing: 10 recordings (`--dev`) choose the best step, and all the others train (`--minutes all`).
4. **Bundle** the adapted model with the stock vocoder, G2P model and dictionary. The speaker section gets the mean embedding of all the recordings, scaled to length 1.

**A real run:** 200 VCTK recordings of speaker p227, laid out as a recording folder (12.3 minutes). `clone` took 9 min 14 s on the GPU. Preparation took 10 s, the speaker embeddings a few seconds, and 1,000 adaptation steps 0.53 s each; the best dev point was at step 500. Eight sentences that `clone` never saw were spoken with the bundle and scored with ECAPA against a 60-s enrolment of other p227 recordings: 0.465, against 0.039 for a zero-shot bundle of the same speaker and 0.801 for the real recordings. This matches the adaptation benchmark in the acoustic guide.

The working folder (`--work`, default `<data root>/runs/clone/NAME`) keeps the prepared data and the adapted model. The voice's name (`--name`) defaults to the folder's name and may use letters, digits, `-` and `_`. Adaptation runs on the GPU when there is one; `--cpu` takes about ten times as long. `--model`, `--vocoder`, `--g2p` and `--lexicon` replace the stock models, and `--precision f64` keeps the weights exactly as trained (see below).

## Other voices

`skald bundle` packs model files into a bundle:

```
skald bundle --voice a.wav,b.wav -o someone.skald                  # zero-shot
skald bundle --model <data root>/runs/adapt/p225_decoder/acoustic.bin -o p225.skald   # adapted
skald bundle --model <data root>/runs/acoustic/acoustic.bin -o lj.skald                # single-speaker
```

- A **multi-speaker model** needs `--voice`: recordings of the speaker (any length, ideally 10 s or more). Their mean speaker embedding, scaled to length 1, goes into the speaker section, and the model speaks zero-shot in that voice. This is much less like the speaker than an adapted voice: on the VCTK benchmark, ECAPA similarity 0.13 against 0.53.
- An **adapted model** (`tts-adapt`, `clone`) speaks in its own voice; `--voice` is optional and only stores the embedding.
- A **single-speaker model** speaks in its speaker's voice and takes no `--voice`.

`--licence TEXT` adds a licence line (repeatable). Without any, the bundle gets lines that describe what the stock models were trained on:
- LibriTTS-R (CC BY 4.0) for the acoustic model and the vocoder;
- LJSpeech (public domain) for the single-speaker model the acoustic model started from;
- CMUdict (BSD 2-clause) for the G2P model and the dictionary.

`clone` adds a line for the voice's recordings. `skald bundle-info FILE` verifies the checksum and prints the description and the section sizes.

## Speaking

```
skald say --voice me.skald "Hello. How are you today?" -o out.wav
skald say --voice me.skald --text story.txt -o story.wav --gpu
```

- `--text FILE` reads the text from a file, after any text on the command line.
- `--pace X` > 1 speaks slower.
- `--gpu` runs on the GPU when there is one; the default is the CPU.

The output is a 24 kHz 16-bit mono WAV, scaled to a peak of -1 dBFS. `say` prints the audio length, the number of sentences and the real-time factor: synthesis time over audio length, front end included, bundle loading excluded.

`speak(&voice, text, pace)` (`skald/infer`) is the library form:
1. The text becomes symbols with the voice's own dictionary, then its G2P model for other words (the [text guide](text_guide.md)).
2. The symbols are split into sentences after each `.`, `?` or `!`. A sentence longer than 200 symbols (`MAX_SENTENCE_SYMBOLS`, about 1,000–1,500 frames) is split after its last `,`, `;` or `:` within the limit, else at its last word boundary, else cut. Splitting the symbols, not the text, means the normaliser has already expanded abbreviations, so "Dr. Smith" stays one sentence.
3. Each part runs through the acoustic model and the vocoder on its own, so memory does not grow with the length of the text.
4. The parts are joined with 0.3 s of silence after a sentence and 0.1 s after a phrase split.

A multi-speaker model that is not adapted speaks with the bundle's speaker embedding.

**Speed** (the adapted p225 voice, f32 bundle; a 7-sentence text giving 28.6 s of speech):

| | Synthesis | Real-time factor |
|---|---|---|
| CPU (AMD Ryzen 7 6800H, 16 threads) | 2.93 s | 0.102 |
| GPU (RTX 3060 Laptop, Vulkan) | 0.27 s | 0.010 |

Loading a 227 MB bundle takes about 0.9 s, the checksum included. The GPU speech matches the CPU speech to 1.5e-4 at most (RMS difference 4e-6, signal RMS 0.07).

## Precision

`--precision f32` (the default) stores every weight rounded to f32. A voice with the stock models is then 227 MB instead of 450 MB. After loading, the weights are used as f64 values, so the rounding is the only difference from the trained model. On the sentence measured, f32 and f64 bundles give the same 16-bit WAV. The GPU computes in f32 anyway.

| Section | f32 | f64 |
|---|---|---|
| acoustic model (36.7M parameters, the aligner included) | 146.9 MB | 293.7 MB |
| vocoder (13.5M) | 54.1 MB | 108.3 MB |
| G2P model (5.6M) | 22.3 MB | 44.6 MB |
| dictionary | 3.6 MB | 3.6 MB |

## The bundle format

One file, little-endian:

```
"skald-voice\n"                  magic, 12 bytes
u32 version                      1
u32 section count
per section: u32 name length, name, u64 payload length, payload
32 bytes                         SHA-256 of everything before it
```

| Section | Payload |
|---|---|
| `info` | text, one `key=value` per line: `name`, `voice` (adapted, zero-shot or single-speaker), `created`, `skald` (the version), `precision`, `licence` (repeatable), and per command `reference_seconds`, `adaptation`, `recorded_seconds` |
| `acoustic` | a model: u32 length and the model file's metadata line (`acoustic_metadata`), u32 bytes per value (4 or 8), u32 tensor count, then per tensor u32 rows, u32 cols and the values, in `acoustic_parameters` order |
| `vocoder` | a model as above (`generator_metadata`, `generator_parameters`) |
| `g2p` | a model as above (`g2p_metadata`, `g2p_parameters`) |
| `lexicon` | the dictionary as CMUdict text |
| `speaker` | u32 dimension and the speaker embedding as f64; required for a multi-speaker model that is not adapted |

The models share one precision. A section with another name is a later version's, for example a consent record; it is kept unread, and saving the voice again writes it back unchanged.

- `voice_assemble(parts)` builds a voice from model files. With f32 precision it rounds the weights at once, so the voice speaks as it will after saving.
- `voice_save(&v, path)` writes through a temporary file and a rename.
- `voice_load(path)` reads the whole file and checks, in this order: the magic, the version, the checksum, the sections, that each model matches its metadata, and that the models fit together (the vocoder takes the acoustic model's mel bands; the speaker embedding has the model's length).
- `bundle_summary(path)` checks a bundle without building the models.
- Every failure has its reason (`Bundle_Error`, with a message in `BUNDLE_ERROR_TEXT`). A damaged file fails the checksum.

## Validation

| Checked | Against | Result |
|---|---|---|
| Saving a loaded bundle (tiny voice, f32 and f64, with an unknown section) | the bundle it was loaded from | byte-identical |
| Weights in a bundle (tiny voice, and the real adapted p225 voice) | the model files: equal (f64) or rounded to f32 by numpy (`tools/ref/bundle_ref.py`) | equal; 0 of 56M weights differ |
| Format and checksum of real bundles (adapted f32 and f64, zero-shot f32) | `tools/ref/bundle_ref.py`, a reader written from the format description, with hashlib's SHA-256 | all checks pass, metadata and dictionary equal the files, the speaker embedding has length 1 |
| Damaged and inconsistent bundles | the expected reason | flipped bytes and truncation fail the checksum; foreign, newer and malformed files, a missing or wrong speaker embedding, mismatched models and a non-CMUdict dictionary are refused |
| `speak` (tiny voice, two sentences) | the front end, acoustic model and vocoder run by hand per sentence | identical samples |
| `say` from the f64 p225 bundle; from the zero-shot p227 bundle | `tts-say` with the model files; `tts-say --voice` with the same recordings | identical 16-bit WAVs |
| `speak` on the GPU (tiny voice; real p225 voice, 28.6 s) | the CPU | within 1e-4 of the peak, no CPU fallback; real voice within 1.5e-4 |
| The command-line flows (`cli_tests`) | exit codes and outputs on tiny models and generated recordings | record --check, prepare, train, clone, bundle-info, say, zero-shot bundle and say pass; damaged and incomplete input fails |

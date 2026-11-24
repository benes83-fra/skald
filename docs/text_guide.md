# Text guide

`skald/text` turns English text into the symbols the acoustic model reads:

```
text ─► normalize ─► words and punctuation ─► CMUdict lookup ─► G2P model for the rest ─► symbol ids
```

```odin
import text "../skald/text"
```

## From text to symbols

```odin
lex, ok := text.load_cmudict(path)           // path: data.cmudict_path()
defer text.lexicon_destroy(&lex)
g2p, _, g2p_ok := text.g2p_load(model_path)  // optional; see below
defer if g2p_ok {text.g2p_model_free(&g2p)}

fe := text.Frontend{lexicon = &lex, g2p = &g2p if g2p_ok else nil}
r, ok2 := text.text_to_symbols(fe, "Dr. Smith paid $5.50 on March 3rd, 2021.")
defer text.front_result_destroy(&r)
// r.text:    "doctor smith paid five dollars fifty cents on march third , twenty twenty one ."
// r.symbols: D AA1 K T ER0 | S M IH1 TH | P EY1 D | ... T W EH1 N T IY0 | W AH1 N .
// r.tokens:  per word its phonemes and whether they came from the lexicon or the G2P model
```

Each word gets its first dictionary pronunciation. Words the dictionary lacks go through the G2P model in one batch; without a model, `text_to_symbols` returns `ok = false`. `symbols_to_string` prints symbols as above, with `|` for a word boundary.

The same from the command line: `skald phonemize "some text"` (it marks the words the G2P model pronounced).

## Symbols

| Ids | Symbols |
|---|---|
| 0 | padding |
| 1 | word boundary, between two words |
| 2–7 | punctuation `,` `.` `?` `!` `;` `:`; a mark takes the place of the word boundary after its word |
| 8–76 | the 69 ARPAbet phonemes with stress: each of the 15 vowels with stress 0, 1 or 2 (`AA0` … `UW2`), then the 24 consonants |

`ARPABET_SYMBOLS` lists the phonemes in id order (ARPAbet id = symbol id − 8). `arpabet_id`, `arpabet_is_vowel`, `arpabet_base` (the phoneme without stress) and `symbol_name` convert between them.

## Normalisation

`normalize(text)` returns lowercase words and punctuation marks separated by single spaces:

| Input | Output |
|---|---|
| numbers: `42`, `12,345`, `3.14`, `-5`, `10-20` | `forty two`, `twelve thousand three hundred forty five`, `three point one four`, `minus five`, `ten to twenty` |
| years and decades: `1984`, `1905`, `2005`, `2021`, `1990s` | `nineteen eighty four`, `nineteen oh five`, `two thousand five`, `twenty twenty one`, `nineteen nineties` |
| ordinals: `1st`, `22nd`, `100th` | `first`, `twenty second`, `one hundredth` |
| dates and times: `March 3rd, 2021`, `3/14/2021`, `10:05 pm`, `7:00` | `march third , twenty twenty one`, `march fourteenth twenty twenty one`, `ten oh five p m`, `seven o'clock` |
| currency and percent: `$5.50`, `$0.99`, `$2.5 million`, `€20`, `£3.50`, `50%` | `five dollars fifty cents`, `ninety nine cents`, `two point five million dollars`, `twenty euros`, `three pounds fifty pence`, `fifty percent` |
| units after numbers: `5 km`, `1 kg`, `60 mph` | `five kilometers`, `one kilogram`, `sixty miles per hour` |
| abbreviations: `Dr.`, `Mrs.`, `St.`, `vs.`, `etc.`, `e.g.`, `No. 5`, `#1` | `doctor`, `missus`, `saint`, `versus`, `et cetera`, `for example`, `number five`, `number one` |
| initialisms and symbols: `U.S.`, `&`, `+`, `MP3` | `u s`, `and`, `plus`, `mp three` |

Four-digit numbers from 1100 to 2099 without a comma are read as years. A period after an abbreviation or initialism does not count as a full stop. Hyphenated words are split into words; typographic quotes, dashes and ellipses are mapped to ASCII; other symbols are dropped. The test table in `tests/text_test.odin` lists every case the normaliser is checked on.

## The pronouncing dictionary

`load_cmudict(path)` reads `cmudict.dict` from [cmusphinx/cmudict](https://github.com/cmusphinx/cmudict) (BSD-style licence, in the same folder as the file): 126,052 words with 135,166 pronunciations. Alternatives (`word(2)`) stay in file order; comments after `#` are ignored; words are lowercased. `lexicon_lookup(&lex, word)` returns the first pronunciation; `lexicon_entry` and `lexicon_pron` give all of them. `parse_cmudict` reads the same format from a string.

## The G2P model

A transformer encoder-decoder over letters and stressed phonemes, built from wotan layers (`G2P_DEFAULT`): 3 encoder and 3 decoder layers of width 256, 4 heads, feed-forward width 1024, dropout 0.1; 5.57 million parameters. The blocks are post-LayerNorm like wotan's transformer layers; the encoder and the cross-attention ignore padded letters, and the training loss counts only the real target symbols. `g2p_predict(&m, words)` decodes greedily, a batch of words at a time, on the CPU or the GPU.

**Training.** `skald g2p-train` trains on CMUdict (`g2p_train` in the library):

- The dictionary is split by word, with a fixed hash: 93 % train, 2 % dev, 5 % test (`g2p_split_of`). All pronunciations of a word stay in one split.
- Adam with a learning rate that warms up over 2,000 steps to 5e-4 and follows a cosine down to 1e-5; gradients clipped to norm 1; batches of 256 pronunciations; 30,000 steps (61 epochs).
- Every 2,000 steps the run evaluates 1,000 dev words, logs to `log.csv` and writes `checkpoint.bin` (model and Adam state). A run started again in the same folder resumes from the checkpoint and repeats the uninterrupted run exactly: the batches of each epoch come from a seeded shuffle and the random generator is reseeded every step.
- The command uses the GPU when one is available, with counter-based dropout masks (`t.set_dropout_masks(.Counter)`, computed on the GPU). On an RTX 3060 Laptop GPU a step takes about 0.14 s, so the full run takes about 70 minutes.
- The run folder defaults to `<data root>/runs/g2p`; at the end it holds `g2p.bin` (the model) and the run reports the test scores. The default run reaches a test PER of 7.0 % and WER of 26.9 % (5.5 % and 22.8 % without stress).

**Scores.** `g2p_evaluate` decodes the words of a split and compares each with the closest of its dictionary pronunciations: PER is the summed phoneme edit distance divided by the summed reference length, WER the share of words that match no pronunciation exactly; both are also reported without stress. `skald g2p-eval [--split test|dev]` prints them.

**Files.** `g2p_save(&m, path, opt, step)` writes a wotan parameter file (`nn.save_parameters`) through a temporary file and a rename; the configuration and step are stored as metadata, so `g2p_load(path)` rebuilds the model before loading the weights.

# Safety guide

skald makes speech in a person's voice from about ten minutes of their recordings, and a weaker likeness from a few seconds. That is useful for the person whose voice it is: a personal voice for reading, accessibility or one's own projects. It is also what impersonation, fraud and fabricated recordings need. This guide states what skald does about that today, what it leaves to you, and what is planned.

## What skald does not do yet

The safeguards that SPEC.md plans as work package S11 are **not built**. The first release ships without them (SPEC decision 5, changed on 2026-12-11).

- **No consent check.** `skald clone` and `skald bundle` clone any recordings you give them. They do not check that the speaker agreed, or that the speaker is the person running the command.
- **No watermark.** Synthesised audio carries no hidden mark. No `skald detect` command exists that could tell skald's output from a recording.
- **No synthetic-speech tag.** The WAV files that `say` writes have no metadata saying they are synthetic.

Anyone with the source can remove a safeguard from an open-source tool, so S11 would raise the bar for casual misuse rather than prevent determined misuse.

## What skald records

- **Each bundle has a description** (`skald bundle-info FILE`): the voice's name, whether it is adapted, zero-shot or single-speaker, the date, the skald version and the licence lines. `clone` adds a line for the voice's recordings. These fields are plain text and can be edited by anyone who rebuilds the bundle, so they are a label, not proof.
- **The SHA-256 checksum** of a bundle only detects damage. It says nothing about where the bundle came from.

## Your responsibilities

- **Clone only voices you have the right to clone:** your own, or that of someone who has given informed consent to that specific use. Keep a record of the consent. A recording of the speaker stating it, made in the same session as the training recordings, is what S11 plans to require.
- **Do not present synthetic speech as a real recording.** Say that it is synthetic wherever someone could take it for the person speaking.
- **Laws apply.** Many places restrict using a person's voice without permission, impersonation, fraud and undisclosed synthetic media. They apply to what you do with skald's output.
- **Respect the data licences:**
  - LibriTTS-R and VCTK are CC BY 4.0 and require attribution when you share models trained on them; bundles carry those lines by default.
  - LJSpeech is public domain.
  - CMUdict has a BSD-style licence.
- **VCTK and LibriTTS-R voices are real people's voices.** They were recorded for speech research, which is not the same as agreeing to be imitated. Use their cloned voices for research and evaluation, not to put words in their mouths in public.

## The plan (S11)

SPEC.md's S11 describes the safeguards, to be built later:

- **Consent.** Cloning would need a consent recording in which the speaker reads a generated statement with a random phrase. skald would check that the phrase was spoken, and that the consent clip's speaker embedding matches the training recordings. The consent clip would be stored in the voice bundle; bundles without a valid consent record could not synthesise. The bundle format already keeps unknown sections, which leaves room for this record.
- **Watermark.** An inaudible spread-spectrum watermark in every synthesised waveform, keyed per installation. A `skald detect` command would find it after resampling, MP3 coding, gain changes and added noise, with at least 99 % detection and at most 0.1 % false alarms.
- **Metadata.** WAVs that `say` writes would carry an `INFO` tag marking them as synthetic.

Until S11 is done, these protections depend on the people using skald.

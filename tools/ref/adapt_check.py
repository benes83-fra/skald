"""Independent scores for a `skald tts-adapt-eval` folder (development only).

skald scores the adaptation benchmark with its own S8 speaker encoder, which
the acoustic model is conditioned on. This script scores the same WAVs with
two models skald never trained with, per system (zero-shot, the adapted
modes, and the recordings as the ceiling):

- speaker similarity with SpeechBrain's ECAPA-TDNN (VoxCeleb): every held-out
  sentence against every speaker's enrolment clip (`<speaker>_enrol.wav`, up
  to 60 s of the speaker's adaptation recordings); same speaker against other
  speakers, with the EER over all those pairs.
- intelligibility with Whisper: the word error rate against the dataset's
  transcripts (the `text` column of sentences.tsv), both sides through
  Whisper's English text normaliser.

Audio is resampled to 16 kHz (scipy.signal.resample_poly) for both models.
Writes `dev_check.tsv` (one row per WAV) and `dev_summary.txt` into the
folder and prints the summary.

Needs plain `python` with speechbrain 1.0 and openai-whisper (torch 2.1), and
the ECAPA files in ~/.cache/speechbrain/spkrec-ecapa-voxceleb (see
zero_shot_check.py and docs/acoustic_guide.md). From the repository root:

    python tools/ref/adapt_check.py <data root>/runs/adapt/eval [--whisper small]
"""

import argparse
import os

import numpy as np
import scipy.signal
import soundfile as sf
import torch


def load16k(path):
    x, rate = sf.read(path, dtype="float64")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if rate != 16000:
        g = np.gcd(rate, 16000)
        x = scipy.signal.resample_poly(x, 16000 // g, rate // g)
    return x.astype(np.float32)


def eer(target, nontarget):
    scores = np.concatenate([target, nontarget])
    labels = np.concatenate([np.ones(len(target)), np.zeros(len(nontarget))])
    order = np.argsort(-scores, kind="stable")
    labels = labels[order]
    fa = np.cumsum(1 - labels) / len(nontarget)
    fr = 1 - np.cumsum(labels) / len(target)
    k = np.argmin(np.abs(fa - fr))
    return 100 * (fa[k] + fr[k]) / 2


def word_errors(ref, hyp):
    r, h = ref.split(), hyp.split()
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)], len(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--whisper", default="small")
    args = ap.parse_args()

    cache = os.path.join(os.path.expanduser("~"), ".cache")
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy
    import whisper
    from whisper.normalizers import EnglishTextNormalizer

    ecapa_dir = os.path.join(cache, "speechbrain", "spkrec-ecapa-voxceleb")
    ecapa = EncoderClassifier.from_hparams(
        source=ecapa_dir,
        savedir=ecapa_dir,
        overrides={"pretrained_path": ecapa_dir},
        local_strategy=LocalStrategy.COPY,
        run_opts={"device": "cpu"},
    )
    asr = whisper.load_model(args.whisper, device="cpu", download_root=os.path.join(cache, "whisper"))
    norm = EnglishTextNormalizer()

    def embed(x):
        with torch.no_grad():
            e = ecapa.encode_batch(torch.from_numpy(x)[None]).squeeze().numpy().astype(np.float64)
        return e / np.linalg.norm(e)

    rows = []
    with open(os.path.join(args.folder, "sentences.tsv"), encoding="utf-8") as f:
        next(f)
        for line in f:
            speaker, uid, system, _, _, text = line.rstrip("\n").split("\t", 5)
            rows.append((speaker, uid, system, text))
    speakers = list(dict.fromkeys(r[0] for r in rows))
    systems = list(dict.fromkeys(r[2] for r in rows))
    R = np.stack([embed(load16k(os.path.join(args.folder, f"{s}_enrol.wav"))) for s in speakers])

    same = {y: [] for y in systems}
    other = {y: [] for y in systems}
    per_speaker = {(y, s): [] for y in systems for s in speakers}
    errors = {y: [0, 0] for y in systems}
    out = ["speaker\tid\tsystem\tecapa\twer\ttext\theard"]
    for n, (speaker, uid, system, text) in enumerate(rows):
        x = load16k(os.path.join(args.folder, system, uid + ".wav"))
        c = R @ embed(x)
        own = speakers.index(speaker)
        same[system].append(c[own])
        other[system].extend(np.delete(c, own))
        per_speaker[(system, speaker)].append(c[own])
        ref = norm(text)
        heard = norm(asr.transcribe(x, language="en", fp16=False, temperature=0.0)["text"])
        e, w = word_errors(ref, heard)
        errors[system][0] += e
        errors[system][1] += w
        out.append(f"{speaker}\t{uid}\t{system}\t{c[own]:.4f}\t{100 * e / max(w, 1):.1f}\t{ref}\t{heard}")
        print(f"{n + 1}/{len(rows)} {system} {uid}: ECAPA {c[own]:.3f}, WER {100 * e / max(w, 1):.0f} %", flush=True)

    lines = [
        f"{args.folder}: {len(speakers)} speakers, {len(rows) // len(systems)} sentences each system",
        "speaker similarity to the speaker's enrolment clip (ECAPA-TDNN cosine), word error rate (Whisper " + args.whisper + "):",
        f"  {'system':<11} same    other   EER      WER",
    ]
    for y in systems:
        tail = "  (the ceiling; Whisper's own error)" if y == "real" else ""
        lines.append(f"  {y:<11} {np.mean(same[y]):.4f}  {np.mean(other[y]):.4f}  {eer(np.array(same[y]), np.array(other[y])):5.2f} %  {100 * errors[y][0] / errors[y][1]:5.2f} %{tail}")
    lines.append("per speaker, same-speaker ECAPA cosine:")
    lines.append(f"  {'speaker':<8}" + "".join(f" {y:>11}" for y in systems))
    for s in speakers:
        lines.append(f"  {s:<8}" + "".join(f" {np.mean(per_speaker[(y, s)]):11.3f}" for y in systems))
    summary = "\n".join(lines) + "\n"
    with open(os.path.join(args.folder, "dev_check.tsv"), "w", encoding="utf-8", newline="") as f:
        f.write("\n".join(out) + "\n")
    with open(os.path.join(args.folder, "dev_summary.txt"), "w", encoding="utf-8", newline="") as f:
        f.write(summary)
    print(summary, end="")


if __name__ == "__main__":
    main()

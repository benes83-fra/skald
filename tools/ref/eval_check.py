"""Independent scores for a `skald eval` output folder (development only).

skald eval judges speaker similarity with skald's own S8 encoder, which the
multi-speaker acoustic model is conditioned on (so it flatters zero-shot
synthesis), and cannot judge intelligibility. This script scores the same
WAVs with two models skald never trained with, for the synthesis
(<speaker>/<id>.wav) and the recordings (real/<speaker>/<id>.wav, the
ceiling):

- speaker similarity with SpeechBrain's ECAPA-TDNN (VoxCeleb): every sentence
  against every speaker's enrolment (enrol/<speaker>.wav, the list's enrol
  recordings joined); same speaker against other speakers, and with two or
  more speakers the EER over those trials (sklearn.metrics.roc_curve,
  interpolated where the miss rate crosses the false-alarm rate, as skald's
  speaker.eer);
- intelligibility with Whisper: the word error rate against the list's text
  (the last column of sentences.tsv), both through Whisper's English text
  normaliser.

Audio is resampled to 16 kHz (scipy.signal.resample_poly). Writes
dev_check.tsv (one row per WAV) and dev_summary.txt into the folder and
prints the summary.

Needs plain `python` with speechbrain 1.0, openai-whisper and scikit-learn
(torch 2.1), and the ECAPA files in ~/.cache/speechbrain/spkrec-ecapa-voxceleb
(see docs/evaluation_guide.md). From the repository root:

    python tools/ref/eval_check.py <data root>/runs/eval/vctk [--whisper small]
"""

import argparse
import os

import numpy as np
import scipy.signal
import soundfile as sf
import torch
from sklearn.metrics import roc_curve


def load16k(path):
    x, rate = sf.read(path, dtype="float64")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if rate != 16000:
        g = np.gcd(rate, 16000)
        x = scipy.signal.resample_poly(x, 16000 // g, rate // g)
    return x.astype(np.float32)


def eer(target, nontarget):
    y = np.concatenate([np.ones(len(target)), np.zeros(len(nontarget))])
    s = np.concatenate([target, nontarget])
    fpr, tpr, _ = roc_curve(y, s, drop_intermediate=False)
    fnr = 1 - tpr
    k = int(np.argmax(fnr <= fpr))
    d0, d1 = fnr[k - 1] - fpr[k - 1], fnr[k] - fpr[k]
    a = d0 / (d0 - d1)
    return 100 * (fpr[k - 1] + a * (fpr[k] - fpr[k - 1]))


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
            cols = line.rstrip("\n").split("\t")
            rows.append((cols[0], cols[1], cols[-1]))
    enrol_dir = os.path.join(args.folder, "enrol")
    enrolled = sorted(f[:-4] for f in os.listdir(enrol_dir) if f.endswith(".wav"))
    R = np.stack([embed(load16k(os.path.join(enrol_dir, s + ".wav"))) for s in enrolled])
    systems = {"synthesis": "", "recordings": "real"}

    same = {y: [] for y in systems}
    other = {y: [] for y in systems}
    errors = {y: [0, 0] for y in systems}
    out = ["speaker\tid\tsystem\tecapa\twer\ttext\theard"]
    n = 0
    for speaker, uid, text in rows:
        for y, sub in systems.items():
            x = load16k(os.path.join(args.folder, sub, speaker, uid + ".wav"))
            c = R @ embed(x)
            own = enrolled.index(speaker)
            same[y].append(c[own])
            other[y].extend(np.delete(c, own))
            ref = norm(text)
            heard = norm(asr.transcribe(x, language="en", fp16=False, temperature=0.0)["text"])
            e, w = word_errors(ref, heard)
            errors[y][0] += e
            errors[y][1] += w
            out.append(f"{speaker}\t{uid}\t{y}\t{c[own]:.4f}\t{100 * e / max(w, 1):.1f}\t{ref}\t{heard}")
            n += 1
            print(f"{n}/{2 * len(rows)} {y} {uid}: ECAPA {c[own]:.3f}, WER {100 * e / max(w, 1):.0f} %", flush=True)

    lines = [
        f"{args.folder}: {len(rows)} sentences, {len(enrolled)} enrolments",
        "speaker similarity to the speaker's enrolment (ECAPA-TDNN cosine), word error rate (Whisper " + args.whisper + "):",
        f"  {'':<11} same    other   EER      WER",
    ]
    for y in systems:
        tail = "  (the ceiling; Whisper's own error)" if y == "recordings" else ""
        e = f"{eer(np.array(same[y]), np.array(other[y])):5.2f} %" if other[y] else "   -   "
        o = f"{np.mean(other[y]):.4f}" if other[y] else "  -   "
        lines.append(f"  {y:<11} {np.mean(same[y]):.4f}  {o}  {e}  {100 * errors[y][0] / errors[y][1]:5.2f} %{tail}")
    summary = "\n".join(lines) + "\n"
    with open(os.path.join(args.folder, "dev_check.tsv"), "w", encoding="utf-8", newline="") as f:
        f.write("\n".join(out) + "\n")
    with open(os.path.join(args.folder, "dev_summary.txt"), "w", encoding="utf-8", newline="") as f:
        f.write(summary)
    print(summary, end="")


if __name__ == "__main__":
    main()

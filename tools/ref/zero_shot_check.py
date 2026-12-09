"""Independent scores for a `skald tts-zero-shot` folder (development only).

skald scores zero-shot synthesis with its own S8 speaker encoder, the same
encoder the acoustic model is conditioned on, so the model could learn to
please that encoder more than a listener. This script scores the same WAVs
with two models skald never trained with:

- speaker similarity with SpeechBrain's ECAPA-TDNN (VoxCeleb): every
  synthesised and real sentence against every speaker's 10-s reference clip
  (`<speaker>_reference.wav`); same speaker against other speakers, with the
  EER over all those pairs. The real sentences give the ceiling.
- intelligibility with Whisper: the word error rate of the synthesised and
  real sentences against the LibriTTS-R transcripts (`<id>.normalized.txt`),
  both sides through Whisper's English text normaliser. The real sentences
  give Whisper's own error on the recordings.

Audio is resampled from 24 kHz to 16 kHz (scipy.signal.resample_poly) for
both models. Writes `dev_check.tsv` (one row per sentence) and
`dev_summary.txt` into the folder and prints the summary.

Needs plain `python` with speechbrain 1.0 and openai-whisper (torch 2.1);
the models download to ~/.cache on first use. From the repository root:

    python tools/ref/zero_shot_check.py <data root>/runs/acoustic_multi/zero_shot <data root>/LibriTTS_R/test-clean [--whisper small]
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
    if rate == 24000:
        x = scipy.signal.resample_poly(x, 2, 3)
    elif rate != 16000:
        raise SystemExit(f"{path}: unexpected sample rate {rate}")
    return x.astype(np.float32)


def eer(target, nontarget):
    scores = np.concatenate([target, nontarget])
    labels = np.concatenate([np.ones(len(target)), np.zeros(len(nontarget))])
    order = np.argsort(-scores, kind="stable")
    labels = labels[order]
    # threshold after each position: accept the first k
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
    ap.add_argument("audio_dir")
    ap.add_argument("--whisper", default="small")
    args = ap.parse_args()

    cache = os.path.join(os.path.expanduser("~"), ".cache")
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy
    import whisper
    from whisper.normalizers import EnglishTextNormalizer

    # The ECAPA files (hyperparams.yaml, embedding_model.ckpt, mean_var_norm_emb.ckpt,
    # classifier.ckpt, label_encoder.txt from huggingface.co/speechbrain/spkrec-ecapa-voxceleb)
    # are loaded from a local folder: older huggingface_hub versions hang on the Hub's weak ETags.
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

    def transcribe(x):
        return asr.transcribe(x, language="en", fp16=False, temperature=0.0)["text"]

    rows = []
    with open(os.path.join(args.folder, "sentences.tsv"), encoding="utf-8") as f:
        next(f)
        for line in f:
            speaker, uid = line.rstrip("\n").split("\t")[:2]
            rows.append((speaker, uid))
    speakers = list(dict.fromkeys(s for s, _ in rows))
    refs = {s: embed(load16k(os.path.join(args.folder, f"{s}_reference.wav"))) for s in speakers}
    R = np.stack([refs[s] for s in speakers])

    out = ["speaker\tid\tecapa_synth\tecapa_real\tecapa_synth_real\twer_synth\twer_real\ttext\tsynth_text\treal_text"]
    score = {"synth": ([], []), "real": ([], [])}
    errors = {"synth": [0, 0], "real": [0, 0]}
    synth_real = []
    for n, (speaker, uid) in enumerate(rows):
        parts = uid.split("_")
        with open(os.path.join(args.audio_dir, parts[0], parts[1], uid + ".normalized.txt"), encoding="utf-8") as f:
            text = norm(f.read().strip())
        cos, wer, heard, emb = {}, {}, {}, {}
        for kind in ("synth", "real"):
            x = load16k(os.path.join(args.folder, f"{uid}_{kind}.wav"))
            emb[kind] = embed(x)
            c = R @ emb[kind]
            own = speakers.index(speaker)
            score[kind][0].append(c[own])
            score[kind][1].extend(np.delete(c, own))
            cos[kind] = c[own]
            heard[kind] = norm(transcribe(x))
            e, w = word_errors(text, heard[kind])
            errors[kind][0] += e
            errors[kind][1] += w
            wer[kind] = 100 * e / max(w, 1)
        synth_real.append(float(emb["synth"] @ emb["real"]))
        out.append(
            f"{speaker}\t{uid}\t{cos['synth']:.4f}\t{cos['real']:.4f}\t{synth_real[-1]:.4f}\t"
            f"{wer['synth']:.1f}\t{wer['real']:.1f}\t{text}\t{heard['synth']}\t{heard['real']}"
        )
        print(f"{n + 1}/{len(rows)} {uid}: ECAPA {cos['synth']:.3f} (real {cos['real']:.3f}), WER {wer['synth']:.0f} % (real {wer['real']:.0f} %)", flush=True)

    lines = [
        f"{args.folder}: {len(speakers)} speakers, {len(rows)} sentences",
        "speaker similarity to the speaker's reference clip (ECAPA-TDNN cosine):",
    ]
    for kind, label in (("synth", "synthesised:"), ("real", "recordings: ")):
        t, o = score[kind]
        tail = " (the ceiling)" if kind == "real" else ""
        lines.append(f"  {label} same speaker {np.mean(t):.4f}, other speakers {np.mean(o):.4f}, EER {eer(np.array(t), np.array(o)):.2f} %{tail}")
    lines.append(f"synthesised to the recording of the same sentence: {np.mean(synth_real):.4f}")
    lines.append(f"word error rate (Whisper {args.whisper}):")
    lines.append(f"  synthesised {100 * errors['synth'][0] / errors['synth'][1]:.2f} %")
    lines.append(f"  recordings  {100 * errors['real'][0] / errors['real'][1]:.2f} % (Whisper's own error)")
    summary = "\n".join(lines) + "\n"
    with open(os.path.join(args.folder, "dev_check.tsv"), "w", encoding="utf-8", newline="") as f:
        f.write("\n".join(out) + "\n")
    with open(os.path.join(args.folder, "dev_summary.txt"), "w", encoding="utf-8", newline="") as f:
        f.write(summary)
    print(summary, end="")


if __name__ == "__main__":
    main()

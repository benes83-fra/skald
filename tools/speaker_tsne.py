"""t-SNE plot of speaker embeddings (development only; plain `python` with
scikit-learn and matplotlib).

Reads the embeddings `skald spk-eval --embeddings FILE` writes and plots
them in two dimensions (sklearn.manifold.TSNE, cosine distance, perplexity
30, fixed seed): one colour per speaker, one marker per chapter (recording
session) of that speaker, so clusters that mix markers show a speaker
recognised across sessions.

    python tools/speaker_tsne.py emb.tsv docs/speaker_tsne.png [--speakers N] [--corpus NAME]
"""

import argparse
import collections

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE

MARKERS = "o^sDvP*X<>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("embeddings")
    ap.add_argument("out")
    ap.add_argument("--speakers", type=int, default=20, help="plot the N speakers with the most utterances")
    ap.add_argument("--corpus", default=None, help="only rows of this corpus (first column)")
    a = ap.parse_args()

    rows = []
    with open(a.embeddings, encoding="utf-8") as f:
        next(f)
        for line in f:
            corpus, spk, chapter, uid, emb = line.rstrip("\n").split("\t")
            if a.corpus and corpus != a.corpus:
                continue
            rows.append((spk, chapter, np.array([float(v) for v in emb.split(",")])))
    counts = collections.Counter(r[0] for r in rows)
    keep = {s for s, _ in counts.most_common(a.speakers)}
    rows = [r for r in rows if r[0] in keep]
    x = np.stack([r[2] for r in rows])
    y = TSNE(n_components=2, metric="cosine", perplexity=30, init="pca", random_state=0).fit_transform(x)

    speakers = sorted(keep)
    cmap = plt.get_cmap("tab20")
    fig, ax = plt.subplots(figsize=(8, 8))
    for si, s in enumerate(speakers):
        chapters = sorted({r[1] for r in rows if r[0] == s})
        for ci, ch in enumerate(chapters):
            idx = [i for i, r in enumerate(rows) if r[0] == s and r[1] == ch]
            ax.scatter(y[idx, 0], y[idx, 1], s=14, color=cmap(si % 20), marker=MARKERS[ci % len(MARKERS)], label=s if ci == 0 else None)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"Speaker embeddings, t-SNE: {len(speakers)} held-out speakers, {len(rows)} utterances\ncolour = speaker, marker = chapter (recording session)")
    ax.legend(fontsize=7, ncol=2, loc="best", markerscale=1.2, title="speaker")
    fig.tight_layout()
    fig.savefig(a.out, dpi=110)
    print(f"{a.out}: {len(rows)} utterances of {len(speakers)} speakers")


if __name__ == "__main__":
    main()

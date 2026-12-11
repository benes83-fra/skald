"""Reference values for the evaluation metrics (development only).

skald's per-utterance scores (skald/eval: score_audio) computed independently
with librosa, scipy and numpy:

- log-mel: librosa.feature.melspectrogram (24 kHz, n_fft 1024, hop 256,
  100 Slaney bands, magnitude), natural log with floor 1e-5;
- mel cepstra c1..c24: scipy.fft.dct (type 2, orthonormal) of each frame;
- alignment: librosa.sequence.dtw (Euclidean) on the cepstra;
- MCD-DTW: the mean over the path of (10 / ln 10) sqrt(2 sum_k (a_k - b_k)^2),
  the frame formula of pymcd and of Kubichek (1993);
- F0: librosa.pyin (fmin 65, fmax 800, frame 1024, window 512, hop 256), its
  frames are the spectrogram's frames; along the DTW path, the RMSE of F0 in
  Hz and in cents over the pairs voiced in both, and the voicing decision
  error (share of path pairs voiced in only one).

Closed-form signals (two harmonic glides with different timing, pitch and
level), printed for tests/eval_test.odin. With a data root as the argument,
also real speech (LibriTTS-R dev-clean, the utterances of audio_data_ref.py):
a recording against a copy slowed to 1.1 times its length (numpy.interp, so
10 % lower in pitch, at 0.8 gain), and two recordings of different speakers,
printed for data_tests/eval_data_test.odin.

Run from the repository root with plain `python`:

    python tools/ref/eval_ref.py [C:/Users/<you>/skald_data]
"""

import math
import os
import sys

import librosa
import numpy as np
import scipy.fft
import soundfile as sf

MEL = dict(sr=24000, n_fft=1024, hop_length=256, win_length=1024, center=True, pad_mode="reflect", power=1.0, n_mels=100, dtype=np.float64)
F0 = dict(fmin=65, fmax=800, sr=24000, frame_length=1024, win_length=512, hop_length=256, center=True)


def glide(sr, f_start, f_end, seconds, lead, tail, amp):
    """`lead` s of silence, a 5-harmonic glide f_start -> f_end, `tail` s of silence."""
    n = int(seconds * sr)
    t = np.arange(n, dtype=np.float64) / sr
    f = f_start * (f_end / f_start) ** (t / seconds)
    phase = 2 * math.pi * np.cumsum(f) / sr
    x = sum(np.sin(h * phase) / h for h in range(1, 6)) * amp
    return np.concatenate([np.zeros(int(lead * sr)), x, np.zeros(int(tail * sr))])


def scores(synth, rec):
    la = np.log(np.maximum(librosa.feature.melspectrogram(y=synth, **MEL), 1e-5))
    lb = np.log(np.maximum(librosa.feature.melspectrogram(y=rec, **MEL), 1e-5))
    ca = scipy.fft.dct(la, type=2, norm="ortho", axis=0)[1:25]
    cb = scipy.fft.dct(lb, type=2, norm="ortho", axis=0)[1:25]
    _, wp = librosa.sequence.dtw(ca, cb, metric="euclidean")
    wp = wp[::-1]
    K = 10 / np.log(10)
    mcd = float(np.mean([K * np.sqrt(2 * np.sum((ca[:, i] - cb[:, j]) ** 2)) for i, j in wp]))
    fa, va, _ = librosa.pyin(synth, **F0)
    fb, vb, _ = librosa.pyin(rec, **F0)
    assert len(fa) == la.shape[1] and len(fb) == lb.shape[1]
    i, j = wp[:, 0], wp[:, 1]
    both = va[i] & vb[j]
    vde = float(np.mean(va[i] != vb[j]))
    if both.any():
        d = fa[i][both] - fb[j][both]
        c = 1200 * np.log2(fa[i][both] / fb[j][both])
        hz, cents = float(np.sqrt(np.mean(d * d))), float(np.sqrt(np.mean(c * c)))
    else:
        hz = cents = float("nan")
    return [mcd, len(wp), hz, cents, int(both.sum()), vde]


def show(name, s):
    print(f"{name} := [6]f64{{{s[0]!r}, {s[1]}, {s[2]!r}, {s[3]!r}, {s[4]}, {s[5]!r}}} // MCD, path length, F0 RMSE Hz, cents, voiced pairs, VDE")


def closed_form():
    print("// tests/eval_test.odin: glide(24000, 120, 220, 0.8, 0.1, 0.2, 0.3) as the recording,")
    print("// glide(24000, 115, 235, 0.9, 0.15, 0.1, 0.25) as the synthesis")
    rec = glide(24000, 120, 220, 0.8, 0.1, 0.2, 0.3)
    syn = glide(24000, 115, 235, 0.9, 0.15, 0.1, 0.25)
    show("REF_EVAL_GLIDES", scores(syn, rec))


def stretched(x, factor, gain):
    n = int(round(len(x) * factor))
    t = np.arange(n) * (len(x) / n)
    return np.interp(t, np.arange(len(x)), x) * gain


def real(root):
    from audio_data_ref import UTTERANCES

    xs = []
    for rel in UTTERANCES:
        x, sr = sf.read(os.path.join(root, rel), dtype="float64")
        assert sr == 24000 and x.ndim == 1
        xs.append(x)
    print("\n// data_tests/eval_data_test.odin: utterance 0 slowed to 1.1x (numpy.interp, gain 0.8) against")
    print("// utterance 0; utterance 1 against utterance 2")
    show("REF_EVAL_SLOWED", scores(stretched(xs[0], 1.1, 0.8), xs[0]))
    show("REF_EVAL_OTHER", scores(xs[1], xs[2]))


if __name__ == "__main__":
    closed_form()
    if len(sys.argv) > 1:
        real(sys.argv[1])

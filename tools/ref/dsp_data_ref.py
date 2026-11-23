"""Reference values for data_tests/dsp_data_test.odin (development only).

On the three LibriTTS-R dev-clean utterances of audio_data_ref.py, under the
data root given as the only argument:

- librosa.pyin per frame (fmin 65, fmax 800, frame 1024, hop 256), written to
  <root>/derived/s2/<stem>.pyin.f64: little-endian float64 triples
  (F0 with NaN as -1, voiced 0/1, voicing probability) per frame;
- log-mel (24 kHz, n_fft 1024, hop 256, 100 Slaney bands, magnitude,
  log floor 1e-5): summary as in dsp_ref.py;
- librosa.griffinlim (32 iterations, zero-phase start, momentum 0.99, reflect)
  of the magnitude spectrogram: its spectral convergence, and the MCD-DTW
  between the original's and the reconstruction's log-mels (24 cepstra).

Run from the repository root with plain `python` and paste the output into
data_tests/dsp_data_test.odin:

    python tools/ref/dsp_data_ref.py C:/Users/<you>/skald_data
"""

import os
import sys

import librosa
import numpy as np
import scipy.fft
import soundfile as sf

from audio_data_ref import UTTERANCES
from dsp_ref import summary

STFT = dict(n_fft=1024, hop_length=256, win_length=1024, center=True)
MEL = dict(sr=24000, power=1.0, n_mels=100, dtype=np.float64, pad_mode="reflect", **STFT)
F0 = dict(fmin=65, fmax=800, sr=24000, frame_length=1024, win_length=512, hop_length=256, center=True)


def log_mel(x):
    return np.log(np.maximum(librosa.feature.melspectrogram(y=x, **MEL), 1e-5))


def mcd_dtw(la, lb):
    ca = scipy.fft.dct(la, type=2, norm="ortho", axis=0)[1:25]
    cb = scipy.fft.dct(lb, type=2, norm="ortho", axis=0)[1:25]
    _, wp = librosa.sequence.dtw(ca, cb, metric="euclidean")
    K = 10 / np.log(10)
    return float(np.mean([K * np.sqrt(2 * np.sum((ca[:, i] - cb[:, j]) ** 2)) for i, j in wp])), len(wp)


def main():
    root = sys.argv[1]
    out_dir = os.path.join(root, "derived", "s2")
    os.makedirs(out_dir, exist_ok=True)
    for k, rel in enumerate(UTTERANCES):
        x, sr = sf.read(os.path.join(root, rel), dtype="float64")
        stem = os.path.splitext(os.path.basename(rel))[0]
        f0, voiced, vprob = librosa.pyin(x, **F0)
        triples = np.stack([np.where(np.isnan(f0), -1.0, f0), voiced.astype(np.float64), vprob], axis=1)
        triples.astype("<f8").tofile(os.path.join(out_dir, stem + ".pyin.f64"))
        print(f"// {stem}: {len(f0)} pyin frames, {int(voiced.sum())} voiced")
        lm = log_mel(x)
        summary(f"LOGMEL_{k}", lm.T, [0, 1, 2000, 30000, -1])
        S = np.abs(librosa.stft(x, pad_mode="reflect", **STFT))
        y = librosa.griffinlim(S, n_iter=32, momentum=0.99, init=None, pad_mode="reflect", **STFT)
        Sy = np.abs(librosa.stft(y, pad_mode="reflect", **STFT))
        sc = np.linalg.norm(S - Sy) / np.linalg.norm(S)
        mcd, plen = mcd_dtw(lm, log_mel(y))
        print(f"REF_GL_{k} := [3]f64{{{sc!r}, {mcd!r}, {plen}}} // spectral convergence, MCD-DTW (dB), path length")


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()

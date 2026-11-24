"""Reference values for mel_inverse_test in tests/dsp_test.odin (development only).

The pseudo-inverse of skald's 100-band Slaney filterbank (24 kHz, n_fft 1024)
by numpy.linalg.pinv, and the magnitude it gives for a closed-form log-mel
frame (exp, pseudo-inverse, negatives set to 0).

    python tools/ref/mel_inverse_ref.py
"""

import math

import librosa
import numpy as np

W = librosa.filters.mel(sr=24000, n_fft=1024, n_mels=100, fmin=0, fmax=12000, norm="slaney", htk=False, dtype=np.float64)
P = np.linalg.pinv(W)  # [513, 100]
log_mel = np.array([math.sin(0.13 * m) - 3 - 0.02 * m for m in range(100)])
mag = np.maximum(P @ np.exp(log_mel), 0)
print(f"REF_PINV_SUM :: {P.sum()!r}")
print(f"REF_PINV_SQ :: {(P ** 2).sum()!r}")
print(f"REF_PINV_ROW_100 := [?]f64{{{', '.join(repr(float(v)) for v in P[100])}}}")
print(f"REF_MEL_INV_MAG_SUM :: {mag.sum()!r}")
print(f"REF_MEL_INV_MAG_ZEROS :: {int((mag == 0).sum())}")

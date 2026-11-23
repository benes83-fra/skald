"""Reference values for tests/dsp_test.odin (development only).

numpy.fft, librosa (stft, istft, filters.mel, feature.melspectrogram, yin,
pyin, griffinlim, sequence.dtw) and scipy.fft.dct on closed-form signals.
Large arrays are summarised: length, sum |y|^2, sum (i mod 7) Re y,
sum (i mod 5) Im y, max |y|, then values at a few indices (frames-major
order for spectrograms, i.e. librosa's [bin, frame] arrays transposed).

Run with plain `python` and paste the output into tests/dsp_test.odin:

    python tools/ref/dsp_ref.py
"""

import math

import librosa
import numpy as np
import scipy.fft

np.set_printoptions(precision=17)


def r(v):
    return repr(float(v))


def summary(name, y, picks):
    y = np.asarray(y).ravel()
    n = len(y)
    k = np.arange(n)
    re = np.real(y).astype(np.float64)
    im = np.imag(y).astype(np.float64) if np.iscomplexobj(y) else np.zeros(n)
    vals = [n, float(np.sum(re * re + im * im)), float(np.sum((k % 7) * re)), float(np.sum((k % 5) * im)), float(np.max(np.abs(y))) if n else 0.0]
    idx = sorted(set(i % n for i in picks)) if n else []
    for i in idx:
        vals += [re[i], im[i]]
    print(f"// {name}: picks at {idx}")
    print(f"REF_{name} := [?]f64{{{', '.join(r(v) for v in vals)}}}")
    print(f"PICK_{name} := [?]int{{{', '.join(str(i) for i in idx)}}}")


def cplx_input(n):
    j = np.arange(n, dtype=np.float64)
    return np.sin(0.3 * j) + 0.5 * np.cos(1.7 * j + 0.2) + 1j * 0.3 * np.cos(0.11 * j)


def real_input(n):
    j = np.arange(n, dtype=np.float64)
    return np.sin(0.3 * j) + 0.5 * np.cos(1.7 * j + 0.2) + 0.1 * j / n


def tone(n, sr):
    t = np.arange(n, dtype=np.float64)
    x = 0.5 * np.sin(2 * math.pi * 440 * t / sr)
    x += 0.25 * np.sin(2 * math.pi * 3100 * t / sr + 0.3)
    x += 0.1 * np.sin(2 * math.pi * 7000 * t / sr + 1.1)
    return x


def speechlike(n, sr):
    """Tones under a 3 Hz envelope, with the last fifth faded to near silence."""
    t = np.arange(n, dtype=np.float64)
    x = tone(n, sr) * (0.55 + 0.45 * np.sin(2 * math.pi * 3 * t / sr))
    x[4 * n // 5 :] *= 0.001
    return x


def glide(sr):
    """0.8 s harmonic glide 120 -> 220 Hz (5 harmonics), then 0.2 s of silence."""
    n = int(0.8 * sr)
    t = np.arange(n, dtype=np.float64) / sr
    f = 120 * (220 / 120) ** (t / 0.8)
    phase = 2 * math.pi * np.cumsum(f) / sr
    x = sum(np.sin(h * phase) / h for h in range(1, 6)) * 0.3
    return np.concatenate([x, np.zeros(int(0.2 * sr))])


def fft_refs():
    print("// ---- FFT (numpy.fft)")
    for n in [1, 2, 3, 5, 8, 12, 64, 100, 1000, 1024, 1031, 4096]:
        z = cplx_input(n)
        summary(f"FFT_{n}", np.fft.fft(z), [0, 1, n // 3, n // 2, n - 1])
    for n in [1000, 1031]:
        summary(f"IFFT_{n}", np.fft.ifft(cplx_input(n)), [0, 1, n // 3, n - 1])
    for n in [1, 2, 3, 8, 12, 100, 1000, 1024, 1031, 4096]:
        nb = n // 2 + 1
        summary(f"RFFT_{n}", np.fft.rfft(real_input(n)), [0, 1, nb // 3, nb - 1])
    for n in [12, 1000, 1031]:
        spec = np.fft.rfft(real_input(n)) * (1 + 0.5j)  # complex DC/Nyquist: irfft ignores their imaginary parts
        summary(f"IRFFT_{n}", np.fft.irfft(spec, n), [0, 1, n // 3, n - 1])


STFT_PICK = [0, 1, 513, 5000, 20000, 47000, -1]


def stft_refs():
    print("\n// ---- STFT / iSTFT (librosa) on speechlike(24000, 24000); frames-major")
    x = speechlike(24000, 24000)
    cases = [
        ("A", dict(n_fft=1024, hop_length=256, win_length=1024, center=True, pad_mode="reflect")),
        ("B", dict(n_fft=1024, hop_length=256, win_length=800, center=True, pad_mode="constant")),
        ("C", dict(n_fft=1000, hop_length=240, win_length=1000, center=False)),
    ]
    for name, kw in cases:
        S = librosa.stft(x, window="hann", **kw)
        print(f"// case {name}: {kw}, frames {S.shape[1]}")
        summary(f"STFT_{name}", S.T, STFT_PICK)
    S = librosa.stft(x, n_fft=1024, hop_length=256, center=True, pad_mode="reflect")
    k = np.arange(S.shape[0])[:, None]
    S2 = S * (1 + 0.5 * np.cos(k / 50.0))  # not a consistent STFT
    y = librosa.istft(S2, hop_length=256, n_fft=1024, center=True)
    summary("ISTFT_NATURAL", y, [0, 1, 1000, 12345, -1])
    y = librosa.istft(S2, hop_length=256, n_fft=1024, center=True, length=23000)
    summary("ISTFT_23000", y, [0, 1, 1000, 12345, -1])
    y = librosa.istft(S2, hop_length=256, n_fft=1024, center=True, length=25000)
    summary("ISTFT_25000", y, [0, 1, 1000, 24100, -1])
    summary("ENERGY_A", np.linalg.norm(np.abs(S), axis=0), [0, 1, 40, -1])


def mel_refs():
    print("\n// ---- mel filterbanks and log-mel (librosa, float64)")
    fb = librosa.filters.mel(sr=24000, n_fft=1024, n_mels=100, dtype=np.float64)
    summary("MELFB_SLANEY", fb, [0, 5, 1000, 25000, 51299])
    fb = librosa.filters.mel(sr=22050, n_fft=1024, n_mels=80, fmin=50, fmax=8000, htk=True, norm=None, dtype=np.float64)
    summary("MELFB_HTK", fb, [0, 5, 1000, 25000, 41039])
    x = speechlike(24000, 24000)
    m = librosa.feature.melspectrogram(y=x, sr=24000, n_fft=1024, hop_length=256, win_length=1024, center=True, pad_mode="reflect", power=1.0, n_mels=100, dtype=np.float64)
    summary("LOGMEL", np.log(np.maximum(m, 1e-5)).T, [0, 1, 2000, 5000, -1])


F0_KW = dict(fmin=65, fmax=800, sr=24000, frame_length=1024, win_length=512, hop_length=256, center=True)


def f0_refs():
    print("\n// ---- YIN / pYIN (librosa) on glide(24000)")
    x = glide(24000)
    f0 = librosa.yin(x, **F0_KW)
    print(f"REF_YIN := [?]f64{{{', '.join(r(v) for v in f0)}}}")
    f0, voiced, vprob = librosa.pyin(x, **F0_KW)
    print("// unvoiced frames (NaN in librosa) as -1")
    print(f"REF_PYIN_F0 := [?]f64{{{', '.join('-1' if np.isnan(v) else r(v) for v in f0)}}}")
    print(f"REF_PYIN_VOICED := [?]bool{{{', '.join('true' if v else 'false' for v in voiced)}}}")
    print(f"REF_PYIN_VPROB := [?]f64{{{', '.join(r(v) for v in vprob)}}}")


def gl_refs():
    print("\n// ---- Griffin-Lim (librosa, init=None, momentum 0.99, reflect) on speechlike(12000, 24000)")
    x = speechlike(12000, 24000)
    kw = dict(hop_length=256, win_length=1024, n_fft=1024, center=True)
    S = np.abs(librosa.stft(x, pad_mode="reflect", **kw))
    for n_iter in (8, 32):
        y = librosa.griffinlim(S, n_iter=n_iter, momentum=0.99, init=None, pad_mode="reflect", **kw)
        Sy = np.abs(librosa.stft(y, pad_mode="reflect", **kw))
        sc = np.linalg.norm(S - Sy) / np.linalg.norm(S)
        print(f"// n_iter {n_iter}: spectral convergence {sc!r}")
        print(f"REF_GL_SC_{n_iter} :: {sc!r}")
        summary(f"GL_{n_iter}", y, [0, 1, 3000, 6000, -1])


def seq(n, dim, a):
    i = np.arange(n, dtype=np.float64)[:, None]
    d = np.arange(dim, dtype=np.float64)[None, :]
    return np.sin(a * i + d) + 0.3 * np.cos(0.7 * a * i * (d + 1))


def dtw_refs():
    print("\n// ---- DTW (librosa.sequence.dtw, Euclidean) and MCD")
    X, Y = seq(40, 3, 0.2), seq(55, 3, 0.15)
    D, wp = librosa.sequence.dtw(X.T, Y.T, metric="euclidean")
    path = wp[::-1]
    print(f"REF_DTW_COST :: {D[-1, -1]!r}")
    print(f"REF_DTW_PATH := [?]int{{{', '.join(str(int(v)) for v in path.ravel())}}}")
    # MCD-DTW between log-mels of speechlike and of a slowed copy
    sr = 24000
    a = speechlike(12000, sr)
    t = np.arange(13200) * (12000 / 13200)
    b = np.interp(t, np.arange(12000), a) * 0.8
    kw = dict(sr=sr, n_fft=1024, hop_length=256, win_length=1024, center=True, pad_mode="reflect", power=1.0, n_mels=100, dtype=np.float64)
    la = np.log(np.maximum(librosa.feature.melspectrogram(y=a, **kw), 1e-5))
    lb = np.log(np.maximum(librosa.feature.melspectrogram(y=b, **kw), 1e-5))
    ca = scipy.fft.dct(la, type=2, norm="ortho", axis=0)[1:25]
    cb = scipy.fft.dct(lb, type=2, norm="ortho", axis=0)[1:25]
    _, wp = librosa.sequence.dtw(ca, cb, metric="euclidean")
    K = 10 / np.log(10)
    d = [K * np.sqrt(2 * np.sum((ca[:, i] - cb[:, j]) ** 2)) for i, j in wp]
    print(f"REF_MCD :: {float(np.mean(d))!r}")
    print(f"REF_MCD_PATH_LEN :: {len(wp)}")
    summary("MCEP", scipy.fft.dct(la, type=2, norm="ortho", axis=0)[:25].T, [0, 1, 24, 500, -1])


if __name__ == "__main__":
    fft_refs()
    stft_refs()
    mel_refs()
    f0_refs()
    gl_refs()
    dtw_refs()

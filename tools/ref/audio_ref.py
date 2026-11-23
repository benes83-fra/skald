"""Reference values for tests/audio_test.odin (development only).

1. Writes the WAV fixtures in tests/data/audio/ with scipy and soundfile
   (libsndfile): PCM 16/24/32, float32, WAVE_FORMAT_EXTENSIBLE, LIST/INFO.
2. Prints the constants the Odin tests compare against:
   - per fixture, the samples soundfile reads as float64, summarised by three
     sequential sums (sum x, sum x^2, sum (i mod 97) x): equal sums mean equal
     samples for any practical purpose;
   - scipy.signal.resample_poly (Kaiser window, beta 5) on 44.1 -> 24 kHz and
     16 -> 24 kHz test signals: length, sums and selected samples;
   - pyloudnorm integrated loudness (ITU-R BS.1770-4) of test signals;
   - librosa.effects.trim / split intervals of a test signal with pauses.

The test signals are closed-form (see signal() below and its copy in the Odin
test), so nothing random is shared.

Run with plain `python` and paste the output into tests/audio_test.odin:

    python tools/ref/audio_ref.py
"""

import math
import os

import librosa
import numpy as np
import pyloudnorm
import scipy.io.wavfile as wavfile
import scipy.signal
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURES = os.path.join(HERE, "..", "..", "tests", "data", "audio")


def signal(n, sr):
    """Sum of tones below Nyquist; above 30 kHz a 15 kHz tone that a
    24 kHz resampler must remove."""
    t = np.arange(n, dtype=np.float64)
    x = 0.5 * np.sin(2 * math.pi * 440 * t / sr)
    x += 0.25 * np.sin(2 * math.pi * 3100 * t / sr + 0.3)
    x += 0.1 * np.sin(2 * math.pi * 7000 * t / sr + 1.1)
    if sr > 30000:
        x += 0.1 * np.sin(2 * math.pi * 15000 * t / sr + 0.5)
    return x


def sums(x):
    """Sequential sums in float64, in the same order as the Odin test."""
    x = np.asarray(x, dtype=np.float64).ravel()
    s = s2 = sw = 0.0
    for i, v in enumerate(x.tolist()):
        s += v
        s2 += v * v
        sw += (i % 97) * v
    return s, s2, sw


def fmt_list(name, values):
    body = ", ".join(repr(float(v)) for v in values)
    return f"{name} := [?]f64{{{body}}}"


def write_fixtures():
    os.makedirs(FIXTURES, exist_ok=True)
    sr = 24000
    n = 1000
    mono = signal(n, sr)
    stereo = np.stack([mono, -0.5 * mono + 0.1 * signal(n, sr)[::-1]], axis=1)

    q16 = np.round(mono * 32767).astype(np.int16)
    q16s = np.round(stereo * 32767).astype(np.int16)
    q32 = np.round(mono * 2147483647).astype(np.int32)
    wavfile.write(os.path.join(FIXTURES, "pcm16_mono.wav"), sr, q16)
    wavfile.write(os.path.join(FIXTURES, "pcm16_stereo.wav"), sr, q16s)
    wavfile.write(os.path.join(FIXTURES, "pcm32_mono.wav"), sr, q32)
    wavfile.write(os.path.join(FIXTURES, "float32_stereo.wav"), sr, stereo.astype(np.float32))
    sf.write(os.path.join(FIXTURES, "pcm24_stereo.wav"), stereo, sr, subtype="PCM_24")
    sf.write(os.path.join(FIXTURES, "pcm24_ext_mono.wav"), mono * 0.9, 44100, subtype="PCM_24", format="WAVEX")
    with sf.SoundFile(os.path.join(FIXTURES, "pcm16_info.wav"), "w", sr, 1, "PCM_16") as f:
        f.title = "skald test"
        f.artist = "skald"
        f.comment = "odd"
        f.write(q16.astype(np.float64) / 32768)

    print("// WAV fixtures as soundfile reads them (float64): sum x, sum x^2, sum (i mod 97) x")
    for name in ["pcm16_mono", "pcm16_stereo", "pcm24_stereo", "pcm24_ext_mono", "pcm32_mono", "float32_stereo", "pcm16_info"]:
        data, rate = sf.read(os.path.join(FIXTURES, name + ".wav"), dtype="float64", always_2d=True)
        s = sums(data)
        print(f"// {name}: {rate} Hz, {data.shape[1]} channel(s), {data.shape[0]} frames")
        print(fmt_list(f"REF_WAV_{name.upper()}", [rate, data.shape[1], data.shape[0], *s]))
    with sf.SoundFile(os.path.join(FIXTURES, "pcm16_info.wav")) as f:
        print(f"// pcm16_info metadata: title {f.title!r}, artist {f.artist!r}, comment {f.comment!r}, software {f.software!r}")


PICK = [0, 1, 2, 3, 50, 333, -4, -3, -2, -1]


def resample_refs():
    print("\n// scipy.signal.resample_poly(x, up, down) (window ('kaiser', 5.0)): len, sums, samples at", PICK)
    cases = [
        ("44K_24K", 44100, 4410, 24000),
        ("16K_24K", 16000, 1601, 24000),
        ("24K_16K", 24000, 2400, 16000),
        ("44K_24K_SHORT", 44100, 10, 24000),
    ]
    for name, sr, n, target in cases:
        g = math.gcd(sr, target)
        up, down = target // g, sr // g
        y = scipy.signal.resample_poly(signal(n, sr), up, down)
        pick = [y[i] for i in PICK] if len(y) > 400 else list(y)
        print(fmt_list(f"REF_RS_{name}", [len(y), *sums(y), *pick]))


def loudness_signal(n, sr):
    x = signal(n, sr)
    third = n // 3
    x[third : 2 * third] *= 0.001  # a quiet stretch that the relative gate removes
    x[2 * third :] *= 0.3
    return x


def loudness_refs():
    print("\n// pyloudnorm Meter(rate).integrated_loudness (BS.1770-4, K-weighting)")
    sr = 24000
    x = loudness_signal(3 * sr, sr)
    stereo = np.stack([x, 0.5 * x], axis=1)
    print(f"REF_LUFS_STEREO_24K :: {pyloudnorm.Meter(sr).integrated_loudness(stereo)!r}")
    sr = 44100
    x = loudness_signal(int(2.5 * sr), sr)
    print(f"REF_LUFS_MONO_44K :: {pyloudnorm.Meter(sr).integrated_loudness(x)!r}")


def trim_signal(sr):
    """Pause, tone, pause, quieter tone, pause; the pauses carry a faint hum."""
    parts = [(0.5, 0.0), (0.8, 1.0), (0.4, 0.0), (0.6, 0.1), (0.3, 0.0)]
    out = []
    for dur, amp in parts:
        n = int(dur * sr)
        seg = signal(n, sr) * amp if amp > 0 else np.zeros(n)
        out.append(seg)
    x = np.concatenate(out)
    t = np.arange(len(x), dtype=np.float64)
    return x + 1e-5 * np.sin(t * 0.37)


def trim_refs():
    print("\n// librosa.effects.trim / split (frame_length 2048, hop 512) on trim_signal(24000)")
    x = trim_signal(24000)
    for top_db in (20, 40, 60):
        _, idx = librosa.effects.trim(x, top_db=top_db)
        iv = librosa.effects.split(x, top_db=top_db)
        print(f"// top_db {top_db}")
        print(f"REF_TRIM_{top_db} := [2]int{{{idx[0]}, {idx[1]}}}")
        print(f"REF_SPLIT_{top_db} := [?]int{{{', '.join(str(int(v)) for v in iv.ravel())}}}")


if __name__ == "__main__":
    write_fixtures()
    resample_refs()
    loudness_refs()
    trim_refs()

"""Reference values for data_tests/audio_data_test.odin (development only).

Uses three LibriTTS-R dev-clean utterances (24 kHz, 16-bit WAV) under the data
root given as the only argument (the folder SKALD_DATA points to):

1. prints, per utterance, the samples soundfile reads (sums as in
   tools/ref/audio_ref.py), scipy.signal.resample_poly to 16 kHz and
   44.1 kHz, pyloudnorm integrated loudness, and librosa.effects.trim/split;
2. writes each utterance losslessly as FLAC and as MP3 with soundfile
   (libsndfile) into <root>/derived/s1/, and prints what soundfile decodes
   from them. LibriTTS-R itself ships WAV only, so this is how the FLAC
   decoder is checked on real speech: the FLAC must decode to exactly the
   original WAV samples.

Run from the repository root with plain `python` and paste the output into
data_tests/audio_data_test.odin:

    python tools/ref/audio_data_ref.py C:/Users/<you>/skald_data
"""

import math
import os
import sys

import librosa
import numpy as np
import pyloudnorm
import scipy.signal
import soundfile as sf

UTTERANCES = [
    "LibriTTS_R/dev-clean/1272/128104/1272_128104_000003_000000.wav",
    "LibriTTS_R/dev-clean/1462/170138/1462_170138_000001_000004.wav",
    "LibriTTS_R/dev-clean/1673/143396/1673_143396_000014_000010.wav",
]
PICK = [0, 1, 1000, 5000, -2, -1]
MP3_PICK = [5000, 20000, 50000, 100000, 110000]


def sums(x):
    x = np.asarray(x, dtype=np.float64).ravel()
    s = s2 = sw = 0.0
    for i, v in enumerate(x.tolist()):
        s += v
        s2 += v * v
        sw += (i % 97) * v
    return s, s2, sw


def fmt_list(values):
    return "{" + ", ".join(repr(float(v)) for v in values) + "}"


def main():
    root = sys.argv[1]
    derived = os.path.join(root, "derived", "s1")
    os.makedirs(derived, exist_ok=True)
    print("// per utterance: path; wav rate, frames, sums; resample_poly to 16 kHz and 44.1 kHz:")
    print("// len, sums, samples at", PICK, "; LUFS; trim (60 dB, 30 dB); split (30 dB)")
    for rel in UTTERANCES:
        path = os.path.join(root, rel)
        x, sr = sf.read(path, dtype="float64")
        assert x.ndim == 1
        stem = os.path.splitext(os.path.basename(rel))[0]
        rs16 = scipy.signal.resample_poly(x, 2, 3)
        rs44 = scipy.signal.resample_poly(x, 147, 80)
        lufs = pyloudnorm.Meter(sr).integrated_loudness(x)
        _, t60 = librosa.effects.trim(x)
        _, t30 = librosa.effects.trim(x, top_db=30)
        s30 = librosa.effects.split(x, top_db=30)

        flac = os.path.join(derived, stem + ".flac")
        mp3 = os.path.join(derived, stem + ".mp3")
        sf.write(flac, x, sr, subtype="PCM_16", format="FLAC")
        sf.write(mp3, x, sr, format="MP3")
        xf, _ = sf.read(flac, dtype="float64")
        xm, _ = sf.read(mp3, dtype="float64")
        assert np.array_equal(xf, x), "FLAC is not lossless"

        print(f"// {rel}: {sr} Hz, {len(x)} frames, {len(x) / sr:.2f} s")
        print("{")
        print(f'\tpath = "{rel}",')
        print(f'\tstem = "{stem}",')
        print(f"\twav = {fmt_list([sr, len(x), *sums(x)])},")
        print(f"\trs16 = {fmt_list([len(rs16), *sums(rs16), *[rs16[i] for i in PICK]])},")
        print(f"\trs44 = {fmt_list([len(rs44), *sums(rs44), *[rs44[i] for i in PICK]])},")
        print(f"\tlufs = {lufs!r},")
        print(f"\ttrim60 = {{{t60[0]}, {t60[1]}}},")
        print(f"\ttrim30 = {{{t30[0]}, {t30[1]}}},")
        print(f"\tsplit30 = {{{', '.join(str(int(v)) for v in s30.ravel())}}},")
        print(f"\tmp3 = {fmt_list([len(xm), *sums(xm), *[xm[i] for i in MP3_PICK]])},")
        print("},")


if __name__ == "__main__":
    main()

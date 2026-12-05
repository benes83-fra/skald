"""Reference values for data_tests/speaker_data_test.odin (development only).

The speaker encoder's features of the three LibriTTS-R dev-clean utterances
of audio_data_ref.py, under the data root given as the only argument:
scipy.signal.resample_poly to 16 kHz, librosa.effects.trim (top_db 40,
frame 512, hop 160), the RMS scaled to -30 dBFS, librosa.feature.melspectrogram
(n_fft 512, win 400, hop 160, centred, reflect padding, magnitude, 40 Slaney
bands, a float64 filterbank), natural log floored at 1e-5; summarised as in
dsp_ref.py (frames-major).

Run from the repository root with plain `python` and paste the output into
data_tests/speaker_data_test.odin:

    python tools/ref/speaker_data_ref.py C:/Users/<you>/skald_data
"""

import os
import sys

import librosa
import numpy as np
import scipy.signal
import soundfile as sf

from audio_data_ref import UTTERANCES
from dsp_ref import summary


def features(x):
    y = scipy.signal.resample_poly(x, 2, 3)
    y, _ = librosa.effects.trim(y, top_db=40, frame_length=512, hop_length=160)
    y = y * (10 ** (-30 / 20) / np.sqrt(np.mean(y**2)))
    mel = librosa.feature.melspectrogram(
        y=y, sr=16000, n_fft=512, hop_length=160, win_length=400, center=True, pad_mode="reflect", power=1, n_mels=40, norm="slaney", htk=False, dtype=np.float64
    )
    return np.log(np.maximum(mel, 1e-5)).T  # [frames, 40]


def main():
    root = sys.argv[1]
    print(f"// python tools/ref/speaker_data_ref.py <data root> (librosa {librosa.__version__}, scipy {scipy.__version__})")
    for k, rel in enumerate(UTTERANCES):
        x, sr = sf.read(os.path.join(root, rel), dtype="float64")
        assert sr == 24000
        lm = features(x)
        print(f"// {os.path.basename(rel)}: {lm.shape[0]} frames")
        summary(f"SPKMEL_{k}", lm, [0, 1, 2000, -1])


if __name__ == "__main__":
    main()

"""Reference values for take_check_test in tests/record_test.odin (development only).

Generates the test takes of the recording mode's checks (skald/audio/take.odin)
in closed form and measures them as take_check does: peak and clipped samples
with numpy, the noise and speech levels as the 10th and 95th percentiles
(numpy.percentile, linear) of 20-ms frame RMS levels in dBFS (floored at
-200 dB), and the speech span with librosa.effects.trim at top_db 40
(frame 2048, hop 512).

Each take, at 16 kHz: a "voice" (a 180 Hz tone with harmonics under a
raised-cosine envelope) between stretches of low noise (a deterministic sum
of sines). Run with plain `python` and paste the output into
tests/record_test.odin:

    python tools/ref/take_ref.py
"""

import librosa
import numpy as np

RATE = 16000


def take(kind):
    # kind: good, clipped, quiet, noisy, cut_start, cut_end, short
    lead, voice, tail = 0.4, 1.5, 0.4
    gain, noise = 0.3, 0.0005
    if kind == "clipped":
        gain = 3.0
    if kind == "quiet":
        gain = 0.004
    if kind == "noisy":
        noise = 0.02
    if kind == "cut_start":
        lead = 0.0
    if kind == "cut_end":
        tail = 0.0
    if kind == "short":
        voice = 0.3
    n = int(round((lead + voice + tail) * RATE))
    i = np.arange(n, dtype=np.float64)
    x = noise * (np.sin(0.731 * i) + np.sin(2.117 * i + 1.0) + np.sin(0.0913 * i * i / n + 2.0)) / 3
    v0, v1 = int(round(lead * RATE)), int(round((lead + voice) * RATE))
    k = np.arange(v1 - v0, dtype=np.float64)
    env = 0.5 - 0.5 * np.cos(2 * np.pi * k / (v1 - v0)) if lead > 0 and tail > 0 else np.ones(v1 - v0)
    tone = np.sin(2 * np.pi * 180 * k / RATE) + 0.5 * np.sin(2 * np.pi * 360 * k / RATE) + 0.25 * np.sin(2 * np.pi * 540 * k / RATE)
    x[v0:v1] += gain * env * tone / 1.75
    return np.clip(x, -1, 1)


def measure(x):
    peak = np.abs(x).max()
    clipped = int((np.abs(x) >= 0.999).sum())
    frame = int(round(20 * RATE / 1000))
    nf = len(x) // frame
    rms = np.sqrt((x[: nf * frame].reshape(nf, frame) ** 2).mean(axis=1))
    db = 20 * np.log10(np.maximum(rms, 1e-10))
    noise, speech = np.percentile(db, 10), np.percentile(db, 95)
    _, (start, end) = librosa.effects.trim(x, top_db=40, frame_length=2048, hop_length=512)
    return [20 * np.log10(peak), noise, speech, start / RATE, end / RATE], clipped


def main():
    kinds = ["good", "clipped", "quiet", "noisy", "cut_start", "cut_end", "short"]
    vals, clips = [], []
    for kind in kinds:
        v, c = measure(take(kind))
        vals += v
        clips.append(c)
        print(f"// {kind}: peak {v[0]:.2f} dBFS, noise {v[1]:.2f}, speech {v[2]:.2f}, span {v[3]:.3f}-{v[4]:.3f} s, {c} clipped")
    print("// per take: peak dB, noise dB, speech dB, speech start s, speech end s")
    print("REF_TAKE_LEVELS := [?]f64{" + ", ".join(repr(float(v)) for v in vals) + "}")
    print("REF_TAKE_CLIPPED := [?]int{" + ", ".join(str(c) for c in clips) + "}")


if __name__ == "__main__":
    main()

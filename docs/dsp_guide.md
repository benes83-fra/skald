# DSP guide

`skald/dsp` turns waveforms into the features skald's models train on, and back: FFT, STFT and iSTFT, mel filterbanks and log-mel spectrograms, frame energy, F0 (YIN and pYIN), Griffin-Lim, dynamic time warping and mel-cepstral distortion. It is pure Odin, works in float64, and reproduces numpy and librosa to rounding error (see the tests in the README).

```odin
import dsp "../skald/dsp"
```

Signals are plain `[]f64` (mono; take one channel or `audio.downmix` first). Two-dimensional results are stored **frames-major**: element `(t, k)` of a spectrogram is `data[t * bins + k]`, of a mel spectrogram `data[t * n_mels + m]`. That is the `[time, channel]` layout of wotan's sequence layers, and the transpose of librosa's `[bin, frame]` arrays.

## skald's feature settings

| Constant | Settings |
|---|---|
| `STFT_24K` | n_fft 1024, hop 256 (about 94 frames per second at 24 kHz), periodic Hann window of 1024, centred with reflect padding |
| `MEL_24K` | `STFT_24K`, 100 mel bands from 0 to 12 kHz, Slaney scale and Slaney area normalisation, magnitude spectrum (power 1), natural log floored at 1e-5 |
| `F0_24K` | 65–800 Hz, frames of 1024 with a 512-sample integration window, hop 256, centred (zero padding) |

With these settings the STFT, log-mel, energy and F0 frames line up one to one: frame `t` is centred on sample `256 t`, and a clip of `n` samples gives `1 + n / 256` frames.

```odin
mel := dsp.log_mel_spectrogram(x)          // MEL_24K by default
defer dsp.mel_spectrogram_destroy(&mel)

spec := dsp.stft(x, dsp.STFT_24K)
defer dsp.spectrogram_destroy(&spec)
energy := dsp.frame_energy(spec)           // L2 norm of each frame's magnitudes (FastSpeech 2's energy)

pitch, ok := dsp.pyin(x, dsp.F0_24K)       // ok is false for invalid settings
defer dsp.pitch_destroy(&pitch)            // pitch.f0 (NaN where unvoiced), pitch.voiced, pitch.voiced_prob
```

## FFT

`fft_plan_make(n)` prepares a complex FFT of any length: powers of two run an iterative radix-2 transform, other lengths Bluestein's algorithm through a power-of-two FFT. `fft_forward` and `fft_inverse` work in place with numpy's conventions (no scaling forward, 1/n inverse).

`rfft_plan_make(n)` prepares a real FFT: `rfft(plan, x, out)` writes the `n/2 + 1` non-negative-frequency bins, as `numpy.fft.rfft`; `irfft(plan, X, out)` inverts it and, like numpy, ignores the imaginary parts of the DC and Nyquist bins. Even lengths run a complex FFT of half the length. Plans own their tables and scratch space: create one per length (and per thread) and reuse it; free it with `fft_plan_destroy` / `rfft_plan_destroy`.

## STFT and iSTFT

`stft(x, cfg)` frames the (optionally centred and padded) signal every `hop_length` samples, multiplies each frame by the window and takes the real FFT, as `librosa.stft`. `Stft_Config` has `n_fft`, `hop_length`, `win_length` (a shorter window is centred in `n_fft`), `center` and `pad_mode` (`.Reflect` or `.Constant`). librosa's own default padding is constant; skald uses reflect, as torch-based vocoders do, so pass `pad_mode="reflect"` when comparing with librosa.

`istft(spec, cfg, length)` is weighted overlap-add, as `librosa.istft`: each inverse frame is windowed, the frames are summed, and the sum is divided by the summed squared window where that is non-zero. `istft(stft(x), cfg, len(x))` gives back `x` to rounding error. `magnitude(spec)` returns `|S|` in the same layout.

## Mel filterbanks and log-mel

`mel_filterbank(sample_rate, n_fft, n_mels, fmin, fmax, scale, norm)` builds triangular filters with edges equally spaced on the mel scale, as `librosa.filters.mel`: `scale` is `.Slaney` (linear below 1 kHz, logarithmic above) or `.Htk`, `norm` is `.Slaney` (unit area per filter) or `.None` (unit peak). `mel_from_spectrogram` applies one to a spectrogram at a given power; `mel_spectrogram(x, cfg)` and `log_mel_spectrogram(x, cfg)` run the whole chain from a `Mel_Config`.

## F0

`pyin(x, cfg, params)` is probabilistic YIN as `librosa.pyin`, frame for frame:

1. For each frame, the cumulative mean normalised difference function over periods from `sample_rate / fmax` to `sample_rate / fmin` (computed with FFTs), refined by parabolic interpolation.
2. Each trough below each of 100 thresholds gets probability mass, from a Beta(2, 18) prior over the thresholds and a Boltzmann prior over the troughs' order. The candidates are binned into pitch bins 0.1 semitone wide.
3. A hidden Markov model with a voiced and an unvoiced copy of every pitch bin, local pitch transitions of at most 35.92 octaves per second and a 1 % voicing switch probability, decoded with Viterbi.

`Pyin_Params` holds the probabilistic settings (`PYIN_DEFAULTS` are librosa's). `yin(x, cfg, trough_threshold)` is the plain YIN estimate, one F0 per frame with no voicing decision. Both return `ok = false` for invalid settings: `fmin` must be positive and below `fmax`, `fmax` at most Nyquist, and the frame long enough for the longest period.

pYIN costs about 1/20 of real time on one laptop core (the Viterbi over 870 states dominates); log-mel features about 1/200.

## Griffin-Lim

`griffin_lim(mag, frames, cfg, n_iter, momentum, init, seed, length)` recovers a waveform from STFT magnitudes with the fast Griffin-Lim algorithm, as `librosa.griffinlim`: start from phase 0 (`.Zero_Phase`, the reproducible default) or random phases (`.Random`, from `seed`), then repeatedly take the iSTFT, re-analyse, apply momentum (0.99) to the new phases and restore the target magnitudes. `spectral_convergence(mag, frames, y, cfg)` measures the result: `||mag - |STFT(y)| || / ||mag||`. On speech, 32 iterations reach about 0.05–0.06.

## DTW and mel-cepstral distortion

`dtw(x, n, y, m, dim)` aligns two feature sequences (row-major, `dim` values per frame) with Euclidean frame distances and the steps (1, 1), (0, 1), (1, 0), as `librosa.sequence.dtw`. It returns the accumulated cost and the path from `(0, 0)` to `(n - 1, m - 1)`.

`mcd_dtw(a, b, n_coeffs)` is the mel-cepstral distortion in dB between two log-mel spectrograms of possibly different length. It takes cepstra 1 to `n_coeffs - 1` (`mel_cepstrum`: the orthonormal DCT-II of each log-mel frame, without the level term c0), aligns them with DTW, and averages `(10 / ln 10) sqrt(2 sum (a_k - b_k)^2)` over the path. This is the filterbank cepstrum, not the SPTK mel-cepstrum of a WORLD spectral envelope that many papers use, so compare skald's MCD values with each other, not with published numbers. `mcd_dtw_path` also returns the DTW path, which `skald eval` uses to compare F0 frame by frame (pYIN's frames are the spectrogram's frames).

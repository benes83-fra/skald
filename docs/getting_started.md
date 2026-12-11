# Getting started

This guide installs skald on Windows, macOS or Linux, builds and tests it, and shows the ways to a first voice.

skald ships no trained models. To speak or clone you need the stock models, which come from the steps in the [training guide](training_guide.md). Training them takes days of GPU time. If someone gives you their trained model files, put them into your data root where the training guide says, and skip the training.

## What you need

- **The Odin compiler**, release `dev-2026-12`, from [github.com/odin-lang/Odin/releases](https://github.com/odin-lang/Odin/releases). Put `odin` on your PATH. `odin root` prints the folder it is installed in.
- **git**, to fetch skald and its wotan submodule.
- **wgpu-native v29.0.1.1**, the GPU library Odin's `vendor:wgpu` bindings are written for. skald itself links it, not only the GPU tests. Odin's Windows release includes it. On macOS and Linux, install it as shown below.
- **miniaudio** (audio files and recording), shipped with Odin. It comes prebuilt for Windows and macOS; on Linux, build it once as shown below.
- **A GPU** that wgpu-native can drive (Vulkan on Windows and Linux, Metal on macOS) for training and adaptation. skald was developed on an RTX 3060 Laptop GPU with 6 GB. Without a GPU, everything runs on the CPU, but training is 12–23 times slower, which is only practical for adaptation and synthesis.
- **Disk space** for training: about 125 GB for the datasets, their prepared features and the runs, and 54 GB more for the archives while you unpack them (see the training guide). For using finished models, a few GB.
- **Python** (optional, development only): the reference scripts in `tools/ref/` and the independent ECAPA/Whisper checks need plain `python` with torch 2.1.

## Install

**Windows** (PowerShell):

```powershell
git clone --recurse-submodules https://github.com/benes83-fra/skald.git
cd skald
odin build cmd/skald -o:speed -out:build/skald.exe
.\build\skald.exe --version
```

**macOS** (Apple silicon):

```sh
git clone --recurse-submodules https://github.com/benes83-fra/skald.git
cd skald
# wgpu-native, unzipped where Odin's bindings look for it
root="$(odin root)"
curl -fsSL -o /tmp/wgpu.zip https://github.com/gfx-rs/wgpu-native/releases/download/v29.0.1.1/wgpu-macos-aarch64-release.zip
mkdir -p "$root/vendor/wgpu/lib/wgpu-macos-aarch64-release"
unzip -q /tmp/wgpu.zip -d "$root/vendor/wgpu/lib/wgpu-macos-aarch64-release"
mkdir -p build
odin build cmd/skald -o:speed -out:build/skald
./build/skald --version
```

**Linux** (x86-64):

```sh
git clone --recurse-submodules https://github.com/benes83-fra/skald.git
cd skald
root="$(odin root)"
curl -fsSL -o /tmp/wgpu.zip https://github.com/gfx-rs/wgpu-native/releases/download/v29.0.1.1/wgpu-linux-x86_64-release.zip
mkdir -p "$root/vendor/wgpu/lib/wgpu-linux-x86_64-release"
unzip -q /tmp/wgpu.zip -d "$root/vendor/wgpu/lib/wgpu-linux-x86_64-release"
sh "$root/vendor/miniaudio/src/build_miniaudio.sh"     # miniaudio, once per Odin install
mkdir -p build
odin build cmd/skald -o:speed -out:build/skald
./build/skald --version
```

In an existing clone without the submodule, `git submodule update --init` fetches wotan. `-o:speed` makes an optimised build. The test commands below build without it, which is faster to compile.

## Test

From the repository root (`build/skald.exe` on Windows, `build/skald` elsewhere):

```
odin run tests -debug                       # CPU tests, about 1.5 minutes
odin run cli_tests -- build/skald.exe       # the command-line flows on tiny models, about 30 s
odin run gpu_tests -debug                   # GPU tests; print SKIP without a GPU
```

Every program ends with `All checks passed`, or prints FAIL lines and exits with code 1. `data_tests` needs the datasets; see the README.

## The data root

skald keeps datasets, prepared features and trained models in one folder, the **data root**. It is the folder named by the environment variable `SKALD_DATA`, or `data/` in the working directory when that is unset. Keep it outside cloud-synced folders such as OneDrive: it gets large and holds hundreds of thousands of files.

**Windows** (PowerShell):

```powershell
mkdir C:\skald_data
$env:SKALD_DATA = "C:\skald_data"                                              # this window
[Environment]::SetEnvironmentVariable("SKALD_DATA", "C:\skald_data", "User")   # new windows from now on
```

**macOS and Linux**:

```sh
mkdir -p ~/skald_data
export SKALD_DATA=~/skald_data                                   # this shell
echo 'export SKALD_DATA=~/skald_data' >> ~/.zshrc                # new shells (~/.bashrc for bash)
```

If a command reports a missing file under `data/` (for example `no prompt list at data/cmu_arctic/cmuarctic.data`), `SKALD_DATA` is not set in that shell.

## Ways to a first voice

All of these need the stock models in the data root (the training guide's steps 1–6). `clone` and `bundle` also read the dictionary `<data root>/cmudict/cmudict.dict` and copy it into the bundle, so `say` needs nothing but the bundle.

- **Clone your own voice:** record about 10 minutes of prompts, then adapt the multi-speaker model to them. This takes about 10 minutes on a GPU. See the [voice guide](voice_guide.md).

  ```
  skald record my_voice
  skald clone my_voice -o me.skald
  skald say --voice me.skald "Hello, this is my voice." -o hello.wav
  ```

  `skald record` reads its prompts from `<data root>/cmu_arctic/cmuarctic.data` (see the training guide's download list) and saves each take as soon as you keep it. Quit with `q` at any prompt and run it again later to continue.
- **A zero-shot voice** from a few recordings, ready in seconds but much less like the speaker:

  ```
  skald bundle --voice clip1.wav,clip2.wav -o quick.skald
  ```
- **The single-speaker LJSpeech voice:**

  ```
  skald bundle --model <data root>/runs/acoustic/pitch_fit/acoustic.bin -o lj.skald
  ```
- **Measure a voice** on the fixed benchmark lists: see the [evaluation guide](evaluation_guide.md).

The [end-to-end example](example_vctk.md) runs the whole path on a VCTK speaker with measured results. The [safety guide](safety_guide.md) describes what skald does and does not do to prevent misuse of cloned voices; read it before cloning anyone's voice.

## Where to read next

| Guide | Covers |
|---|---|
| [training_guide.md](training_guide.md) | downloads, the data root's layout, training every model, how the models fit together |
| [voice_guide.md](voice_guide.md) | cloning, bundles, `say` |
| [evaluation_guide.md](evaluation_guide.md) | `skald eval`, the benchmark lists, the metrics |
| [example_vctk.md](example_vctk.md) | prepare VCTK, adapt one speaker, synthesise, evaluate |
| [safety_guide.md](safety_guide.md) | consent, misuse, what is not built yet |
| [audio](audio_guide.md), [DSP](dsp_guide.md), [text](text_guide.md), [data](data_guide.md), [acoustic](acoustic_guide.md), [vocoder](vocoder_guide.md), [speaker](speaker_guide.md) guides | how each part works, its library API and its validation |

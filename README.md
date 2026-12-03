# LITE Captions

**LITE** is the *Local Intelligence Transcription Engine*: open-source live
captions (即時字幕) for streamers and VTubers. It runs on the streamer's own
PC, from an RTX 4090 down to a GTX 1050 Ti or a CPU alone, and shows the
captions in OBS as a transparent web page.

> **Status: first milestone (M0), a measuring build.** It captions a
> microphone on the CPU and shows the result in OBS. It exists to find out
> how fast real PCs are, not to be used on a real stream yet.

## What works today

- Microphone to captions on the CPU, with three models to pick from:
  Mandarin + English, English, and a multilingual model for Japanese and
  fourteen more languages.
- An overlay page for an OBS Browser source. Words that may still change are
  dimmer than words that are settled.
- A benchmark that reports how late the words arrive on this PC.
- The speech model runs in its own process. If it crashes, captions are back
  in a few seconds and OBS never notices.
- A delay meter on the status page.

Not there yet: GPU engines, the second pass that corrects each sentence,
word rules (correction, censor, highlight, triggers), themes, helper devices
and the control panel. See the roadmap below.

## Try it on Windows

1. Open the [Actions page](https://github.com/MikeWuang/lite-captions/actions),
   pick the newest run with a green tick, and download
   `lite-captions-windows-x64` at the bottom of that page. You need to be
   signed in to GitHub.
2. Unzip it into a folder and read `READ ME FIRST.txt`. In short:
   double-click `Start captions.bat`, then add
   `http://127.0.0.1:17777/overlay` to OBS as a Browser source.
3. To measure the PC, double-click `Run benchmark.bat`.

What to measure and what to report is in [docs/m0.md](docs/m0.md).

## Commands

```text
lite run                         caption the microphone, serve the overlay
lite run --model multi -l ja     Japanese with the multilingual model
lite run --input talk.wav        caption a WAV file instead of a microphone
lite bench                       measure speed and delay on this PC
lite bench --wav my-voice.wav    the same, with a recording of your own
lite record                      record 20 s of the microphone to my-voice.wav
lite models list                 show the models and which are downloaded
lite devices                     list microphones
lite hw                          show what LITE sees of this PC
```

The overlay takes options in its address:
`/overlay?rows=3&size=52&align=center&tail=hide`. The top of
[`overlay/overlay.html`](overlay/overlay.html) lists them all.

## Build from source

You need [rustup](https://rustup.rs) and Python 3. rustup installs the
compiler version this project pins in `rust-toolchain.toml`. On Windows you
also need the Visual Studio Build Tools with the C++ workload, on Linux the
ALSA headers (`libasound2-dev`).

```sh
# Download the prebuilt speech runtime and check it against the pinned hash.
python scripts/fetch-runtime.py
# Use the folder it prints.
export SHERPA_ONNX_ARCHIVE_DIR=/path/it/printed      # PowerShell: $env:SHERPA_ONNX_ARCHIVE_DIR = "..."
cargo build --release
cargo test --workspace
```

The two programs land in `target/release`: `lite` and `lite-engine-sherpa`.
They must stay in the same folder.

## How it is put together

```text
microphone -> core -> engine worker -> core -> overlay page in OBS
              |        (own process)     |
              |                          +-> status page, delay meter
              +-- restarts the worker if it dies
```

- **Core** (`core/`, the `lite` program): audio capture, resampling, the
  engine supervisor, the stabiliser that decides which words are settled,
  text clean-up, the local web server. It loads no model code.
- **Engine worker** (`engines/sherpa/`): one process that runs a
  [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) streaming model. The
  core sends it audio and reads hypotheses back.
- **Protocol** (`engine-api/`): the messages between the two. The same
  messages will carry audio to a second PC or a phone later.
- **Overlay** (`overlay/`): one static page, no framework. It retries its
  connection forever and draws nothing while offline.
- **Packs** (`packs/`): the lists of models and runtimes, with source,
  checksum and licence for each download.

## Roadmap

| Milestone | Goal |
|---|---|
| **M0 Spike** (now) | Measure delay and load on real PCs: CPU first, then NVIDIA, then any GPU through Vulkan |
| M1 On stream | Setup wizard, themes, second pass, control panel |
| M2 Every PC | Presets from the benchmark, load governor, AMD, Intel and NPU engines |
| M3 Words | Correction, censor, highlight, triggers |
| M4 Helpers | A second PC or an Android phone does the transcription |
| M5 Release 1.0 | Installer, updater, translations of the interface |

## Licence

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

Speech models are never bundled. Each one is a separate download with its
own licence, which `lite` shows before it downloads anything.
[THIRD-PARTY.md](THIRD-PARTY.md) lists what a build contains.

## Credits

The code in this repository is written with
[Claude](https://www.anthropic.com/claude), an AI model made by Anthropic, at
the direction of the project owner. Commits carry a `Co-Authored-By: Claude`
line that records this.

LITE stands on [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) and the
models its community publishes, on [ONNX Runtime](https://github.com/microsoft/onnxruntime),
and on [OpenCC](https://github.com/BYVoid/OpenCC) for Traditional Chinese.

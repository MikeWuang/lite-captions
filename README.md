# LITE Captions

**LITE** is the *Local Intelligence Transcription Engine*: open-source live
captions (即時字幕) for streamers and VTubers. It runs on the streamer's own
PC, from an RTX 4090 down to a GTX 1050 Ti or a CPU alone, and shows the
captions in OBS as a transparent web page.

> **Status: early development.** Nothing here is ready for a real stream yet.
> The first milestone (M0) only measures whether the idea holds on real
> hardware.

## What it will do

- Live captions that never run inside OBS, so a speech-engine fault cannot
  take the stream down.
- A one-minute benchmark that picks a preset for the PC it runs on.
- English, Japanese and Taiwan Mandarin first; more languages after.
- Auto-correction, word censor, word highlight and word-triggered effects.
- A second PC or an Android phone as a helper that does the transcription.

## Licence

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

Speech models are never bundled. Each one is a separate download with its
own licence.

## Credits

The code in this repository is written with
[Claude](https://www.anthropic.com/claude), an AI model made by Anthropic, at
the direction of the project owner. Commits carry a `Co-Authored-By: Claude`
line that records this.

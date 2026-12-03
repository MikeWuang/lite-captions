# Third-party software and models

LITE Captions is Apache 2.0. It is built from other open-source work, and it
downloads speech models that have their own terms. This file says what is
inside a build and what is fetched later.

Nothing from another project is copied into this repository. Libraries
enter as declared dependencies, and models are downloads.

## Inside the programs

### Speech runtime (in `lite-engine-sherpa`)

The engine worker links the prebuilt static libraries of sherpa-onnx 2.0.3.
The exact archives and their checksums are pinned in
[`packs/runtimes.json`](packs/runtimes.json). Those libraries contain:

| Component | Licence | Source |
|---|---|---|
| sherpa-onnx | Apache-2.0 | https://github.com/k2-fsa/sherpa-onnx |
| ONNX Runtime | MIT | https://github.com/microsoft/onnxruntime |
| kaldi-native-fbank | Apache-2.0 | https://github.com/csukuangfj/kaldi-native-fbank |
| kaldi-decoder | Apache-2.0 | https://github.com/k2-fsa/kaldi-decoder |
| kaldi-hmm-gmm | Apache-2.0, with Kaldi's legal notices | https://github.com/csukuangfj/kaldi-hmm-gmm |
| kaldi_native_io | Apache-2.0, with Kaldi's legal notices | https://github.com/csukuangfj/kaldi_native_io |
| kaldifst | Apache-2.0, with Kaldi's legal notices | https://github.com/k2-fsa/kaldifst |
| OpenFst | Apache-2.0 | https://github.com/csukuangfj/openfst |
| KISS FFT | BSD-3-Clause | https://github.com/mborgerding/kissfft |
| simple-sentencepiece | Apache-2.0 | https://github.com/pkufool/simple-sentencepiece |
| utf8proc | MIT, plus the Unicode data licence | https://github.com/JuliaStrings/utf8proc |
| JSON for Modern C++ | MIT | https://github.com/nlohmann/json |
| hclust-cpp | BSD-2-Clause | https://github.com/csukuangfj/hclust-cpp |
| Eigen | MPL-2.0 | https://gitlab.com/libeigen/eigen |

Eigen is a header library that ONNX Runtime and the Kaldi parts are compiled
with. Its source is at the address above, unchanged. ONNX Runtime bundles
further components; they are listed in the `ThirdPartyNotices.txt` of its
repository.

### Rust crates (in both programs)

About 160 crates, all under permissive licences: MIT, Apache-2.0, BSD, ISC,
Zlib, Unicode-3.0 and the like. No crate under the GPL, LGPL or MPL is linked.

Every build collects the licence files of these crates from the crates' own
source with [`scripts/collect-licenses.py`](scripts/collect-licenses.py). A
Windows zip carries them in its `licenses` folder, with an index.

The Chinese script conversion uses the dictionaries of
[OpenCC](https://github.com/BYVoid/OpenCC) (Apache-2.0), as packaged in the
`ferrous-opencc` crate.

### Not yet in the zip

The licence texts of the speech runtime components in the table above are
linked here but not yet copied into the zip. That is acceptable for test
builds handed to the project's own testers. It must be done before the first
public release, and the release checklist will say so.

## Downloaded on request

Speech models are never bundled. `lite` shows the size, licence and source
of a model and asks before it downloads one. The list, with checksums, is
[`packs/models.json`](packs/models.json).

| Name in LITE | Model | Licence | From |
|---|---|---|---|
| `zh-en` | Streaming Zipformer, Mandarin + English | Apache-2.0 | https://huggingface.co/pfluo/k2fsa-zipformer-chinese-english-mixed |
| `en` | Streaming Zipformer, English | Apache-2.0 | https://huggingface.co/Zengwei/icefall-asr-librispeech-streaming-zipformer-2023-05-17 |
| `multi` | Nemotron 3.5 ASR Streaming 0.6B | OpenMDW-1.1 | https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b |

All three are downloaded in the form the sherpa-onnx project packaged them,
from its `asr-models` release on GitHub.

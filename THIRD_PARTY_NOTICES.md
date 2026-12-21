# Third-party notices

The [project license](LICENSE) is AGPL-3.0-only. This source distribution contains application code, launchers, translations, tests, documentation and the application icon. Python distributions, third-party packages, FFmpeg executables, NVIDIA libraries and model weights are installed or obtained separately. They retain their own terms.

## Application icon

The project maintainer supplied `transcript-pulse-yellow.ico` and reports that it was generated with ChatGPT Dot. No claim of exclusivity is made. See the [OpenAI Terms of Use](https://openai.com/policies/terms-of-use/).

## Runtime and interface

- [Python](https://docs.python.org/3/license.html) is distributed under the PSF License Version 2 with additional notices. The application uses Python’s `sqlite3` interface to [SQLite](https://sqlite.org/copyright.html), whose authors have dedicated it to the public domain.
- The GUI uses [PySide6 Essentials](https://pypi.org/project/PySide6-Essentials/), [PySide6 Addons](https://pypi.org/project/PySide6-Addons/) for playback and [Shiboken6](https://pypi.org/project/shiboken6/). Their open-source license choices include LGPL-3.0-only, GPL-2.0-only and GPL-3.0-only. Qt also offers commercial terms. Qt modules and bundled libraries have individual licenses. Check the [Qt for Python notices](https://doc.qt.io/qtforpython-6/licenses.html) and [Qt Multimedia attributions](https://doc.qt.io/qt-6/qtmultimedia-index.html) for the installed version.

## Recognition and speaker processing

| Component | Role | Upstream license |
| --- | --- | --- |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper/blob/master/LICENSE) | Speech recognition | MIT |
| [CTranslate2](https://github.com/OpenNMT/CTranslate2/blob/master/LICENSE) | Whisper inference | MIT |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) | ONNX model execution | MIT |
| [NumPy](https://numpy.org/doc/stable/license.html) | Numerical processing | BSD-3-Clause |
| [kaldi-native-fbank](https://github.com/csukuangfj/kaldi-native-fbank/blob/master/LICENSE) | Speech features for speaker grouping | Apache-2.0 |
| [Hugging Face Hub](https://github.com/huggingface/huggingface_hub/blob/main/LICENSE) | Model downloads | Apache-2.0 |

The [faster-whisper dependency list](https://github.com/SYSTRAN/faster-whisper/blob/master/requirements.txt) also includes [Tokenizers](https://github.com/huggingface/tokenizers/blob/main/LICENSE) (Apache-2.0), [PyAV](https://github.com/PyAV-Org/PyAV/blob/main/LICENSE.txt) (BSD-3-Clause) and [tqdm](https://github.com/tqdm/tqdm/blob/master/LICENCE) (MPL-2.0 and MIT portions). Its [voice activity detector](https://github.com/SYSTRAN/faster-whisper/blob/master/faster_whisper/vad.py) uses [Silero VAD](https://github.com/snakers4/silero-vad/blob/master/LICENSE) (MIT).

## Model downloads

These are the repositories selected by the application. The license column reflects each publisher’s model card.

| Model | Use | Declared license |
| --- | --- | --- |
| [Systran/faster-whisper-small](https://huggingface.co/Systran/faster-whisper-small) | Default transcription | MIT |
| [dropbox-dash/faster-whisper-large-v3-turbo](https://huggingface.co/dropbox-dash/faster-whisper-large-v3-turbo) | Alternative transcription | MIT |
| [Systran/faster-whisper-large-v3](https://huggingface.co/Systran/faster-whisper-large-v3) | Alternative transcription | MIT |
| [Wespeaker/wespeaker-voxceleb-resnet34](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34) | Speaker embeddings | Apache-2.0 |
| [mhavo/mossformer2-ss-16k-onnx](https://huggingface.co/mhavo/mossformer2-ss-16k-onnx) | Experimental two-speaker separation | Apache-2.0 |

The Whisper conversions derive from [OpenAI Whisper](https://github.com/openai/whisper#license). The MossFormer2 ONNX export derives from [Alibaba Speech Lab’s MossFormer2_SS_16K](https://huggingface.co/alibabasglab/MossFormer2_SS_16K).

## Optional NVIDIA acceleration

The CUDA path can load cuBLAS 12 and cuDNN 9 from the system or install `nvidia-cublas-cu12` and `nvidia-cudnn-cu12` into the recognition environment. These are proprietary components subject to the [NVIDIA CUDA Toolkit agreement](https://docs.nvidia.com/cuda/eula/index.html) and [cuDNN agreement](https://docs.nvidia.com/deeplearning/cudnn/latest/reference/eula.html). Both restrict redistribution and prohibit imposing open-source licensing obligations on the SDK. The project license grants no rights to redistribute NVIDIA software. CPU mode works without these libraries.

## Media tools

The application runs `ffmpeg` and `ffprobe` as external processes. [FFmpeg licensing](https://ffmpeg.org/legal.html) depends on its build. The default license is LGPL-2.1-or-later. Enabling GPL components such as [libx264](https://github.com/FFmpeg/FFmpeg/blob/master/LICENSE.md) for H.264 encoding makes the build subject to the GPL. FFmpeg marks builds configured with `--enable-nonfree` as unredistributable. The subtitle renderer [libass](https://github.com/libass/libass/blob/master/COPYING) uses the ISC license.

Check `ffmpeg -L` and `ffmpeg -buildconf` for the installed executable. [PyAV wheels](https://pyav.org/docs/stable/overview/installation.html) and Qt Multimedia may use other builds of FFmpeg. Their bundled codecs and libraries have separate notices.

## Repackaging

The launchers request package version ranges. This list identifies principal components and selected dependencies. It does not cover every platform-specific wheel, transitive dependency or codec. Before distributing a packaged application, review the exact files, licenses, notices and corresponding source requirements for that build, including any weights or cached packages you add.

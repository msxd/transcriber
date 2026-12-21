# Video Transcriber

Turn a local audio or video recording into a timestamped transcript on Windows, Linux or WSL. Use the desktop editor to review speech against the waveform, correct speaker labels and export subtitles. A command-line interface is also available.

## Requirements

- 64-bit Python 3.10 or newer with `pip` and `venv`. Choose a version with binary wheels available for the packages you need. Python 3.12 is a good starting point.
- [FFmpeg and ffprobe](https://ffmpeg.org/download.html) on `PATH` for media processing. Alternatively, set `VIDEO_TRANSCRIBER_FFMPEG_DIR` to the directory containing both programs. Burning subtitles into video requires the `ass` filter and `libx264` encoder.
- A CPU is sufficient. Optional GPU acceleration needs a compatible NVIDIA driver, cuBLAS 12 and cuDNN 9. The application can install the two libraries with your approval and falls back to CPU if CUDA fails.
- Internet access for any missing Python packages and model downloads. The GUI and recognition engine use separate virtual environments. You can edit existing transcripts without installing speech models.

Download and extract the source archive or clone the repository. Keep `tools/`, `locales/` and the icon together. Run the following commands from the project root.

## Windows

Install 64-bit Python and FFmpeg, then open PowerShell in the extracted folder.

```powershell
.\tools\setup.bat check
.\tools\setup.bat gui
.\tools\gui.bat
```

The first command reports what is installed without downloading anything. The second offers to install the interface and player. To select a specific Python installation, set `VIDEO_TRANSCRIBER_PYTHON` to the full path of `python.exe` before setup.

Use `.\tools\setup.bat shortcut` to create a local shortcut after GUI setup. For the terminal wizard, run `.\tools\transcribe.bat`. Recognition packages are offered when needed. You can also install them in advance with `.\tools\setup.bat recognition` and optionally `.\tools\setup.bat cuda`.

## Linux and WSL

On Ubuntu, install the prerequisites and start the GUI.

```bash
sudo apt install python3 python3-venv python3-pip ffmpeg
./tools/gui.sh
```

The GUI needs a desktop session or WSLg. The first launch offers to install PySide6 Essentials. For playback, install PySide6 Addons when prompted in the editor. If Qt cannot start, run `QT_DEBUG_PLUGINS=1 ./tools/gui.sh`. On Ubuntu, check `libwayland-client0`, `libxkbcommon0`, `libegl1` and `libgl1` for Wayland or `libxcb-cursor0` and `libxkbcommon-x11-0` for X11.

For the terminal wizard, run `./tools/transcribe.sh`. If an archive lost the executable bits, run `chmod +x tools/gui.sh tools/transcribe.sh` first.

## First transcript

1. The interface starts in Russian. Open **Настройки → Общие → Язык интерфейса**, select **English** or **Українська**, save and restart. This setting is independent of the speech language. Terminal prompts are in Russian.
2. Select a recording in **Transcription**. The application checks its first audio track. By default it creates a project under `~/Video Transcriber/Projects` and copies the recording into it. Change this under **Settings → Projects** before selecting a file if space is limited.
3. Start with `small`, automatic language detection and CPU. Choose **Check and start**. Review the download estimate and confirm. The model alone is about 486 MB. Alternatives are `large-v3-turbo` (1.62 GB) and `large-v3` (3.09 GB).
4. Open the result in the editor. Double-click a timed word to seek, drag segment boundaries, or transcribe a selected interval again. Edits are saved in `project.sqlite`. Each new transcription creates a project version.
5. Export TXT, SRT, WebVTT or styled ASS subtitles. You can also add a subtitle track to MP4 or MKV, or burn captions into a new video. Check the project’s `exports/` folder for results.

Optional speaker grouping uses WeSpeaker (about 27 MB). You can name or merge speakers, save local voice profiles and review suggested matches. For overlapping speech, install MossFormer2 (245 MB) under **Settings → Models** and use **Transcribe again** on a short selection. Separation is experimental. Check the words, timing and speaker assignments before sharing.

The editor and TXT exports use the interface language for numbered labels such as `Speaker 1`. You can open older TXT files and projects in any interface language. The application recognizes the same speaker number across languages and preserves personal names. The command line still uses Russian labels by default.

## Command line

On Windows, replace `./tools/transcribe.sh` with `.\tools\transcribe.bat`. Substitute your own recording path.

```bash
./tools/transcribe.sh --help
./tools/transcribe.sh "recording.mp4" --device cpu --speakers auto --output-dir ./results
```

This writes `recording.txt` and `recording.speakers.txt`. Set `--speakers 2` for two expected voices, or omit the option to skip speaker grouping. Use `--language auto`, `en`, `uk` or `ru`. Run `--terms` by itself to edit the shared vocabulary. Use `--name-speakers` with a `*.speakers.txt` file to review labels and save a separate copy.

To resume, use the same recording, model, language, vocabulary and cache directory. Completed ten-minute chunks are reused. Speaker analysis restarts from the beginning. Use a fresh output folder to preserve previous results. `--yes` approves downloads and installations. Overwriting existing results requires separate approval with `--overwrite` in file mode.

## Offline use and privacy

Recognition and editing run locally. Package and model downloads contact external services. After installing the required packages and caching the models, use `--offline` for the CLI or set `HF_HUB_OFFLINE=1` before launching. A Hugging Face token is optional. Keep tokens, recordings, voice profiles, project databases, logs and transcript caches private.

| Data | Windows default | Linux / WSL default |
| --- | --- | --- |
| Virtual environments | `%LOCALAPPDATA%\video-transcriber` | `~/.local/share/video-transcriber` |
| Settings, vocabulary and voice library | `%LOCALAPPDATA%\video-transcriber\config` | `~/.config/video-transcriber` |
| Transcript chunks | `%LOCALAPPDATA%\video-transcriber\cache` | `./.video-transcriber-cache` |
| Model cache | `%USERPROFILE%\.cache\huggingface\hub` | `~/.cache/huggingface/hub` |

Override the recognition environment, configuration, transcript cache and model cache with `VIDEO_TRANSCRIBER_VENV`, `VIDEO_TRANSCRIBER_CONFIG_DIR`, `VIDEO_TRANSCRIBER_CACHE_DIR` and `HF_HUB_CACHE`. Other applications may share the model cache.

## Development

```bash
python3 -B tools/i18n.py --check
python3 -B -m unittest discover -s tests
```

Some tests require optional dependencies. On headless Linux, set `QT_QPA_PLATFORM=offscreen` and run the suite with an interpreter that has PySide6 for the GUI tests. See the [translation guide](locales/README.md) to add a language.

## License

Video Transcriber is licensed under the [GNU Affero General Public License, version 3 only](LICENSE) (`AGPL-3.0-only`). See [third-party notices](THIRD_PARTY_NOTICES.md) for the icon’s origin and the separate terms of external software and model weights.

"""Спільна розбивка титрів, експорт і фонові завдання FFmpeg."""

from dataclasses import dataclass, replace
import html
import json
from pathlib import Path
import re
import subprocess
import tempfile
from threading import Lock

from i18n import display_speaker, t
from editor import Line, Style, Word, timestamp
import host
import separation
import transcribe as tr


@dataclass(frozen=True)
class Cue:
    start: int
    end: int
    text: str
    words: tuple[Word, ...]
    speaker: str = ""

    def active(self, ms):
        return next(iter(self.active_words(ms)), None)

    def active_words(self, ms):
        return tuple(w for w in self.words if w.start <= ms < w.end)


def _rows(text, width):
    begin = end = 0
    for match in re.finditer(r"\S{1,%d}" % width, text):
        if end == 0:
            begin = match.start()
        if end > begin and match.end() - begin > width:
            yield begin, end
            begin = match.start()
        end = match.end()
    yield begin, end


def cues(lines, style=Style()):
    return _visible_cues(_raw_cues(lines, style))


def _raw_cues(lines, style):
    """До двох рядків на титр. Для довгих реплік межі беремо з часу слів, коли він є."""
    result = []
    width = min(42, 1600 // style.size)
    for line in lines:
        rows = list(_rows(line.text, width))
        blocks = [rows[i:i+2] for i in range(0, len(rows), 2)]
        # Останній короткий рядок читається краще в парі з попереднім.
        if len(blocks) > 1 and len(blocks[-1]) == 1:
            last = blocks[-1][0][0]
            if len(line.text)-last < width//2 or line.end-line.boundary(last) < 800:
                blocks[-1].insert(0, blocks[-2].pop())
        a = line.start
        for i, block in enumerate(blocks):
            b = line.end
            if i+1 < len(blocks):
                b = line.boundary(blocks[i+1][0][0])
                b = max(a + 1, min(b, line.end - (len(blocks)-i-1)))
            text = ""
            timed = []
            for begin, end in block:
                if text:
                    text += "\n"
                offset = len(text) - begin
                text += line.text[begin:end]
                for w in line.words:
                    if begin <= w.first and w.last <= end and a <= w.start < w.end <= b:
                        timed.append(replace(w, first=w.first+offset, last=w.last+offset))
            result.append(Cue(a, b, text, tuple(timed), line.speaker))
            a = b
    return result


def _visible_cues(captions):
    """Об'єднуємо одночасні голоси в один титр і для форматів без накладання, зокрема MP4."""
    if all(a.end <= b.start for a, b in zip(captions, captions[1:])):
        return captions
    edges = {}
    visible = []
    for i, cue in enumerate(captions):
        if cue.start >= cue.end:
            visible.append(cue)  # Експорт повідомить про некоректний інтервал.
            continue
        edges.setdefault(cue.start, []).append(i)
        edges.setdefault(cue.end, []).append(i)
    active = set()
    current, start = (), 0
    for ms in sorted(edges):
        active.symmetric_difference_update(edges[ms])
        # Для одного голосу, як і раніше, перевагу має пізніша репліка.
        speakers = {}
        for i in sorted(active):
            speakers[captions[i].speaker] = i
        following = tuple(speakers.values())
        if following == current:
            continue
        if current:
            words = []
            text = []
            offset = 0
            for i in current:
                cue = captions[i]
                text.append(cue.text)
                words.extend(replace(w, first=w.first+offset, last=w.last+offset,
                                     start=max(start, w.start), end=min(ms, w.end))
                             for w in cue.words if w.end > start and w.start < ms)
                offset += len(cue.text) + 1
            visible.append(Cue(start, ms, "\n".join(text), tuple(words)))
        current, start = following, ms
    return sorted(visible, key=lambda cue: cue.start)


def _ass_color(color):
    return "&H" + color[5:7] + color[3:5] + color[1:3] + "&"


def _ass_time(ms):
    centis = (ms + 5) // 10
    return f"{centis // 360000}:{centis // 6000 % 60:02}:{centis // 100 % 60:02}.{centis % 100:02}"


def _ass_escape(text):
    return text.replace("\\", "\\\u200b").replace("{", r"\{").replace("}", r"\}").replace("\n", r"\N")


def _ass(captions, style):
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1280
PlayResY: 720
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{style.font},{style.size},{_ass_color(style.color)[:-1]},&HFFFFFF,&H000000,&H000000,0,0,0,0,100,100,0,0,1,{style.outline},0,{style.position},40,40,40,1
Style: Box,{style.font},{style.size},&H70000000,&H70000000,&H70000000,&H70000000,0,0,0,0,100,100,0,0,3,6,0,{style.position},40,40,40,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    yield header
    events = []
    for cue in captions:
        if style.background:
            events.append((cue.start, f"Dialogue: 0,{_ass_time(cue.start)},{_ass_time(cue.end)},Box,,0,0,0,,"
                           f"{_ass_escape(cue.text)}\n"))
        times = {cue.start, cue.end}
        if style.highlight:
            for w in cue.words:
                times.update([w.start, w.end])
        times = sorted(times)
        for a, b in zip(times, times[1:]):
            if _ass_time(a) == _ass_time(b):
                continue
            body = ""
            pos = 0
            for w in cue.active_words(a) if style.highlight else ():
                body += (_ass_escape(cue.text[pos:w.first]) + r"{\c" + _ass_color(style.accent) + "}"
                         + _ass_escape(cue.text[w.first:w.last]) + r"{\r}")
                pos = w.last
            body += _ass_escape(cue.text[pos:])
            events.append((a, f"Dialogue: 1,{_ass_time(a)},{_ass_time(b)},Default,,0,0,0,,{body}\n"))
    for _, event in sorted(events, key=lambda item: item[0]):
        yield event


def render(lines, style, format):
    kind = format.lower().lstrip(".")
    if kind == "txt":
        labeled = any(line.speaker for line in lines)
        return "".join(f"[{timestamp(line.start)} – {timestamp(line.end)}] "
                       + (display_speaker(line.speaker) + ": " if labeled else "") + line.text + "\n" for line in lines)
    captions = _raw_cues(lines, style)
    for n, cue in enumerate(captions, 1):
        if cue.start >= cue.end or (kind == "ass" and _ass_time(cue.start) == _ass_time(cue.end)):
            raise ValueError(t("subtitles.short", number=n))
    captions = _visible_cues(captions)
    if kind == "ass":
        # На стику двох коректних титрів може утворитися інтервал коротший за точність ASS.
        visible = (c for c in captions if _ass_time(c.start) != _ass_time(c.end))
        return "".join(_ass(visible, style))
    if kind not in ("srt", "vtt"):
        raise ValueError(t("subtitles.format"))
    vtt = kind == "vtt"
    output = ["WEBVTT\n\n"] if vtt else []
    for n, cue in enumerate(captions, 1):
        span = timestamp(cue.start) + " --> " + timestamp(cue.end)
        if not vtt:
            output.append(f"{n}\n")
            span = span.replace(".", ",")
        output.append(f"{span}\n{html.escape(cue.text, quote=False)}\n\n")
    return "".join(output)


class Cancelled(Exception):
    pass


@dataclass(frozen=True)
class VoiceComparison:
    proposals: tuple[Line | None, ...]
    audio: tuple[bytes, ...]
    uncertain: bool
    segments: tuple[tuple[Line, ...], ...] = ()


class MediaTask:
    """Один процес на завдання. Скасування перериває і заблоковане читання аудіо."""

    def __init__(self):
        self.lock = Lock()
        self.cancelled = False
        self.device_info = ""
        self.process = None

    def cancel(self):
        with self.lock:
            self.cancelled = True
            if self.process:
                self.process.kill()

    def check(self):
        if self.cancelled:
            raise Cancelled()

    def run(self, media, args, cwd=None, consume=None, input_args=()):
        command = [host.media_tool("ffmpeg"), "-nostdin", "-v", "error", "-xerror", "-n",
                   "-protocol_whitelist", "file", *input_args, "-i", str(Path(media).resolve()), *args]
        return self._run(command, tr.clean_env(), cwd=cwd, consume=consume)

    def _run(self, command, env, *, cwd=None, consume=None, job=None):
        with self.lock:
            self.check()
            self.process = subprocess.Popen(command, stdin=subprocess.PIPE if job else subprocess.DEVNULL,
                                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env, cwd=cwd,
                                            **host.gui_process_options())
        try:
            with self.process as process:
                if job:
                    result = process.communicate(json.dumps(job).encode())[0]
                else:
                    result = consume(process.stdout) if consume else None
                code = process.wait()
        finally:
            with self.lock:
                self.process = None
        self.check()
        if code:
            if job and "separator" in job:
                raise ValueError(t("subtitles.separation"))
            if job:
                raise ValueError(t("subtitles.recognition"))
            raise ValueError(t("subtitles.ffmpeg"))
        return result

    def recognize(self, media, fragment, model, language, separate=False, *, device="cpu"):
        self.check()
        if not tr.PYTHON.is_file():
            raise ValueError(t("subtitles.environment"))
        if model not in tr.WHISPER_MODELS or tr.cached_model(tr.WHISPER_MODELS[model])[1]:
            raise ValueError(t("subtitles.model"))
        if device not in tr.DEVICES:
            raise ValueError(t("subtitles.device"))
        if language not in tr.LANGUAGES:
            raise ValueError(t("subtitles.language"))
        if separate and not separation.available(tr.HUB):
            raise ValueError(t("subtitles.moss"))
        left = fragment.audio_start
        duration = fragment.audio_end - left
        with tempfile.TemporaryDirectory() as tmp:
            wav = str(Path(tmp) / "fragment.wav")
            self.run(media, ["-t", str(duration / 1000), "-map", "0:a:0", "-ac", "1", "-ar", "16000",
                             "-c:a", "pcm_s16le", wav], input_args=["-ss", str(left / 1000), "-threads", "1"])
            threads = min(2, tr.THREADS)
            command = [str(tr.PYTHON), "-X", "utf8", "-B", tr.__file__, "--_worker", "fragment"]
            job = dict(wav=wav, left=left / 1000, threads=threads, model=model, language=language)
            if separate:
                job["separator"] = str(separation.model_path(tr.HUB).resolve())
            env = dict(tr.runtime_env(threads), HF_HUB_OFFLINE="1")
            marker = Path(wav).with_suffix(".device")
            try:
                output = self._run(command, env, job=dict(job, device=device))
            except ValueError:
                self.check()
                if device == "cpu" or not marker.is_file() or marker.read_text(encoding="ascii") != "cuda":
                    raise
                self.device_info = t("subtitles.cuda")
                output = self._run(command, env, job=dict(job, device="cpu"))
            else:
                actual = marker.read_text(encoding="ascii") if marker.exists() else device
                self.device_info = "Whisper · " + actual.upper()
            if separate:
                data = json.loads(output)
                proposals = []
                segments = []
                for track in data["tracks"]:
                    self.check()
                    words = [tr.Word(**word) for word in track]
                    try:
                        proposal, parts = fragment.recognition(words, language)
                    except ValueError:
                        # Тиша в одному голосі не заважає прослухати його та обрати інший.
                        proposal, parts = None, ()
                    proposals.append(proposal)
                    segments.append(parts)
                audio = tuple(path.read_bytes() for path in separation.tracks(Path(wav)))
                return VoiceComparison(tuple(proposals), audio, data["uncertain"], tuple(segments))
        proposal, parts = fragment.recognition([tr.Word(**word) for word in json.loads(output)], language)
        if len(parts) == 1:
            return proposal
        return VoiceComparison((proposal,), (), False, (parts,))

    def waveform(self, media):
        # 50 мс на пік, пам’ять не залежить від частоти дискретизації вхідного файлу.
        def collect(stream):
            peaks = bytearray()
            amplitude = bytes(abs(i-128) for i in range(256))
            while chunk := stream.read(80000):
                self.check()
                values = chunk.translate(amplitude)
                peaks.extend(max(values[i:i+400]) for i in range(0, len(values), 400))
            return peaks

        return self.run(media, ["-map", "0:a:0", "-ac", "1", "-ar", "8000", "-f", "u8", "-"],
                        input_args=["-threads", "1", "-filter_threads", "1", "-vn"], consume=collect)

    def export(self, project, target, *, burn=False):
        target = Path(target).absolute()
        if target.exists() or target.is_symlink() or target.resolve() in (
                project.media, project.transcript, project.path.resolve()):
            raise ValueError(t("subtitles.exists"))
        kind = target.suffix.lower()[1:]
        lines, style = list(project.lines), project.style
        self.check()
        # Усі проміжні файли приватні й перебувають на тій самій файловій системі.
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            output = Path(tmp) / ("output." + kind)
            if kind in ("mkv", "mp4"):
                # FFmpeg декодує HTML-сутності WebVTT перед перетворенням на mov_text.
                subs = "vtt" if kind == "mp4" and not burn else "ass"
                name = "captions." + subs
                (Path(tmp) / name).write_text(render(lines, style, subs), encoding="utf-8")
                streams = ["-map", "0:v:0", "-map", "0:a?"]
                if burn:
                    args = [*streams, "-vf", "ass=" + name, "-c:v", "libx264", "-crf", "18", "-c:a", "copy"]
                else:
                    args = ["-i", name, *streams, "-map", "1:s:0", "-c", "copy",
                            "-c:s", "mov_text" if kind == "mp4" else "ass"]
                self.run(project.media, [*args, output.name], cwd=tmp)
            else:
                output.write_text(render(lines, style, kind), encoding="utf-8")
            output.chmod(0o600)
            with self.lock:
                self.check()
                host.publish(output, target)
        return target

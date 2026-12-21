"""Локальні параметри вікна та історія проєктів. CLI не читає цей файл."""

from dataclasses import asdict, dataclass, fields, replace
import json
import os
from pathlib import Path

import i18n
from i18n import t
from editor import Style
import host
import transcribe as tr


MODELS = [(name[0].upper() + name[1:], name) for name in tr.WHISPER_MODELS]
RATES = [(f"{n:g}×", n) for n in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)]


def languages():
    return [(t("options.auto"), "auto"), (t("options.russian"), "ru"),
            (t("options.ukrainian"), "uk"), (t("options.english"), "en")]


def devices():
    return [(t("options.auto"), "auto"), ("GPU · CUDA", "cuda"), ("CPU", "cpu")]


def zooms():
    return [(t("options.seconds10"), 10000), (t("options.seconds30"), 30000),
            (t("options.minute"), 60000), (t("options.minutes5"), 300000), (t("options.all"), 0)]


def previews():
    return [
        (t("options.economy"), (480, 15)),
        (t("options.standard"), (720, 24)),
        (t("options.original"), (0, 30)),
        (t("options.audio_only"), (0, 0)),
    ]


PATHS = {
    "ffmpeg": ("VIDEO_TRANSCRIBER_FFMPEG_DIR",),
    "hub": ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HOME"),
    "cache": ("VIDEO_TRANSCRIBER_CACHE_DIR",),
}
VERSION = 1
HISTORY_LIMIT = 10


def valid_path(value):
    return (isinstance(value, str) and len(value) <= 32767 and value.isprintable()
            and Path(value).is_absolute())


def recent_paths(items):
    paths = {}
    for item in items:
        if valid_path(item) and Path(item).suffix.lower() == ".sqlite":
            path = Path(os.path.normpath(item))
            paths.setdefault(path, str(path))
            if len(paths) == HISTORY_LIMIT:
                break
    return tuple(paths.values())


@dataclass(frozen=True)
class Settings:
    output: str = ""
    projects: str = ""
    copy_media: bool = True
    ask_location: bool = False
    history: bool = True
    offline: bool = False
    model: str = "small"
    ui_language: str = "ru"
    language: str = "auto"
    device: str = "auto"
    threads: int = min(2, tr.THREADS)
    split: bool = False
    speakers: int = 0
    debug: bool = False
    debug_shutdown: bool = False
    quality: int = 0
    rate: float = 1.0
    zoom: int = 30000
    follow: bool = True
    preview: bool = True
    fragment_model: str = "small"
    fragment_language: str = "auto"
    fragment_device: str = "auto"
    style: Style = Style()
    ffmpeg: str = ""
    hub: str = ""
    cache: str = ""
    recent: tuple[str, ...] = ()

    @classmethod
    def read(cls, path):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return cls()
        if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != VERSION:
            raise ValueError(t("settings.unknown_version"))
        choices = {
            "ui_language": i18n.languages(),
            "model": tr.WHISPER_MODELS, "language": tr.LANGUAGES, "device": tr.DEVICES,
            "fragment_device": tr.DEVICES, "fragment_model": tr.WHISPER_MODELS, "fragment_language": tr.LANGUAGES,
            "threads": range(1, tr.THREADS + 1), "speakers": range(2**31),
            "quality": range(len(previews())), "rate": dict(RATES).values(),
            "zoom": [value for _, value in zooms()],
        }
        values = {}
        for name, default in vars(cls()).items():
            value = data.get(name)
            if type(value) is not type(default):
                continue
            if name in choices and value not in choices[name]:
                continue
            if name in (*PATHS, "output", "projects") and value and not valid_path(value):
                continue
            values[name] = value
        style = data.get("style")
        if isinstance(style, dict) and all(type(style.get(k)) is type(v) for k, v in vars(Style()).items()):
            try:
                if style["font"].isprintable():
                    values["style"] = Style(**style)
            except (TypeError, ValueError):
                pass
        if values.get("history", True) and isinstance(data.get("recent"), list):
            values["recent"] = recent_paths(data["recent"])
        return cls(**values)


class SettingsStore:
    def __init__(self):
        self.path = Path(os.getenv("VIDEO_TRANSCRIBER_CONFIG_DIR") or tr.CONFIG).expanduser() / "settings.json"
        self.warning = ""
        try:
            self.settings = Settings.read(self.path)
        except (OSError, ValueError, RecursionError):
            self.settings = Settings()
            self.warning = t("settings.read_failed")
        self.overrides = {key: next((name for name in names if os.getenv(name)), "")
                          for key, names in PATHS.items()}
        for key, name in (("debug_shutdown", "VIDEO_TRANSCRIBER_DEBUG_SHUTDOWN"),
                          ("preview", "VIDEO_TRANSCRIBER_NO_PREVIEW"), ("offline", "HF_HUB_OFFLINE")):
            if name in os.environ:
                self.overrides[key] = name
        self.startup = self.settings

    def activate(self):
        i18n.activate(self.startup.ui_language)
        # Лише під час запуску GUI. Обробники успадковують ті самі шляхи.
        for key, names in PATHS.items():
            value = getattr(self.startup, key)
            if value and not self.overrides[key]:
                os.environ[names[0]] = value
                if key == "hub":
                    tr.HUB = Path(value)
        if self.startup.debug_shutdown and not self.overrides.get("debug_shutdown"):
            os.environ["VIDEO_TRANSCRIBER_DEBUG_SHUTDOWN"] = "1"

    def update(self, *, settings=None, baseline=None, add=None, remove=None, clear=False):
        if self.warning and settings is None:
            return
        if self.path.parent.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
            raise ValueError(t("settings.outside"))
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Як і для словника, блокуємо окремий файл до атомарної заміни.
        with self.path.with_suffix(".lock").open("a") as lock:
            host.lock_file(lock)
            try:
                current = Settings.read(self.path)
            except (ValueError, RecursionError):
                if not self.warning:
                    raise
                current = self.settings
            target = current
            if settings is not None:
                # Інше вікно могло змінити параметри після відкриття діалогу.
                original = baseline or self.settings
                changes = {f.name: getattr(settings, f.name) for f in fields(Settings)
                           if f.name != "recent" and getattr(settings, f.name) != getattr(original, f.name)}
                target = replace(current, **changes)
            recent = current.recent
            if clear or not target.history:
                recent = ()
            elif add:
                recent = recent_paths((str(Path(add).absolute()), *recent))
            elif remove:
                recent = tuple(p for p in recent if p != str(remove))
            updated = replace(target, recent=recent)
            tr.atomic_write(self.path, json.dumps(dict(version=VERSION, **asdict(updated)),
                                                  ensure_ascii=False, indent=2) + "\n")
            self.settings = updated
            self.warning = ""

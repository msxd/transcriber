"""Створення та пошук проєктів за вихідним медіафайлом."""

from concurrent.futures import CancelledError
import hashlib
from itertools import count
import os
from pathlib import Path
import re
import shutil
from threading import Event

from i18n import t
from editor import Project, Style


def default_root():
    return Path.home() / "Video Transcriber" / "Projects"


def source_key(source):
    # У переносній копії не зберігаємо повного шляху до оригіналу.
    info = source.stat()
    identity = (os.path.normcase(str(source)), info.st_size, info.st_mtime_ns)
    return hashlib.sha256(repr(identity).encode()).hexdigest()


def matches_recording(project, source):
    if source != project.media:
        return False
    # Ключ переносної копії описує оригінал, а не файл у media/.
    if not project.source_key or source.parent == project.path.parent / "media":
        return True
    try:
        return source_key(source) == project.source_key
    except OSError:
        return False


def existing_project(folder, media, key):
    db = folder / "project.sqlite"
    if folder.is_symlink() or db.is_symlink() or not db.is_file():
        return None
    try:
        project = Project.open(db)
    except (OSError, ValueError):
        return None
    if not project.source_key:
        return None
    if project.media == media and project.media.parent == folder / "media":
        return project
    if project.source_key == key:
        if not project.media.is_file():
            raise ValueError(t("files.unavailable", path=project.media))
        return project
    return None


class MediaImport:
    def __init__(self, source, root=None, copy=True, style=Style()):
        self.source = Path(source).resolve()
        self.root = Path(root or default_root()).resolve()
        self.copy = copy
        self.style = style
        self.stopped = Event()
        self.done = self.total = 0

    def cancel(self):
        self.stopped.set()

    def check(self):
        if self.stopped.is_set():
            raise CancelledError()

    def run(self):
        self.check()
        if not self.source.is_file():
            raise ValueError(t("files.missing"))
        key = source_key(self.source)
        if self.source.parent.name == "media":
            found = existing_project(self.source.parent.parent, self.source, key)
            if found:
                return found
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        stem = self.source.stem.rstrip(" .") or "recording"
        pattern = re.compile(re.escape(os.path.normcase(stem)) + r"(?: \(\d+\))?")
        for folder in self.root.iterdir():
            self.check()
            if pattern.fullmatch(os.path.normcase(folder.name)):
                found = existing_project(folder, self.source, key)
                if found:
                    return found
        self.total = self.source.stat().st_size if self.copy else 0
        if shutil.disk_usage(self.root).free < self.total + 1024 * 1024:
            raise ValueError(t("files.space"))
        for n in count(1):
            folder = self.root / (stem if n == 1 else f"{stem} ({n})")
            try:
                folder.mkdir(mode=0o700)
                break
            except FileExistsError:
                continue
        try:
            (folder / "exports").mkdir()
            media = self.source
            if self.copy:
                (folder / "media").mkdir()
                media = folder / "media" / self.source.name
                with self.source.open("rb") as source, media.open("xb") as target:
                    while block := source.read(1024 * 1024):
                        self.check()
                        self.done += target.write(block)
                if self.done != self.total or key != source_key(self.source):
                    raise ValueError(t("files.changed"))
            self.check()
            project = Project.create(folder / "project.sqlite", media, style=self.style,
                                     source_key=key, copied=self.copy)
            self.check()
            return project
        except BaseException:
            # Тека створена ексклюзивно цим завданням.
            shutil.rmtree(folder)
            raise

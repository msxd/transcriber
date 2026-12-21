"""Локальні профілі WeSpeaker. Аудіо й дані проєкту не зберігаються."""

from collections import defaultdict
from contextlib import closing, contextmanager
from dataclasses import dataclass
import math
import os
from pathlib import Path
import sqlite3
import struct

from i18n import speaker_number, t
import transcribe as tr


MODEL = f"{tr.SPEAKER}@{tr.SPEAKER_SHA256}/v1"
VECTOR = struct.Struct("<256f")
PROFILE_SCHEMA = ("CREATE TABLE profiles (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                  "name TEXT NOT NULL, name_key TEXT NOT NULL UNIQUE, model TEXT NOT NULL, vector BLOB NOT NULL)")
MIN_MS = 1500
MAX_MS = 10000
# Консервативні евристики для пропозицій, не оцінка ймовірності.
MIN_SCORE = 0.55
MIN_MARGIN = 0.10


def profile_name(value):
    name = value.strip()
    if (not name or ":" in name or speaker_number(name)
            or not name.isprintable() or len(name) > 100):
        raise ValueError(t("profile.name"))
    return name


def normalize(vector):
    if not isinstance(vector, (list, tuple)) or len(vector) != 256:
        raise ValueError(t("profile.size"))
    if not all(isinstance(x, (float, int)) and -1e6 < x < 1e6 for x in vector):
        raise ValueError(t("profile.values"))
    norm = math.hypot(*vector)
    if norm < 1e-8:
        raise ValueError(t("profile.failed"))
    return tuple(x / norm for x in vector)


@dataclass(frozen=True)
class Profile:
    id: int
    name: str
    vector: tuple | None


class Library:
    def __init__(self, path=None):
        self.path = Path(path or tr.CONFIG / "voices.sqlite").absolute()

    @contextmanager
    def connect(self):
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            os.close(os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
            created = True
        except FileExistsError:
            created = False
            if self.path.is_symlink() or not self.path.is_file():
                raise ValueError(t("profile.file"))
        with closing(sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True, timeout=1)) as db, db:
            # Файл проєкту теж може називатися voices.sqlite. Перевіряємо схему до будь-яких змін.
            db.execute("BEGIN")
            schema = db.execute("SELECT sql FROM sqlite_master WHERE name NOT GLOB 'sqlite_*'").fetchall()
            if created and not schema:
                db.execute(PROFILE_SCHEMA)
            elif schema != [(PROFILE_SCHEMA,)]:
                raise ValueError(t("profile.database"))
            db.execute("PRAGMA secure_delete=ON")
            try:
                yield db
            except sqlite3.IntegrityError as exc:
                raise ValueError(t("library.duplicate")) from exc

    def profiles(self):
        with self.connect() as db:
            result = []
            for key, name, model, data in db.execute("SELECT id, name, model, vector FROM profiles ORDER BY name_key"):
                vector = None
                if model == MODEL and isinstance(data, bytes) and len(data) == VECTOR.size:
                    try:
                        profile_name(name)
                        vector = normalize(VECTOR.unpack(data))
                    except ValueError:
                        pass  # Залишаємо можливість видалити пошкоджений профіль.
                result.append(Profile(key, name, vector))
            return result

    def add(self, name, vector):
        name = profile_name(name)
        data = VECTOR.pack(*normalize(vector))
        with self.connect() as db:
            db.execute("INSERT INTO profiles(name, name_key, model, vector) VALUES (?, ?, ?, ?)",
                       (name, name.casefold(), MODEL, data))

    def rename(self, profile, name):
        name = profile_name(name)
        with self.connect() as db:
            if not db.execute("UPDATE profiles SET name=?, name_key=? WHERE id=? AND name=?",
                              (name, name.casefold(), profile.id, profile.name)).rowcount:
                raise ValueError(t("profile.changed"))

    def delete(self, profile):
        with self.connect() as db:
            if not db.execute("DELETE FROM profiles WHERE id=? AND name=?", (profile.id, profile.name)).rowcount:
                raise ValueError(t("profile.changed"))


def samples(lines, duration_ms, *, search=False):
    """Репліки впорядковані за початком. Враховуємо також довгі вкладені інтервали."""
    groups = defaultdict(list)
    previous_end = 0
    for i, line in enumerate(lines):
        overlap = line.start < previous_end or (i+1 < len(lines) and line.end > lines[i+1].start)
        previous_end = max(previous_end, line.end)
        if overlap or line.end - line.start < MIN_MS or (duration_ms and line.end > duration_ms):
            continue
        if not search or speaker_number(line.speaker):
            groups[line.speaker].append(line)
    if search:
        for speaker, group in groups.items():
            groups[speaker] = sorted(group, key=lambda line: line.end - line.start, reverse=True)[:5]
    return dict(groups)


def interval(line):
    length = min(line.end - line.start, MAX_MS)
    start = line.start + (line.end - line.start - length) // 2
    return start, start + length


def match(vector, profiles):
    vector = normalize(vector)
    scores = sorted(((sum(a*b for a, b in zip(vector, p.vector)), p.name)
                     for p in profiles if p.vector is not None), reverse=True)
    if scores and scores[0][0] >= MIN_SCORE and (len(scores) == 1 or scores[0][0] - scores[1][0] >= MIN_MARGIN):
        return scores[0][1]

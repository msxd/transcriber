"""Локальний проєкт редактора. Час від початку медіафайлу в цілих мілісекундах."""

from bisect import bisect_left
from collections import Counter
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, replace
from difflib import SequenceMatcher
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import subprocess

from i18n import display_speaker, speaker_number, stored_speaker, t
import host
import transcribe as tr
import voice_library


def timestamp(ms):
    return tr.ts(ms / 1000)


def milliseconds(value):
    if not re.fullmatch(r"\d{2,}:[0-5]\d:[0-5]\d\.\d{3}", value):
        raise ValueError(t("validation.time"))
    h, m, s, ms = map(int, re.split(r"[:.]", value))
    return ((h * 60 + m) * 60 + s) * 1000 + ms


@dataclass(frozen=True)
class Word:
    first: int
    last: int
    start: int
    end: int
    probability: float | None = None
    confirmed: bool = False

    def __post_init__(self):
        object.__setattr__(self, "probability", tr.word_probability(self.probability))
        if not isinstance(self.confirmed, bool):
            raise ValueError(t("validation.review"))

    def doubtful(self, threshold):
        return not self.confirmed and self.probability is not None and self.probability < threshold / 100


@dataclass(frozen=True)
class Line:
    start: int
    end: int
    text: str
    speaker: str = ""
    words: tuple[Word, ...] = ()

    def __post_init__(self):
        if not 0 <= self.start <= self.end <= 2147483647:
            raise ValueError(t("validation.bounds"))
        if not self.text.strip() or ":" in self.speaker or re.search(r"[\r\n]", self.speaker + self.text):
            raise ValueError(t("validation.text"))
        object.__setattr__(self, "speaker", display_speaker(self.speaker))
        last = 0
        for w in self.words:
            if not (last <= w.first < w.last <= len(self.text) and self.start <= w.start < w.end <= self.end):
                raise ValueError(t("validation.words"))
            last = w.last

    def words_after_edit(self, text):
        """Зберігаємо мітки цілих незмінних слів, якщо їх можна зіставити."""
        if text == self.text or not self.words:
            return self.words
        old = list(re.finditer(r"\S+", self.text))
        new = list(re.finditer(r"\S+", text))
        before, after = self.text.split(), text.split()
        counts, updated = Counter(before), Counter(after)
        shifts = {}
        for a, b, size in SequenceMatcher(None, before, after, autojunk=False).get_matching_blocks():
            for i in range(size):
                token = before[a+i]
                # Після вставки чи вилучення повтору невідомо, яке саме слово залишилось.
                if counts[token] == updated[token]:
                    shifts[a+i] = new[b+i].start() - old[a+i].start()
        result = []
        i = 0
        for w in self.words:
            while i < len(old) and old[i].end() <= w.first:
                i += 1
            if i in shifts and old[i].start() <= w.first and w.last <= old[i].end():
                result.append(replace(w, first=w.first+shifts[i], last=w.last+shifts[i]))
        return tuple(result)

    def boundary(self, offset):
        """Для поділу без слів оцінюємо лише межу реплік, не час слів."""
        if not 0 < offset < len(self.text):
            raise ValueError(t("validation.cursor"))
        before = self.text[:offset].rstrip()
        after = self.text[offset:].lstrip()
        if not before or not after:
            raise ValueError(t("validation.cursor"))
        for w in self.words:
            if w.first == len(self.text) - len(after) and w.start > self.start:
                return w.start
        for w in self.words:
            if w.last == len(before) and w.end < self.end:
                return w.end
        return self.start + round((self.end - self.start) * offset / len(self.text))

    def cut(self, first, last, start, end, speaker):
        if end <= start:
            raise ValueError(t("validation.split"))
        first += len(self.text[first:last]) - len(self.text[first:last].lstrip())
        last = first + len(self.text[first:last].rstrip())
        words = tuple(replace(w, first=w.first-first, last=w.last-first) for w in self.words
                      if first <= w.first and w.last <= last and start <= w.start and w.end <= end)
        return Line(start, end, self.text[first:last], speaker, words)


def _recognized_parts(recognized, language, start, end, speaker, *, prefix="", suffix="", leading_from=None):
    """Переводимо мітки Whisper у текст та окремі сегменти всередині заданих меж."""
    text = ""
    timed = []
    previous_end = start
    previous_segment = None
    segments = []
    for index, source in enumerate(recognized):
        a, b = round(source.start * 1000), round(source.end * 1000)
        # Whisper іноді відносить початкову тишу до першого слова фрагмента.
        leading = (index == 0 and a == leading_from and a < start
                   and start + 100 <= b <= end)
        if (not leading and not start <= (a+b)/2 < end) or not source.text.strip():
            continue
        a, b = max(start, a), min(end, b)
        token = source.text.strip()
        if text and (source.text[0].isspace() or (token[0].isalnum() and source.segment != previous_segment)):
            text += " "
        offset = len(text)
        if not segments or previous_segment != source.segment:
            segments.append(offset)
            previous_end = start
        text += token
        previous_segment = source.segment
        if previous_end <= a < b and len(token.split()) == 1:
            timed.append(Word(len(text) - len(token), len(text), a, b, source.probability))
            previous_end = b
    if not text or not any(ch.isalnum() for ch in text):
        raise ValueError(t("validation.empty"))
    if not suffix.strip():
        text = tr.russian_ending(prefix + text, language)[len(prefix):]
    proposal = Line(start, end, text, speaker, tuple(timed))
    segments.append(len(text))
    parts = tuple(_part(proposal, first, last, start, end) for first, last in zip(segments, segments[1:]))
    return proposal, parts


def _part(proposal, first, last, start, end):
    words = [w for w in proposal.words if first <= w.first and w.last <= last]
    start = words[0].start if words else start
    end = words[-1].end if words else end
    return proposal.cut(first, last, start, end, proposal.speaker)


def _selected_parts(selected, start, end):
    parts = sorted(selected, key=lambda line: line.start)
    if not parts:
        raise ValueError(t("library.select"))
    ends = {}
    for part in parts:
        if not start <= part.start < part.end <= end:
            raise ValueError(t("validation.selected"))
        if part.start < ends.get(part.speaker, 0):
            raise ValueError(t("validation.overlap"))
        ends[part.speaker] = part.end
    return parts


@dataclass(frozen=True)
class Fragment:
    line: Line
    first: int
    last: int
    start: int
    end: int

    @classmethod
    def select(cls, line, first=0, last=0):
        if line.start >= line.end:
            raise ValueError(t("validation.adjust"))
        whole = cls(line, 0, len(line.text), line.start, line.end)
        if not 0 <= first < last <= len(line.text) or not line.text[first:last].strip():
            return whole
        # Не ріжемо слово посередині. У TXT доданий форматером знак може бути поза міткою.
        tokens = [t for t in re.finditer(r"\S+", line.text) if t.start() < last and first < t.end()]
        first, last = tokens[0].start(), tokens[-1].end()
        if not line.text[:first].strip() and not line.text[last:].strip():
            return whole
        words = [w for w in line.words if first <= w.first and w.last <= last]
        if not words:
            return whole
        pos = first
        for word in words:
            if any(ch.isalnum() for ch in line.text[pos:word.first]):
                return whole
            pos = word.last
        if any(ch.isalnum() for ch in line.text[pos:last]):
            return whole
        if any(a.end > b.start for a, b in zip(line.words, line.words[1:])):
            return whole
        return cls(line, first, last, words[0].start, words[-1].end)

    def proposal(self, recognized, language):
        return self.recognition(recognized, language)[0]

    def recognition(self, recognized, language):
        """Відкидаємо слова контексту й переводимо мітки в координати цілої репліки."""
        prefix = self.line.text[:self.first]
        suffix = self.line.text[self.last:]
        before = [w for w in self.line.words if w.last <= self.first]
        pause_before = not before or self.start - before[-1].end >= 100
        proposal, parts = _recognized_parts(recognized, language, self.start, self.end, self.line.speaker,
                                            prefix=prefix, suffix=suffix,
                                            leading_from=self.audio_start if pause_before else None)
        return self.join(proposal), parts

    def join(self, part):
        """Одна заміна всередині фрази зберігає її межі та мітки сусідніх слів."""
        shift = len(part.text) - (self.last - self.first)
        text = self.line.text[:self.first] + part.text + self.line.text[self.last:]
        words = [w for w in self.line.words if w.last <= self.first]
        words.extend(replace(w, first=w.first+self.first, last=w.last+self.first) for w in part.words)
        words.extend(replace(w, first=w.first+shift, last=w.last+shift)
                     for w in self.line.words if w.first >= self.last)
        return replace(self.line, text=text, words=tuple(words))

    def part(self, proposal, first=None, last=None):
        first = self.first if first is None else first
        last = len(proposal.text) - (len(self.line.text) - self.last) if last is None else last
        return _part(proposal, first, last, self.start, self.end)

    def replacements(self, selected):
        parts = _selected_parts(selected, self.start, self.end)
        line = self.line
        if line.text[:self.first].strip():
            parts.insert(0, line.cut(0, self.first, line.start, self.start, line.speaker))
        if line.text[self.last:].strip():
            parts.append(line.cut(self.last, len(line.text), self.end, line.end, line.speaker))
        return parts

    @property
    def audio_start(self):
        return max(0, self.start - 500)

    @property
    def audio_end(self):
        return self.end + 500


@dataclass(frozen=True)
class RangeTarget:
    index: int
    line: Line
    removed: str
    remaining: tuple[Line, ...] = ()
    needs_confirmation: bool = False

    @classmethod
    def select(cls, index, line, start, end):
        if start <= line.start and line.end <= end:
            return cls(index, line, line.text)
        # Коли межа проходить усередині репліки, не вгадуємо час за довжиною тексту.
        uncertain = cls(index, line, line.text, needs_confirmation=True)
        words = line.words
        if not words or any(a.end > b.start for a, b in zip(words, words[1:])):
            return uncertain
        first, last = 0, len(line.text)
        pos = 0
        for token in re.finditer(r"\S+", line.text):
            if pos == len(words) or words[pos].first >= token.end():
                return uncertain
            offset = token.start()
            while pos < len(words) and words[pos].first < token.end():
                word = words[pos]
                if word.last > token.end() or any(ch.isalnum() for ch in line.text[offset:word.first]):
                    return uncertain
                # Whisper може повернути кілька міток поспіль без пробілу між словами.
                if word.end <= start:
                    first = word.last
                    if pos+1 == len(words) or words[pos+1].first >= token.end():
                        first = token.end()
                elif word.start >= end and last == len(line.text):
                    last = token.start() if offset == token.start() else max(first, offset)
                offset = word.last
                pos += 1
            if any(ch.isalnum() for ch in line.text[offset:token.end()]):
                return uncertain
        if pos != len(words):
            return uncertain
        remaining = []
        if first:
            remaining.append(line.cut(0, first, line.start, start, line.speaker))
        if last < len(line.text):
            remaining.append(line.cut(last, len(line.text), end, line.end, line.speaker))
        return cls(index, line, line.text[first:last].strip(), tuple(remaining))


@dataclass(frozen=True)
class TimeRange:
    start: int
    end: int
    revision: int
    version: int
    targets: tuple[RangeTarget, ...]

    @property
    def audio_start(self):
        return self.start

    @property
    def audio_end(self):
        return self.end

    def recognition(self, recognized, language):
        speakers = {target.line.speaker for target in self.targets}
        speaker = speakers.pop() if len(speakers) == 1 else ""
        return _recognized_parts(recognized, language, self.start, self.end, speaker)

    def part(self, proposal):
        return _part(proposal, 0, len(proposal.text), self.start, self.end)

    def replacements(self, selected, indices, confirmed):
        parts = _selected_parts(selected, self.start, self.end)
        if self.targets and not indices:
            raise ValueError(t("validation.mark"))
        if not set(indices).issubset(t.index for t in self.targets):
            raise ValueError(t("validation.list"))
        for target in self.targets:
            if target.index in indices:
                if target.needs_confirmation and not confirmed:
                    raise ValueError(t("validation.confirm"))
                parts.extend(target.remaining)
            else:
                line = target.line
                if any(p.speaker == line.speaker and p.start < line.end and line.start < p.end
                       for p in selected):
                    raise ValueError(t("validation.conflict"))
                parts.append(line)
        return sorted(parts, key=lambda line: line.start)


@dataclass(frozen=True)
class Style:
    font: str = "DejaVu Sans"
    size: int = 36
    color: str = "#ffffff"
    outline: int = 2
    background: bool = False
    position: int = 2
    highlight: bool = True
    accent: str = "#79e3c9"

    def __post_init__(self):
        if (not self.font.strip() or re.search(r"[,\r\n]", self.font) or not 12 <= self.size <= 90
                or not 0 <= self.outline <= 8 or self.position not in (2, 5, 8)
                or not all(re.fullmatch("#[0-9a-fA-F]{6}", c) for c in (self.color, self.accent))):
            raise ValueError(t("validation.style"))


def read_txt(path):
    path = Path(path)
    labeled = path.name.lower().endswith(".speakers.txt")
    lines = []
    for n, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not raw.strip():
            continue
        match = re.fullmatch(rf"\[({tr.STAMP}) – ({tr.STAMP})\]\s+(.+)", raw)
        if not match:
            raise ValueError(t("validation.txt", number=n))
        start, end, text = match.groups()
        speaker = ""
        if labeled:
            speaker, sep, text = text.partition(":")
            if not sep:
                raise ValueError(t("validation.speaker", number=n))
        line = Line(milliseconds(start), milliseconds(end), text.strip(), speaker.strip())
        if lines and line.start < lines[-1].start:
            raise ValueError(t("validation.order", number=n))
        lines.append(line)
    if not lines:
        raise ValueError(t("validation.no_lines"))
    return lines


def _align(lines, words, language):
    """Звіряємо слова кешу з межами TXT, зокрема до зміни правил пунктуації."""
    pos = 0
    assigned = []
    for line in lines:
        begin = pos
        if pos >= len(words) or round(words[pos].start * 1000) != line.start:
            return None
        text = ""
        timed = []
        while pos < len(words):
            source = words[pos]
            token = source.text
            if not token.strip():
                return None
            if pos > begin and words[pos - 1].segment != source.segment and token[0].isalnum():
                text += " "
            if pos == begin:
                token = token.lstrip()
            first = len(text) + len(token) - len(token.lstrip())
            text += token
            start, end = round(source.start * 1000), round(source.end * 1000)
            # Whisper іноді повертає час цілого сегмента замість окремих слів.
            if line.start <= start < end <= line.end and len(token.split()) == 1:
                timed.append(Word(first, len(text.rstrip()), start, end, source.probability))
            pos += 1
            if end == line.end:
                if line.text == text.rstrip():
                    break
                # Імена могли об’єднати різних мовців. Знак у кінці звіряємо
                # окремо, без відновлення невідомих початкових номерів голосів.
                if line.text in (tr.russian_ending(text.rstrip(), language),
                                 tr.russian_ending(text.rstrip(), language, legacy=True)):
                    break
            if len(text.rstrip()) > len(line.text) + 1:
                return None
        else:
            return None
        assigned.append(replace(line, words=tuple(w for w in timed if w.last <= len(line.text))))
    if pos != len(words):
        return None
    return assigned


def cached_lines(media, lines, duration_ms):
    """Неоднозначний, неповний чи пошкоджений кеш не надає часу слів."""
    media = Path(media).resolve()
    if not media.is_file() or duration_ms <= 0:
        return lines
    vocabularies = {None}
    try:
        vocabularies.add(", ".join(tr.read_terms()) or None)
    except (SystemExit, OSError, UnicodeError):
        pass
    result = None
    for model in tr.WHISPER_MODELS:
        for language in tr.LANGUAGES:
            for terms in vocabularies:
                try:
                    folder = tr.cache_dir(media, language, model, terms)
                    parts = [(t, folder / f"{t:06}.json")
                             for t in range(0, math.ceil(duration_ms / 1000), tr.STEP)]
                    if not all(p.is_file() for _, p in parts):
                        continue
                    match = _align(lines, tr.load_words(parts), language)
                except (OSError, ValueError, TypeError, AttributeError, KeyError, IndexError, OverflowError):
                    continue
                if match:
                    if result is None:
                        result = match
                    elif match != result:
                        # Різні моделі можуть дати ті самі мітки, але різні оцінки.
                        for i, (a, b) in enumerate(zip(result, match)):
                            if a == b:
                                continue
                            if len(a.words) != len(b.words):
                                return lines
                            merged = []
                            for w, other in zip(a.words, b.words):
                                if replace(w, probability=other.probability) != other:
                                    return lines
                                merged.append(w if w == other else replace(w, probability=None))
                            result[i] = replace(a, words=tuple(merged))
    return result or lines


def duration(media):
    try:
        out = subprocess.check_output([host.media_tool("ffprobe"), "-v", "error", "-protocol_whitelist", "file",
                                       "-show_entries", "format=duration", "-of", "json", str(media)],
                                      env=tr.clean_env(), stderr=subprocess.DEVNULL, timeout=15,
                                      **host.gui_process_options())
        return max(0, math.ceil(float(json.loads(out)["format"]["duration"]) * 1000))
    except (OSError, ValueError, KeyError, TypeError, OverflowError, subprocess.SubprocessError):
        return 0


@dataclass(frozen=True)
class Change:
    index: int
    old: tuple[Line, ...]
    new: tuple[Line, ...]
    previous_style: Style
    style: Style


class Project:
    VERSION = 2

    def __init__(self, path, media, transcript, duration_ms, lines, style=Style(), revision=0,
                 *, source_key=None, active=0, versions=None, legacy=False):
        self.path = path
        self.media = media
        self.transcript = transcript
        self.duration_ms = duration_ms
        self.lines = lines
        self.style = style
        self.revision = revision
        self.history = []
        self.future = []
        self.source_key = source_key
        self.active = active
        self.versions = versions or {}
        self.legacy = legacy

    @property
    def exports(self):
        return self.path.parent / "exports" if self.source_key else self.path.parent

    @classmethod
    def create(cls, path, media, transcript=None, style=Style(), *, source_key=None, copied=False):
        path = Path(path).absolute()
        media = Path(media).resolve()
        if not media.is_file():
            raise ValueError(t("project.recording"))
        transcript = Path(transcript).resolve() if transcript else None
        length = duration(media)
        lines = cached_lines(media, read_txt(transcript), length) if transcript else []
        versions = {1: transcript.name} if transcript else {}
        project = cls(path, media, transcript, length, lines, style, source_key=source_key,
                      active=len(versions), versions=versions)
        location = media.relative_to(path.parent).as_posix() if copied else str(media)
        # Новий проєкт не має права замінити наявний файл, навіть через симлінк.
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
        try:
            with closing(project._connect()) as db, db:
                db.execute("BEGIN")
                db.execute("CREATE TABLE project (id INTEGER PRIMARY KEY, version, revision, media, transcript, "
                           "duration_ms, style, source_key, active)")
                db.execute("INSERT INTO project VALUES(1, ?, 0, ?, ?, ?, ?, ?, ?)",
                           (cls.VERSION, location, str(transcript) if transcript else None, length,
                            json.dumps(asdict(style)), source_key, project.active))
                project._version_tables(db)
                project._write(db, 0, lines, project.active)
        except Exception:
            path.unlink(missing_ok=True)
            raise
        return project

    def _version_tables(self, db):
        db.execute("CREATE TABLE versions (id INTEGER PRIMARY KEY, title TEXT NOT NULL)")
        db.executemany("INSERT INTO versions VALUES(?, ?)", self.versions.items())
        db.execute("CREATE TABLE lines (version_id INTEGER, id INTEGER, start, end, text, speaker, words, "
                   "PRIMARY KEY(version_id,id))")

    @classmethod
    def open(cls, path):
        path = Path(path).resolve(strict=True)
        try:
            with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
                db.execute("BEGIN")
                version, rev, media, txt, length, style = db.execute(
                    "SELECT version, revision, media, transcript, duration_ms, style FROM project WHERE id=1"
                ).fetchone()
                if version == 1:
                    key, active, versions = None, 1, {1: Path(txt).name}
                elif version == cls.VERSION:
                    key, active = db.execute("SELECT source_key, active FROM project WHERE id=1").fetchone()
                    versions = dict(db.execute("SELECT id, title FROM versions ORDER BY id"))
                else:
                    raise ValueError(t("project.version"))
                lines = cls._read(db, active if version != 1 else None)
                if not isinstance(length, int) or not isinstance(rev, int):
                    raise ValueError(t("project.corrupt"))
                if versions and (active not in versions or not lines) or not versions and (active or lines):
                    raise ValueError(t("project.active"))
                media = Path(media)
                if not media.is_absolute() and media.parent != Path("media"):
                    raise ValueError(t("project.path"))
                return cls(path, path.parent / media, Path(txt) if txt else None, length, lines,
                           Style(**json.loads(style)), rev, source_key=key, active=active,
                           versions=versions, legacy=version == 1)
        except (TypeError, AttributeError, sqlite3.Error, json.JSONDecodeError) as exc:
            raise ValueError(t("project.open")) from exc

    def _connect(self):
        return sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True, timeout=1)

    @staticmethod
    def _read(db, version):
        query = "SELECT start, end, text, speaker, words FROM lines"
        if version is not None:
            query += " WHERE version_id=?"
        rows = db.execute(query + " ORDER BY id", (version,) if version is not None else ())
        return [Line(a, b, text, speaker, tuple(Word(**w) for w in json.loads(words)))
                for a, b, text, speaker, words in rows]

    @staticmethod
    def _write(db, index, lines, version):
        db.executemany("INSERT OR REPLACE INTO lines VALUES (?, ?, ?, ?, ?, ?, ?)",
                       ((version, i, line.start, line.end, line.text, stored_speaker(line.speaker),
                         json.dumps([asdict(w) for w in line.words])) for i, line in enumerate(lines, index)))

    @contextmanager
    def _transaction(self):
        with closing(self._connect()) as db, db:
            updated = db.execute("UPDATE project SET revision=revision+1 WHERE id=1 AND revision=?", (self.revision,))
            if updated.rowcount != 1:
                raise ValueError(t("project.changed"))
            if self.legacy:
                # Перше збереження мігрує старий TXT-проєкт у тій самій транзакції.
                db.execute("ALTER TABLE project ADD COLUMN source_key")
                db.execute("ALTER TABLE project ADD COLUMN active INTEGER DEFAULT 1")
                db.execute("UPDATE project SET version=? WHERE id=1", (self.VERSION,))
                db.execute("ALTER TABLE lines RENAME TO old_lines")
                self._version_tables(db)
                db.execute("INSERT INTO lines SELECT 1,id,start,end,text,speaker,words FROM old_lines")
                db.execute("DROP TABLE old_lines")
            yield db
        self.legacy = False
        self.revision += 1

    def import_txt(self, path):
        # Фоновий імпорт не змінює об’єкт, який ще показує редактор.
        project = Project.open(self.path)
        if self.revision != project.revision:
            raise ValueError(t("project.changed"))
        lines = cached_lines(self.media, read_txt(path), self.duration_ms)
        project.add_version(lines, path.name)
        return project

    def add_version(self, lines, title):
        lines = list(lines)
        if not lines or any(a.start > b.start for a, b in zip(lines, lines[1:])):
            raise ValueError(t("project.lines"))
        version = max(self.versions, default=0) + 1
        with self._transaction() as db:
            db.execute("INSERT INTO versions VALUES (?, ?)", (version, title))
            self._write(db, 0, lines, version)
            db.execute("UPDATE project SET active=? WHERE id=1", (version,))
        self.versions[version] = title
        self._activate(version, lines)

    def switch_version(self, version):
        if version == self.active:
            return
        if version not in self.versions:
            raise ValueError(t("project.missing"))
        with self._transaction() as db:
            lines = self._read(db, version)
            if not lines:
                raise ValueError(t("project.empty"))
            db.execute("UPDATE project SET active=? WHERE id=1", (version,))
        self._activate(version, lines)

    def _activate(self, version, lines):
        self.active, self.lines = version, lines
        self.history.clear()
        self.future.clear()

    def _apply(self, change, reverse=False):
        i = change.index
        old, new = (change.new, change.old) if reverse else (change.old, change.new)
        style = change.previous_style if reverse else change.style
        with self._transaction() as db:
            db.execute("UPDATE project SET style=? WHERE id=1", (json.dumps(asdict(style)),))
            if len(old) != len(new):
                db.execute("DELETE FROM lines WHERE version_id=? AND id>=?", (self.active, i))
                self._write(db, i, [*new, *self.lines[i+len(old):]], self.active)
            else:
                self._write(db, i, new, self.active)
        self.lines[i:i+len(old)] = new
        self.style = style
        return i

    def _change(self, i, count, *new, style=None):
        # Під час поділу довгої репліки коротка вкладена може опинитися між її частинами.
        if len(new) > count:
            stop = i + count
            while stop < len(self.lines) and self.lines[stop].start < new[-1].start:
                stop += 1
            new = tuple(sorted((*new, *self.lines[i+count:stop]), key=lambda line: line.start))
            count = stop - i
        change = Change(i, tuple(self.lines[i:i+count]), new, self.style, style or self.style)
        if change.new != change.old or change.style != self.style:
            self._apply(change)
            self.history.append(change)
            del self.history[:-100]
            self.future.clear()
        return i

    def undo(self):
        if self.history:
            i = self._apply(self.history[-1], reverse=True)
            self.future.append(self.history.pop())
            return i

    def redo(self):
        if self.future:
            i = self._apply(self.future[-1])
            self.history.append(self.future.pop())
            return i

    def set_style(self, style):
        return self._change(0, 0, style=style)

    def _replace_line(self, index, updated):
        # Після зміни початку репліка може перейти через репліки інших голосів.
        target = index
        while target and self.lines[target-1].start > updated.start:
            target -= 1
        while target+1 < len(self.lines) and self.lines[target+1].start < updated.start:
            target += 1
        first, last = sorted((index, target))
        lines = self.lines[first:last+1]
        lines.pop(index-first)
        lines.insert(target-first, updated)
        self._change(first, len(lines), *lines)
        return target

    def edit(self, index, *, text=None, speaker=None, start=None, end=None):
        line = self.lines[index]
        text = line.text if text is None else text
        speaker = line.speaker if speaker is None else display_speaker(speaker.strip())
        a = line.start if start is None else start
        b = line.end if end is None else end
        if (a, b) != (line.start, line.end):
            if a >= b:
                raise ValueError(t("project.end"))
            for i, other in enumerate(self.lines):
                if i == index or other.speaker != speaker:
                    continue
                if (i < index and a < min(line.start, other.end)) or (
                        i > index and b > max(line.end, other.start)):
                    raise ValueError(t("project.overlap"))
            if self.duration_ms and b > max(line.end, self.duration_ms):
                raise ValueError(t("project.duration"))
        words = tuple(w for w in line.words_after_edit(text) if a <= w.start and w.end <= b)
        return self._replace_line(index, Line(a, b, text, speaker, words))

    def doubtful_words(self, threshold):
        return [(i, w) for i, line in enumerate(self.lines) for w in line.words if w.doubtful(threshold)]

    def confirm_word(self, index, word):
        line = self.lines[index]
        if word not in line.words or word.probability is None:
            raise ValueError(t("project.word"))
        words = tuple(replace(w, confirmed=True) if w == word else w for w in line.words)
        return self._change(index, 1, replace(line, words=words))

    def apply_fragment(self, index, revision, fragment, proposal):
        if revision != self.revision or not 0 <= index < len(self.lines) or self.lines[index] != fragment.line:
            raise ValueError(t("project.line"))
        if isinstance(proposal, Line):
            return self._change(index, 1, proposal)
        selected = tuple(proposal)
        parts = fragment.replacements(selected)
        if len(parts) == 1:
            return self._replace_line(index, parts[0])
        self._change(index, 1, *parts)
        first = min(selected, key=lambda line: line.start)
        return next(i for i in range(index, len(self.lines)) if self.lines[i] is first)

    def time_range(self, start, end):
        if not self.active:
            raise ValueError(t("document.required"))
        limit = self.duration_ms or max((line.end for line in self.lines), default=0)
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= limit:
            raise ValueError(t("project.interval"))
        targets = tuple(RangeTarget.select(i, line, start, end) for i, line in enumerate(self.lines)
                        if line.start < end and start < line.end and line.start < line.end)
        return TimeRange(start, end, self.revision, self.active, targets)

    def apply_range(self, fragment, selected, indices, confirmed=False):
        if fragment != self.time_range(fragment.start, fragment.end):
            raise ValueError(t("document.changed"))
        selected = tuple(selected)
        parts = fragment.replacements(selected, set(indices), confirmed)
        # Вкладені репліки можуть починатися до інтервалу. Зберігаємо їхній порядок при записі.
        first = bisect_left(self.lines, fragment.start, key=lambda line: line.start)
        if fragment.targets:
            first = min(first, fragment.targets[0].index)
        stop = bisect_left(self.lines, fragment.end, key=lambda line: line.start)
        affected = {target.index for target in fragment.targets}
        parts.extend(self.lines[i] for i in range(first, stop) if i not in affected)
        order = {id(self.lines[i]): i for i in range(first, stop)}
        for target in fragment.targets:
            for remainder in target.remaining:
                order[id(remainder)] = target.index
        parts.sort(key=lambda line: (line.start, order.get(id(line), stop)))
        focus = min(selected, key=lambda line: line.start)
        index = first + next(i for i, line in enumerate(parts) if line is focus)
        self._change(first, stop-first, *parts)
        return index

    def apply_voice_names(self, revision, names):
        if revision != self.revision:
            raise ValueError(t("project.voices"))
        if any(not speaker_number(key) for key in names):
            raise ValueError(t("project.numbered"))
        names = {key: voice_library.profile_name(name) for key, name in names.items()}
        return self.rename_speakers(names)

    def rename_speakers(self, names):
        names = {display_speaker(key): name for key, name in names.items()}
        indices = [i for i, line in enumerate(self.lines) if line.speaker in names]
        if not indices:
            return None
        first, last = indices[0], indices[-1]
        updated = [replace(line, speaker=names[line.speaker]) if line.speaker in names else line
                   for line in self.lines[first:last+1]]
        return self._change(first, len(updated), *updated)

    def split(self, index, offset):
        line = self.lines[index]
        mid = line.boundary(offset)
        return self._change(index, 1, line.cut(0, offset, line.start, mid, line.speaker),
                            line.cut(offset, len(line.text), mid, line.end, line.speaker))

    def assign(self, index, first, last, speaker):
        line = self.lines[index]
        if not (0 <= first < last <= len(line.text)) or not line.text[first:last].strip():
            raise ValueError(t("project.selection"))
        parts = []
        a, b = line.start, line.end
        if line.text[:first].strip():
            a = line.boundary(first)
            parts.append(line.cut(0, first, line.start, a, line.speaker))
        if line.text[last:].strip():
            b = line.boundary(last)
        parts.append(line.cut(first, last, a, b, speaker.strip()))
        if line.text[last:].strip():
            parts.append(line.cut(last, len(line.text), b, line.end, line.speaker))
        return self._change(index, 1, *parts)

    def merge(self, index):
        if index+1 >= len(self.lines):
            raise ValueError(t("project.last"))
        left, right = self.lines[index:index+2]
        offset = len(left.text) + 1
        words = left.words + tuple(replace(w, first=w.first+offset, last=w.last+offset) for w in right.words)
        return self._change(index, 2, Line(left.start, max(left.end, right.end), left.text + " " + right.text,
                                           left.speaker, words))

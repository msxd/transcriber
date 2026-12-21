"""Каталоги інтерфейсу. Працює також у процесах без Qt."""

import argparse
from collections import Counter
from functools import lru_cache
import json
import os
from pathlib import Path
import re
from string import Formatter
import warnings


LOCALES = Path(__file__).resolve().parents[1] / "locales"
WORKER_LANGUAGE = "_VIDEO_TRANSCRIBER_UI_LANGUAGE"
BUILTIN = ("en", "ru", "uk")
# Ці підписи вже трапляються у файлах, навіть якщо каталог видалили.
SPEAKER_PREFIXES = frozenset(("Собеседник", "Speaker", "Співрозмовник"))
EXPORT_MASKS = {
    "export.text": "txt", "export.ass": "ass",
    "export.mp4": "mp4", "export.mkv": "mkv",
    "export.burn_mp4": "mp4", "export.burn_mkv": "mkv",
}
_language = None


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key}")
        result[key] = value
    return result


def parameters(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("expected non-empty text")
    text.encode("utf-8")
    names = set()
    for _, name, spec, conversion in Formatter().parse(text):
        if name is not None:
            if not name.isidentifier() or spec or conversion:
                raise ValueError("only simple named placeholders are allowed")
            names.add(name)
    return names


def read_catalog(path):
    if not re.fullmatch(r"[a-z]{2,3}(?:-[a-zA-Z0-9]+)*", path.stem):
        raise ValueError("invalid language code")
    catalog = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_keys)
    if not isinstance(catalog, dict) or not isinstance(catalog.get("messages"), dict):
        raise ValueError("expected a messages object")
    name = catalog.get("name")
    if not isinstance(name, str) or not name.strip() or not name.isprintable():
        raise ValueError("expected a language name")
    return name.strip(), catalog["messages"]


def normalize_filter(text):
    # QFileDialog повертає підпис із пробілами, згорнутими за QString::simplified.
    return " ".join(text.split())


def load(directory, *, warn=False):
    names, catalogs, damaged, errors = {}, {}, [], []

    def invalid(message):
        errors.append(message)
        if warn:
            warnings.warn(message, RuntimeWarning)

    for path in sorted(directory.glob("*.json")):
        try:
            name, messages = read_catalog(path)
        except (OSError, ValueError, RecursionError) as exc:
            damaged.append(path.name)
            errors.append(f"{path.name}: {exc}")
            continue
        names[path.stem] = name
        catalogs[path.stem] = messages
        for key, text in list(messages.items()):
            try:
                parameters(text)
                if key == "speakers.label":
                    if (not text.isprintable() or not re.fullmatch(r"[^:{}]+ \{number\}", text)
                            or text != normalize_filter(text)):
                        raise ValueError("expected a speaker label like 'Speaker {number}'")
                if key in EXPORT_MASKS:
                    label = normalize_filter(text)
                    if ";;" in label or not label.endswith(f" (*.{EXPORT_MASKS[key]})"):
                        raise ValueError("invalid export filter")
                    messages[key] = label
            except ValueError as exc:
                invalid(f"{path.name}: {key}: {exc}")
                del messages[key]

    for code in BUILTIN:
        if code not in catalogs and f"{code}.json" not in damaged:
            damaged.append(f"{code}.json")
            errors.append(f"{code}.json: missing file")

    # Один помилковий переклад, навіть англійський, не відкидає два справні.
    signatures = {}
    for code in BUILTIN:
        for key, text in catalogs.get(code, {}).items():
            signatures.setdefault(key, Counter())[frozenset(parameters(text))] += 1
    reference = (catalogs.get("en") or catalogs.get("ru") or catalogs.get("uk", {})).copy()
    if not reference:
        errors.append("No reference messages")
    expected = {key: counts.most_common(1)[0] for key, counts in signatures.items()}
    for code, messages in catalogs.items():
        for key in sorted(reference.keys() - messages.keys()):
            errors.append(f"{code}.json: missing {key}")
        for key in sorted(messages.keys() - reference.keys()):
            errors.append(f"{code}.json: unknown {key}")
        for key in sorted(expected.keys() & messages.keys()):
            fields, votes = expected[key]
            if parameters(messages[key]) != fields:
                invalid(f"{code}.json: {key}: expected placeholders {sorted(fields)}")
                if votes >= 2:
                    del messages[key]

    # Спершу звіряємо повні пари, потім переклад із резервним підписом.
    for ext in ("mp4", "mkv"):
        track, burn = f"export.{ext}", f"export.burn_{ext}"
        for code, messages in catalogs.items():
            if track in messages and messages[track] == messages.get(burn):
                invalid(f"{code}.json: duplicate filters {track} and {burn}")
                del messages[track], messages[burn]
        for key, other in ((track, burn), (burn, track)):
            fallback = next((catalogs[c][other] for c in BUILTIN if other in catalogs.get(c, {})), None)
            for code, messages in catalogs.items():
                if key in messages and other not in messages and messages[key] == fallback:
                    invalid(f"{code}.json: {key} duplicates fallback {other}")
                    del messages[key]
    return names, catalogs, damaged, errors


@lru_cache(maxsize=1)
def _catalogs():
    names, catalogs, damaged, errors = load(LOCALES, warn=True)
    if damaged:
        warnings.warn("Skipped language files: " + ", ".join(damaged), RuntimeWarning)
    prefixes = SPEAKER_PREFIXES.union(messages["speakers.label"].removesuffix(" {number}")
                                      for messages in catalogs.values() if "speakers.label" in messages)
    return names, catalogs, damaged, prefixes


def languages():
    return _catalogs()[0]


def damaged_files():
    return _catalogs()[2]


def activate(code):
    global _language
    available = languages()
    _language = code if code in available else ("ru" if "ru" in available else "en")


def current_language():
    return _language or "ru"


def activate_worker():
    code = os.getenv(WORKER_LANGUAGE)
    if code:
        activate(code)


def t(key, **values):
    catalogs = _catalogs()[1]
    for code in (current_language(), *BUILTIN):
        text = catalogs.get(code, {}).get(key)
        if text is not None and parameters(text) == values.keys():
            return text.format(**values)
    return key


def shared(key, cli, **values):
    # CLI не читає налаштувань і файлів перекладу, навіть коли їх немає поруч.
    if _language is None:
        return cli.format(**values)
    return t(key, **values)


def speaker_prefixes():
    return SPEAKER_PREFIXES if _language is None else _catalogs()[3]


def speaker_number(name, *, strict=True):
    prefix, _, number = name.rpartition(" ")
    if prefix not in speaker_prefixes() or not number.isdecimal():
        return None
    # Під час введення імен відхиляємо також «Собеседник 0» та «Speaker 01».
    if strict and (not number.isascii() or number.startswith("0")):
        return None
    return number


def speaker_label(number):
    label = shared("speakers.label", "Собеседник {number}", number=number)
    # Навіть зі старими каталогами не можна втратити номер під час експорту.
    return f"Speaker {number}" if label == "speakers.label" else label


def display_speaker(name):
    number = speaker_number(name)
    return speaker_label(number) if number else name


def stored_speaker(name):
    # Старі версії редактора розпізнають у SQLite тільки цей формат.
    number = speaker_number(name)
    return f"Собеседник {number}" if number else name


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check GUI translation files.")
    parser.add_argument("--check", action="store_true", required=True)
    parser.parse_args()
    names, catalogs, damaged, errors = load(LOCALES)
    for error in errors:
        print(error)
    if errors:
        raise SystemExit(1)
    print(f"OK: {len(names)} languages, {len(catalogs['en'])} messages")

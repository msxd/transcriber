"""Одноразове перенесення вибраних локальних моделей і словника без мережі."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile

import host
import transcribe as tr


MODELS = {**tr.WHISPER_MODELS, "speakers": tr.SPEAKER}
MANIFEST = "sha256.json"


def digest(path):
    with path.open("rb") as stream:
        checksum = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
        return checksum.hexdigest()


def copy_verified(source, target, expected):
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temp:
        partial = Path(temp.name)
        try:
            with source.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    temp.write(chunk)
            temp.close()
            if digest(partial) != expected:
                raise ValueError(f"Не совпадает SHA-256: {source.name}")
            host.publish(partial, target)
        finally:
            partial.unlink(missing_ok=True)


def snapshot_name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", value):
        raise ValueError("Некорректное имя версии модели.")
    return value


def export_bundle(folder):
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    manifest = {}
    for key, repo in MODELS.items():
        path, missing = tr.cached_model(repo)
        if missing:
            print(f"{key}: нет полной модели, пропуск.")
            continue
        print(f"{key}: копирование с проверкой SHA-256…", flush=True)
        manifest[key] = {"revision": snapshot_name(path.name), "files": {}}
        hub = tr.HUB.resolve(strict=True)
        root = hub / ("models--" + repo.replace("/", "--"))
        if path.resolve() != root / "snapshots" / path.name:
            raise ValueError(f"Неожиданная ссылка на версию {key}.")
        for name in tr.MODELS[repo]:
            # Перша ланка вказує на blobs. Сам blob може бути посиланням
            # на спільне сховище в межах тієї самої теки Hugging Face.
            entry = path / name
            if entry.is_symlink():
                first = Path(os.path.abspath(path.resolve() / entry.readlink()))
                if first.parent != root / "blobs":
                    raise ValueError(f"Неожиданная ссылка в кэше {key}: {name}")
            source = entry.resolve(strict=True)
            if not source.is_relative_to(hub) or not source.is_file():
                raise ValueError(f"Источник за пределами кэша или не файл: {name}")
            checksum = digest(source)
            copy_verified(source, folder / key / name, checksum)
            manifest[key]["files"][name] = checksum
    if tr.TERMS.is_file() and not tr.TERMS.is_symlink():
        tr.read_terms()
        manifest["terms.txt"] = digest(tr.TERMS)
        copy_verified(tr.TERMS, folder / "terms.txt", manifest["terms.txt"])
    if not manifest:
        raise ValueError("В кэше нет полных моделей и словаря.")
    tr.atomic_write(folder / MANIFEST, json.dumps(manifest, indent=2), overwrite=False)
    print("Готово:", ", ".join(manifest))


def import_bundle(folder):
    folder = folder.resolve(strict=True)
    manifest = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not manifest or manifest.keys() - MODELS.keys() - {"terms.txt"}:
        raise ValueError("Некорректный список моделей.")
    plan = []
    for key, item in manifest.items():
        if key == "terms.txt":
            if os.path.lexists(tr.TERMS):
                print("Локальный словарь уже есть, пропуск.")
                continue
            plan.append((folder / key, tr.TERMS, item))
            continue
        repo = MODELS[key]
        if not tr.cached_model(repo)[1]:
            print(f"{key}: полная модель уже есть, пропуск.")
            continue
        if (not isinstance(item, dict) or not isinstance(item.get("files"), dict)
                or item["files"].keys() != tr.MODELS[repo].keys()):
            raise ValueError(f"Некорректный список файлов {key}.")
        target = tr.HUB / ("models--" + repo.replace("/", "--")) / "snapshots" / snapshot_name(item.get("revision"))
        if not target.resolve().is_relative_to(tr.HUB.resolve()):
            raise ValueError("Папка назначения выходит за пределы кэша.")
        for name, checksum in item["files"].items():
            destination = target / name
            if os.path.lexists(destination):
                if not destination.is_file() or digest(destination) != checksum:
                    raise ValueError(f"Конфликт SHA-256 для {key}/{name}. Локальный файл сохранён.")
                continue
            plan.append((folder / key / name, destination, checksum))

    # Спочатку перевіряємо весь набір, щоб не опублікувати частину пошкодженої моделі.
    for source, _, expected in plan:
        if (source.resolve(strict=True) != source or not source.is_file() or digest(source) != expected):
            raise ValueError(f"Не совпадает SHA-256 или тип файла: {source.name}")
        if source.name == "terms.txt":
            source.read_text(encoding="utf-8")
        elif source.stat().st_size == 0:
            raise ValueError(f"Пустой файл модели: {source.name}")
    for source, destination, expected in plan:
        print(f"Копирование: {source.name}", flush=True)
        copy_verified(source, destination, expected)
    print("Скопировано файлов:", len(plan))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Перенос из локального кэша без загрузок и замены файлов.")
    parser.add_argument("mode", choices=["export", "import"])
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    try:
        with host.model_guard(tr.HUB):
            (export_bundle if args.mode == "export" else import_bundle)(args.folder)
    except (OSError, ValueError) as error:
        sys.exit(f"Ошибка переноса: {error}")

"""Локальний каталог моделей і точкове очищення спільного кешу."""

from dataclasses import dataclass
from inspect import signature
import os
from pathlib import Path
import re
import shutil
import stat
import sys

from i18n import t
import host
import separation
import transcribe as tr


MOSS = "MossFormer2"
UNSAFE = "cache.unsafe"


@dataclass(frozen=True)
class Model:
    path: Path
    size: int
    missing: int
    present: bool


def inspect(repo):
    if repo == MOSS:
        file = separation.model_path(tr.HUB)
        return Model(file, separation.SIZE, 0 if separation.available(tr.HUB) else separation.SIZE,
                     file.is_file())
    path, missing = tr.cached_model(repo)
    folder = tr.HUB / ("models--" + repo.replace("/", "--")) / "snapshots"
    return Model(path or folder, sum(tr.MODELS[repo].values()), sum(missing.values()),
                 path is not None and len(missing) < len(tr.MODELS[repo]))


def free_space():
    path = tr.HUB.absolute()
    while not path.exists() and path != path.parent:
        path = path.parent
    return shutil.disk_usage(path).free


def plain(path, directory=False):
    info = path.lstat()
    if (not (stat.S_ISDIR if directory else stat.S_ISREG)(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError(t(UNSAFE))
    return info


def blob_for(entry, root):
    # Дозволяємо лише штатний перехід зі snapshots до одного файла blobs.
    target = Path(os.path.abspath(entry.parent / entry.readlink()))
    if target.parent != root / "blobs" or not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", target.name):
        raise ValueError(t(UNSAFE))
    plain(target.parent, directory=True)
    plain(target)
    if entry.resolve(strict=True) != target:
        raise ValueError(t(UNSAFE))
    return target


def removal_plan(repo, path):
    """Не видаляємо теки, довільні файли чи дані, потрібні іншим ревізіям."""
    hub = tr.HUB.resolve(strict=True)
    if repo == MOSS:
        if path != separation.model_path(tr.HUB):
            raise ValueError(t(UNSAFE))
        target = separation.model_path(hub)
        plain(target.parent, directory=True)
        plain(target)
        files = [target]
    else:
        if repo not in tr.MODELS:
            raise ValueError(t(UNSAFE))
        root = hub / ("models--" + repo.replace("/", "--"))
        snapshots = root / "snapshots"
        snapshot = snapshots / path.name
        if (not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", path.name)
                or path.resolve(strict=True) != snapshot):
            raise ValueError(t(UNSAFE))
        for folder in (root, snapshots, snapshot):
            plain(folder, directory=True)
        files = []
        blobs = set()
        for name in tr.MODELS[repo]:
            entry = snapshot / name
            if not os.path.lexists(entry):
                continue
            if entry.is_symlink():
                blobs.add(blob_for(entry, root))
            else:
                plain(entry)
            files.append(entry)
        if blobs:
            for sibling in snapshots.iterdir():
                plain(sibling, directory=True)
                for entry in sibling.iterdir():
                    if entry in files:
                        continue
                    if entry.is_symlink():
                        blobs.discard(blob_for(entry, root))
                    else:
                        plain(entry)
            files.extend(sorted(blobs))
    if not files:
        raise ValueError(t("cache.removed"))
    plan = []
    for file in files:
        info = file.lstat()
        plan.append((file, info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns))
    return tuple(plan)


def remove(repo, path, confirmed):
    with host.model_guard(tr.HUB, exclusive=True):
        if removal_plan(repo, path) != confirmed:
            raise ValueError(t("cache.changed"))
        for file, *_ in confirmed:
            file.unlink()


def download(repo, limit):
    from huggingface_hub import hf_hub_download
    from tqdm.auto import tqdm

    if repo not in tr.MODELS or os.getenv("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes", "on"):
        sys.exit(1)
    path, missing = tr.cached_model(repo)
    if sum(missing.values()) > limit:
        sys.exit(1)
    revision = path.name if path else "main"
    token = tr.token_for_download(False)
    completed = 0

    class Progress(tqdm):
        def update(self, n=1):
            if super().update(n):
                print(completed + self.n, flush=True)

    # Старі версії huggingface_hub показують прогрес лише після кожного файла.
    options = {"tqdm_class": Progress} if "tqdm_class" in signature(hf_hub_download).parameters else {}
    for name, size in missing.items():
        file = hf_hub_download(repo_id=repo, filename=name, cache_dir=tr.HUB, revision=revision,
                               token=token, **options)
        if revision == "main":
            revision = Path(file).parent.name
        completed += size
        print(completed, flush=True)
    if tr.cached_model(repo)[1]:
        sys.exit(1)


if __name__ == "__main__":
    download(sys.argv[1], int(sys.argv[2]))

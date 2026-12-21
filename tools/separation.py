"""Локальне поділення двох голосів у фрагменті. Модель встановлюється окремо."""

import hashlib
import os
from pathlib import Path
import sys
from urllib.request import urlopen
import wave

# https://huggingface.co/mhavo/mossformer2-ss-16k-onnx
from i18n import shared

FILENAME = "mossformer2_ss_16k.onnx"
URL = "https://huggingface.co/mhavo/mossformer2-ss-16k-onnx/resolve/main/" + FILENAME
SIZE = 245120037
DIGEST = "54f956bd96736b6f8713d6d31599c31f12cfe591875768088cbe893193f7f1b6"
WINDOW = 64000
STEP = WINDOW // 2


def model_path(hub):
    return hub / "video-transcriber" / FILENAME


def available(hub):
    path = model_path(hub)
    try:
        return path.is_file() and path.stat().st_size == SIZE
    except OSError:
        return False


def copy_model(target, source=None):
    """Батьківський процес публікує тимчасовий файл лише після успішної перевірки."""
    if source is None and os.getenv("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes", "on"):
        raise ValueError(shared("separation.offline", "Автономный режим."))
    digest = hashlib.sha256()
    total = 0
    with (Path(source).open("rb") if source else urlopen(URL, timeout=30)) as stream, target.open("wb") as output:
        while chunk := stream.read(1024 * 1024):
            total += len(chunk)
            if total > SIZE:
                raise ValueError(shared("separation.size", "Неверный размер модели."))
            digest.update(chunk)
            output.write(chunk)
            print(total, flush=True)
    if total != SIZE or digest.hexdigest() != DIGEST:
        raise ValueError(shared("separation.checksum", "Проверьте файл модели и его контрольную сумму."))


def session_for(path, threads):
    import onnxruntime as ort

    with path.open("rb") as source:
        digest = hashlib.sha256()
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    if digest.hexdigest() != DIGEST:
        raise ValueError(shared("separation.corrupt", "Файл MossFormer2 повреждён."))
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def separate(samples, session):
    """Зіставляємо порядок A/B за спільними двома секундами суміжних вікон."""
    import numpy as np

    if not samples.size:
        raise ValueError(shared("separation.empty", "Пустой фрагмент."))
    output = np.zeros((2, samples.size), dtype=np.float32)
    fade = np.linspace(0, 1, STEP, dtype=np.float32)
    uncertain = False
    for start in range(0, samples.size, STEP):
        part = samples[start:start + WINDOW]
        mix = np.zeros((1, WINDOW), dtype=np.float32)
        mix[0, :part.size] = part
        voices, = session.run(["sources"], {"mix": mix})
        if voices.shape != (2, WINDOW) or not np.isfinite(voices).all():
            raise ValueError(shared("separation.result", "Неожиданный результат MossFormer2."))
        target = output[:, start:start + part.size]
        if start:
            # Кореляція різниць змінює знак, коли виходи переставлені.
            old = target[0, :STEP] - target[1, :STEP]
            new = voices[0, :STEP] - voices[1, :STEP]
            power = float(np.linalg.norm(old) * np.linalg.norm(new))
            score = float(np.dot(old, new)) / power if power > STEP * 1e-8 else 0
            if score < 0:
                voices = voices[::-1]
            uncertain |= abs(score) < .35
            target[:, :STEP] *= 1 - fade
            target[:, :STEP] += voices[:, :STEP] * fade
            target[:, STEP:] = voices[:, STEP:part.size]
        else:
            target[:] = voices[:, :part.size]
        if start + WINDOW >= samples.size:
            break
    return output, uncertain


def tracks(wav):
    return [wav, wav.with_name("voice-a.wav"), wav.with_name("voice-b.wav")]


def split_wav(wav, model, threads):
    import numpy as np

    with wave.open(str(wav), "rb") as source:
        if (source.getnchannels(), source.getframerate(), source.getsampwidth()) != (1, 16000, 2):
            raise ValueError(shared("separation.format", "Нужен монофайл 16 кГц, PCM 16 бит."))
        samples = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2").astype(np.float32) / 32768
    voices, uncertain = separate(samples, session_for(model, threads))
    for voice, path in zip(voices, tracks(wav)[1:]):
        with wave.open(str(path), "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", ""))
            stream.writeframes((voice * (32767 / max(1, np.max(np.abs(voice))))).astype("<i2").tobytes())
    return uncertain


if __name__ == "__main__":
    copy_model(Path(sys.argv[1]), *sys.argv[2:])

"""Локальна транскрипція та розпізнавання голосів."""

import argparse
from bisect import bisect_left
from dataclasses import dataclass
import getpass
import hashlib
from importlib import metadata
from itertools import groupby
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import warnings
import wave

import i18n
from i18n import shared
import host

VENV = Path(os.getenv("VIDEO_TRANSCRIBER_VENV") or host.DATA / "venv").expanduser()
PYTHON = host.python_in(VENV)
CONFIG = Path(os.getenv("VIDEO_TRANSCRIBER_CONFIG_DIR") or host.CONFIG).expanduser()
TOKEN = CONFIG / ("hf_token.dpapi" if host.WINDOWS else "hf_token")
TERMS = CONFIG / "terms.txt"
HF_HOME = Path(os.getenv("HF_HOME") or Path(os.getenv("XDG_CACHE_HOME", "~/.cache")) / "huggingface")
HUB = Path(os.getenv("HF_HUB_CACHE") or os.getenv("HUGGINGFACE_HUB_CACHE") or HF_HOME / "hub").expanduser()
WHISPER = "Systran/faster-whisper-small"
TURBO = "dropbox-dash/faster-whisper-large-v3-turbo"
LARGE = "Systran/faster-whisper-large-v3"
WHISPER_MODELS = {"small": WHISPER, "large-v3-turbo": TURBO, "large-v3": LARGE}
SPEAKER = "Wespeaker/wespeaker-voxceleb-resnet34"
SPEAKER_SHA256 = "9fea6516d7ad6bf0a76c7689f5a49b65d330fad6dde96c91bb4435ffbfe056a1"
ONNX = "voxceleb_resnet34.onnx"
MODELS = {
    WHISPER: {"config.json": 2370, "model.bin": 483546902,
              "tokenizer.json": 2203239, "vocabulary.txt": 459861},
    TURBO: {"config.json": 2260, "model.bin": 1620000000, "preprocessor_config.json": 340,
            "tokenizer.json": 2710000, "vocabulary.json": 1070000},
    LARGE: {"config.json": 2390, "model.bin": 3090000000, "preprocessor_config.json": 340,
            "tokenizer.json": 2480000, "vocabulary.json": 1070000},
    SPEAKER: {ONNX: 26500000},
}
STEP = 600
CACHE_VERSION = "words-v2"
PROMPT = "… , … . … ? … !"
WINDOW = 2.0
HOP = 0.4
SIMILARITY = 0.35
LOG = None
CHANNEL = None
THREADS = host.cpu_count()
DEVICES = ("auto", "cuda", "cpu")
LANGUAGES = ("auto", "ru", "uk", "en")
DIALOG = """
Add-Type -AssemblyName System.Windows.Forms
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$f = New-Object System.Windows.Forms.OpenFileDialog
if ($f.ShowDialog() -eq "OK") { [Console]::Write($f.FileName) }
"""


def notify(event, **fields):
    # Окремий канал для GUI. Вивід сторонніх бібліотек не є частиною протоколу.
    if CHANNEL:
        CHANNEL.write((json.dumps(dict(event=event, **fields)) + "\n").encode())
        CHANNEL.flush()


def request(event, **fields):
    notify(event, **fields)
    line = CHANNEL.readline()
    if not line:
        sys.exit(0)
    return json.loads(line)


def status(message):
    print(message)
    notify("status", message=message)


def debug(event, **fields):
    # Передаємо лише явно вибрані поля. Аргументи викликів і текст винятків можуть містити токени.
    if LOG:
        print(json.dumps(dict(time=round(time.time(), 3), event=event, **fields),
                         allow_nan=False), file=LOG, flush=True)


def start_log():
    global LOG
    folder = Path.cwd() / "logs"
    folder.mkdir(mode=0o700, exist_ok=True)
    LOG = tempfile.NamedTemporaryFile(mode="a", encoding="utf-8", dir=folder, delete=False,
                                      prefix=time.strftime("transcribe-%Y%m%d-%H%M%S-"), suffix=".jsonl")
    print("Журнал:", LOG.name)
    notify("log", path=LOG.name)
    ram = {}
    try:
        for line in ([] if host.WINDOWS else Path("/proc/meminfo").read_text().splitlines()):
            name, value = line.split(":", 1)
            if name in ("MemTotal", "MemAvailable"):
                ram[name] = int(value.split()[0])
    except (OSError, ValueError):
        pass
    debug("start", python=sys.version.split()[0], cpu_threads=THREADS, ram_kib=ram,
          cache_version=CACHE_VERSION)


def ts(seconds):
    hours, rest = divmod(round(seconds * 1000), 3600000)
    minutes, ms = divmod(rest, 60000)
    return f"{hours:02}:{minutes:02}:{ms//1000:02}.{ms%1000:03}"


def confirm(prompt):
    if CHANNEL:
        return request("confirm", message=prompt) is True
    while True:
        answer = input(prompt + " [y/N] ").strip().lower()
        if answer in ("да", "д", "yes", "y", "+", "1"):
            return True
        if answer in ("", "нет", "н", "no", "n", "-", "0"):
            return False


def choose(prompt, choices, default):
    while True:
        value = input(f"{prompt} [{default}] ").strip().lower() or str(default)
        if value in choices:
            return value
        print("Выберите один из предложенных вариантов.")


def speakers_count(value):
    if value == "auto":
        return 0
    if not value.isdecimal() or int(value) < 1:
        raise argparse.ArgumentTypeError("Укажите auto или положительное число голосов")
    return int(value)


def local_path(value):
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1]
    if not host.WINDOWS and re.match(r"^[A-Za-z]:[\\/]|^\\\\", value):
        if not shutil.which("wslpath"):
            sys.exit(shared("engine.wsl", "Нет wslpath. Укажите путь Linux, например ./file.mp4."))
        value = subprocess.check_output(["wslpath", "-u", value], text=True, env=clean_env()).rstrip("\r\n")
    return Path(value).expanduser().resolve()


def transcript_roots():
    root = Path.cwd()
    roots = [root]
    if root == Path(__file__).resolve().parents[1]:
        roots.extend(p for p in root.parent.glob("res-*") if p.is_dir() and not p.is_symlink())

    return roots


def transcript_files(roots):
    files = []
    for folder in roots:
        for directory, dirs, names in os.walk(folder):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for name in names:
                if name.startswith(".") or not name.endswith(".speakers.txt"):
                    continue
                path = Path(directory) / name
                if not path.is_symlink() and path.is_file() and os.access(path, os.R_OK):
                    files.append(path)
    files.sort(key=lambda p: (str(p).casefold(), str(p)))
    return files


def select_transcript():
    root = Path.cwd()
    roots = transcript_roots()
    while True:
        files = transcript_files(roots)
        if files:
            print("Доступные файлы с репликами:")
            for number, path in enumerate(files, 1):
                print(f"  {number}. {host.display_path(path, root)}")
        else:
            print("Файлы *.speakers.txt не найдены. Можно указать другую папку.")
        while True:
            value = input("Номер, путь к файлу или папке, Enter — Проводник, 0 — выход: ").strip()
            if value == "0":
                sys.exit(0)
            if value.isdecimal():
                if len(value) <= len(str(len(files))) and 1 <= int(value) <= len(files):
                    return files[int(value) - 1]
                print("Укажите номер из списка.")
                continue
            path = local_path(value or select_dialog())
            if path.is_dir():
                roots = [path]
                break
            if path.is_file():
                return path
            print("Файл или папка не найдены.")


def select_video():
    value = input("Путь к видео или аудио (локальный файл), Enter — Проводник: ").strip()
    return value or select_dialog()


def select_dialog():
    if not shutil.which("powershell.exe"):
        sys.exit("Проводник недоступен. Введите путь к файлу вручную.")
    value = subprocess.check_output(
        ["powershell.exe", "-NoProfile", "-STA", "-Command", DIALOG], encoding="utf-8", env=clean_env()
    ).strip()
    if not value:
        sys.exit(0)
    return value


def probe(video):
    if not video.is_file():
        sys.exit(shared("engine.missing", "Файл не найден: {path}", path=video))
    if not host.executable("ffmpeg") or not host.executable("ffprobe"):
        sys.exit(shared("engine.tools", "Установите ffmpeg с ffprobe. Проверьте PATH или VIDEO_TRANSCRIBER_FFMPEG_DIR."))
    info = json.loads(subprocess.check_output([
        host.media_tool("ffprobe"), "-protocol_whitelist", "file", "-v", "error", "-show_entries", "format=duration:stream=codec_type",
        "-of", "json", str(video),
    ], env=clean_env()))
    if not any(stream.get("codec_type") == "audio" for stream in info.get("streams", [])):
        sys.exit(shared("engine.audio", "Нет аудиодорожки"))
    try:
        duration = float(info["format"]["duration"])
    except (KeyError, TypeError, ValueError):
        sys.exit(shared("engine.duration", "Не удалось определить длительность записи."))
    if not math.isfinite(duration) or duration <= 0:
        sys.exit(shared("engine.duration", "Не удалось определить длительность записи."))
    print("Длительность", ts(duration), "• первая аудиодорожка")
    return duration


def options(argv=None):
    parser = argparse.ArgumentParser(
        prog=host.CLI_COMMAND, add_help=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        usage="%(prog)s [ФАЙЛ] [параметры]",
        description="""Локальная транскрипция аудио и видео

Режимы работы
  Без файла         Мастер выбора файла и настроек
  С файлом          Распознавание с указанными параметрами
  --terms           Словарь Whisper (+ добавить, - удалить, Enter выйти)
  --name-speakers   Подписать или объединить голоса в готовом *.speakers.txt
                    либо сразу после распознавания аудио или видео""",
        epilog="""Примеры запуска
  %(prog)s
  %(prog)s --debug
  %(prog)s --terms
  %(prog)s "meeting.mp4" --model large-v3-turbo --speakers 2
  %(prog)s "meeting.mp4" --speakers auto --name-speakers
  %(prog)s "audio.wav" --offline --device cpu --threads 2
  %(prog)s --name-speakers
  %(prog)s --name-speakers "meeting.speakers.txt"

Результаты
  meeting.txt                  Текст с таймкодами
  meeting.speakers.txt         Реплики по голосам
  meeting.named.speakers.txt   Копия после подтверждения подписей

При подписи введите имя, =1 для объединения с голосом 1 или Enter,
чтобы оставить номер. Готовый файл можно подписать без видео и моделей.""")
    modes = parser.add_argument_group("Файл и режимы")
    modes.add_argument("-h", "--help", action="help", help="Показать справку и выйти")
    modes.add_argument("video", metavar="ФАЙЛ", nargs="?", help=host.MEDIA_PATH)
    mode = modes.add_mutually_exclusive_group()
    mode.add_argument("--terms", action="store_true", help="Редактировать словарь без входного файла")
    mode.add_argument("--name-speakers", action="store_true", help="Подписать голоса. Без файла — выбор из списка")
    recognition = parser.add_argument_group("Распознавание")
    recognition.add_argument("--device", choices=DEVICES, default="auto",
                             help="По умолчанию auto. При сбое CUDA используется CPU")
    recognition.add_argument("--threads", type=int, default=min(2, THREADS), metavar="N",
                             help=f"Потоки CPU от 1 до {THREADS} (по умолчанию %(default)s)")
    recognition.add_argument("--model", choices=WHISPER_MODELS, default="small",
                             help="Модель Whisper (по умолчанию %(default)s)")
    recognition.add_argument("--language", choices=LANGUAGES, default="auto",
                             help="Язык речи (по умолчанию автоопределение)")
    recognition.add_argument("--speakers", nargs="?", const="auto", type=speakers_count,
                             metavar="N|auto", help="Разделить голоса. Без числа — автоопределение")
    output = parser.add_argument_group("Результаты, загрузки и диагностика")
    output.add_argument("--output-dir", metavar="ПАПКА", help="Папка для результатов")
    output.add_argument("--offline", action="store_true", help="Работать без скачивания моделей и пакетов")
    output.add_argument("--debug", action="store_true", help="Записать диагностику без текста в logs/")
    output.add_argument("--yes", action="store_true", help="Разрешить установку и загрузку без вопроса")
    output.add_argument("--overwrite", action="store_true", help="Разрешить замену существующих результатов")
    args = parser.parse_args(argv)
    if args.debug:
        start_log()
    if args.terms:
        if args.video:
            parser.error("Запустите --terms без файла.")
        return args, False
    if not 1 <= args.threads <= THREADS:
        parser.error(f"Укажите от 1 до {THREADS} потоков")
    args.offline |= os.getenv("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes", "on")
    wizard = not args.video
    if wizard and args.name_speakers:
        args.video = select_transcript()
    else:
        args.video = local_path(args.video or select_video())
    if args.name_speakers:
        if args.video.name.endswith(".speakers.txt"):
            if not args.video.is_file():
                parser.error("Файл с репликами не найден.")
            args.name_only = True
            return args, wizard
        if args.video.suffix.lower() == ".txt":
            parser.error("Для подписи укажите файл *.speakers.txt.")
        if args.speakers is None:
            args.speakers = 0
    args.duration = probe(args.video)
    if wizard and not args.output_dir:
        args.output_dir = input(f"Папка результата [{Path.cwd()}] ").strip()
    output = local_path(args.output_dir or ".")
    if not output.exists():
        if (wizard or CHANNEL) and not confirm(shared("engine.create", "Создать папку {folder}?", folder=output)):
            sys.exit(0)
        output.mkdir(parents=True)
    if not output.is_dir() or not os.access(output, os.W_OK | os.X_OK):
        sys.exit(shared("engine.write", "Папка недоступна для записи: {folder}", folder=output))
    free = shutil.disk_usage(output).free
    print(f"Свободно в {output}: {free / 1e9:.2f} ГБ")
    if free < 1_000_000 or shutil.disk_usage(tempfile.gettempdir()).free < 21_000_000:
        sys.exit(shared("engine.space", "Нужно от 1 МБ для результата и 21 МБ для временного аудио."))
    notify("source", duration=args.duration, free=free)
    gpu = gpu_available()
    if wizard:
        args.device = choose("Устройство Whisper (auto/cuda/cpu)", DEVICES, args.device)
        args.threads = int(choose(f"Потоки CPU (1–{THREADS})",
                                  {str(n) for n in range(1, THREADS + 1)}, args.threads))
        if args.speakers is None and confirm("Разделить речь по голосам?"):
            while True:
                try:
                    args.speakers = speakers_count(input("Число голосов [auto] ").strip() or "auto")
                    break
                except argparse.ArgumentTypeError as error:
                    print(error)
        for name, repo in WHISPER_MODELS.items():
            missing = cached_model(repo)[1]
            model_status = f"скачать ~{sum(missing.values()) / 1e6:.2f} МБ" if missing else "в кэше"
            print(f"  {name}: {model_status}")
        args.model = choose(f"Модель Whisper ({'/'.join(WHISPER_MODELS)})", WHISPER_MODELS, args.model)
        args.language = choose("Язык (auto/ru/uk/en)", LANGUAGES, args.language)
    if args.device == "cuda" and not gpu:
        status(shared("engine.cpu", "CUDA не обнаружена, использую CPU."))
    args.device = "cuda" if gpu and args.device != "cpu" else "cpu"
    args.result = output / (args.video.stem + ".txt")
    args.labeled = output / (args.video.stem + ".speakers.txt")
    targets = [args.result] + ([args.labeled] if args.speakers is not None else [])
    for path in targets:
        print("Результат:", path)
        if path.resolve() == args.video or path.is_dir():
            sys.exit(shared("engine.output", "Выберите другую папку результата."))
    conflicts = [str(p) for p in targets if p.exists() or p.is_symlink()]
    if conflicts and not args.overwrite:
        if not wizard and not CHANNEL:
            sys.exit("Файл уже существует. Выберите другую папку или добавьте --overwrite.")
        if not confirm(shared("engine.replace", "Заменить {paths}?", paths=", ".join(conflicts))):
            sys.exit(0)
        args.approved_paths = conflicts
    return args, wizard


def cache_dir(video, language, model="small", hotwords=None):
    st = video.stat()
    version = f"{model}-{CACHE_VERSION}-{language}"
    if hotwords:
        version += "-" + hashlib.sha256(hotwords.encode()).hexdigest()
    key = hashlib.sha256(str((video, st.st_size, st.st_mtime_ns, version)).encode()).hexdigest()[:16]
    root = Path(os.getenv("VIDEO_TRANSCRIBER_CACHE_DIR") or (host.DATA / "cache" if host.WINDOWS else ".video-transcriber-cache")).expanduser()
    return root.absolute() / key


def clean_env():
    env = os.environ.copy()
    env.pop("HF_TOKEN", None)
    env.pop("HUGGING_FACE_HUB_TOKEN", None)
    return env


def runtime_env(threads=1):
    libs = host.cuda_dirs(VENV)
    env = clean_env()
    if libs:
        key = "PATH" if host.WINDOWS else "LD_LIBRARY_PATH"
        env[key] = os.pathsep.join([str(p) for p in libs] + ([env[key]] if env.get(key) else []))
    env.update(OPENBLAS_NUM_THREADS=str(threads), OMP_NUM_THREADS=str(threads),
               HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
    return env


def local_check(code):
    if host.WINDOWS:
        code = ("import os; _dlls = [os.add_dll_directory(p) for p in "
                + repr([str(p) for p in host.cuda_dirs(VENV)]) + "]; " + code)
    try:
        return subprocess.check_output([str(PYTHON if PYTHON.exists() else sys.executable), "-c", code],
                                       stderr=subprocess.DEVNULL, text=True, env=runtime_env(),
                                       timeout=15).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def gpu_available():
    smi = shutil.which("nvidia-smi") or ("nvidia-smi.exe" if host.WINDOWS else "/usr/lib/wsl/lib/nvidia-smi")
    try:
        cards = subprocess.check_output(
            [smi, "--query-gpu=name,memory.total", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL, text=True, timeout=8, env=clean_env()).strip()
    except (OSError, subprocess.SubprocessError):
        cards = ""
    count = local_check("import ctranslate2 as ct; print(ct.get_cuda_device_count())")
    debug("gpu", cuda_devices=int(count) if count and count.isdecimal() else None,
          memory_mib=[int(n) for n in re.findall(r",\s*(\d+)\s*MiB", cards)])
    notify("gpu", cards=cards, count=count)
    print("NVIDIA:", cards or shared("engine.unknown", "нет данных"),
          shared("engine.gpu", "• CUDA в CTranslate2:"), count or shared("engine.unchecked", "не проверена"))
    return int(count) > 0 if count and count.isdecimal() else bool(cards)


def cached_model(repo):
    snapshots = HUB / ("models--" + repo.replace("/", "--")) / "snapshots"
    files = MODELS[repo]

    def missing(path):
        return {name: size for name, size in files.items()
                if not (path / name).is_file() or (path / name).stat().st_size == 0}

    # Порожня тека після видалення не має фіксувати ревізію наступного завантаження.
    candidates = ((path, missing(path)) for path in snapshots.glob("*") if path.is_dir())
    return min((item for item in candidates if len(item[1]) < len(files)),
               key=lambda item: sum(item[1].values()), default=(None, files))


def token_for_download(wizard):
    token = os.getenv("HF_TOKEN")
    if not token and TOKEN.exists():
        info = TOKEN.lstat()
        if host.WINDOWS:
            try:
                if not stat.S_ISREG(info.st_mode):
                    raise ValueError()
                token = host.protect_token(TOKEN.read_text(encoding="ascii"), decrypt=True)
            except (ValueError, OSError):
                status(shared("engine.dpapi", "Не удалось прочитать токен DPAPI для текущего пользователя."))
        elif stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid() and not info.st_mode & 0o077:
            token = TOKEN.read_text().strip()
        else:
            status(shared("engine.permissions", "Файл токена пропущен. Проверьте владельца и права 0600."))
    if token:
        return token
    if CHANNEL:
        answer = request("token")
        if answer is None:
            sys.exit(0)
        token = answer["token"].strip()
        save = answer["save"]
    elif not wizard:
        return False
    else:
        print("Модели открыты. Токен необязателен. Для увеличения лимита загрузок откройте\n"
              "https://huggingface.co/settings/tokens → Create new token → Read → Create token.")
        if not confirm("Ввести токен Hugging Face?"):
            return False
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            try:
                token = getpass.getpass("Токен (ввод скрыт): ").strip()
            except getpass.GetPassWarning:
                sys.exit("Для безопасного ввода токена запустите мастер в терминале.")
        protection = "с шифрованием DPAPI" if host.WINDOWS else "с правами 0600"
        save = token and confirm(f"Сохранить токен в {TOKEN} {protection}?")
    if token and save:
        save_token(token)
    return token or False


def check_token_location():
    project = Path(__file__).resolve().parents[1]
    if TOKEN.parent.resolve().is_relative_to(project) or TOKEN.resolve().is_relative_to(project):
        sys.exit(shared("engine.token", "Не сохраняю токен в папке проекта. Используйте HF_TOKEN."))


def save_token(token):
    check_token_location()
    TOKEN.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    atomic_write(TOKEN, host.protect_token(token) if host.WINDOWS else token)


def atomic_write(path, text, *, overwrite=True):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8", newline="") as tmp:
        partial = Path(tmp.name)
        try:
            tmp.write(text)
            tmp.close()
            if overwrite:
                partial.replace(path)
            else:
                try:
                    host.publish(partial, path)
                except FileExistsError:
                    sys.exit(shared("engine.exists",
                                    "Файл уже существует: {path}. Выберите другую папку или добавьте --overwrite.", path=path))
        finally:
            partial.unlink(missing_ok=True)


def read_terms():
    try:
        info = TERMS.lstat()
    except FileNotFoundError:
        return []
    if host.WINDOWS:
        if not stat.S_ISREG(info.st_mode):
            sys.exit(shared("engine.terms", "Ожидается обычный файл словаря {path}.", path=TERMS))
    elif not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        sys.exit(shared("engine.terms_permissions", "Проверьте владельца и права 0600 обычного файла словаря {path}.", path=TERMS))
    return [line.strip() for line in TERMS.read_text(encoding="utf-8").splitlines() if line.strip()]


def add_terms(terms, values):
    seen = {term.casefold() for term in terms}
    result = terms.copy()
    for value in values.split(","):
        term = " ".join(value.split())
        if term and term.casefold() not in seen:
            result.append(term)
            seen.add(term.casefold())
    return result


def save_terms(previous, terms):
    TERMS.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Файл словника замінюється атомарно, тому блокуємо окремий стабільний файл.
    with TERMS.with_suffix(".lock").open("a") as lock:
        host.lock_file(lock)
        if read_terms() != previous:
            return False
        atomic_write(TERMS, "".join(term + "\n" for term in terms))
        return True


def edit_terms():
    if sys.stdin.isatty():
        # У терміналі Backspace має видаляти цілий символ UTF-8.
        try:
            import readline
        except ImportError:
            pass
        else:
            readline.set_auto_history(False)
    terms = read_terms()
    print("Локальный словарь:", TERMS)
    print("Whisper может обрезать длинный список. Поместите важные термины в начало.")
    while True:
        if not terms:
            print("Словарь пуст.")
        for i, term in enumerate(terms, 1):
            print(f"{i}. {term}")
        command = input("+ термин, - номер, Enter выйти: ").strip()
        if not command:
            return
        action, payload = command[0], command[1:].strip()
        previous = terms.copy()
        if action == "+":
            values = payload or input("Термины через запятую: ")
            try:
                values.encode("utf-8")
            except UnicodeEncodeError:
                print("Повреждён ввод UTF-8. Словарь не изменён. Повторите команду + с терминами.")
                continue
            terms = add_terms(terms, values)
        elif action == "-":
            values = payload or input("Номера через запятую: ")
            numbers = {value.strip() for value in values.split(",")}
            if not numbers.issubset({str(i) for i in range(1, len(terms) + 1)}):
                print("Укажите номера из списка.")
                continue
            terms = [term for i, term in enumerate(terms, 1) if str(i) not in numbers]
        else:
            print("Введите + или -.")
            continue
        if not save_terms(previous, terms):
            terms = read_terms()
            print("Словарь изменился в другом окне. Повторите действие с обновлённым списком.")


def packages_needed(whisper, speakers, device):
    packages = {}
    cuda = {}
    def absent(modules):
        return not PYTHON.exists() or local_check("import " + modules) is None

    if whisper and absent("faster_whisper, huggingface_hub, numpy, onnxruntime"):
        packages["faster-whisper>=1.1,<2"] = 110
    elif speakers and not whisper:
        if absent("onnxruntime, numpy"):
            packages["onnxruntime>=1.14,<2"] = 35
        if cached_model(SPEAKER)[1] and absent("huggingface_hub"):
            packages["huggingface-hub>=0.21"] = 5
    if speakers and absent("kaldi_native_fbank"):
        packages["kaldi-native-fbank>=1.20,<2"] = 1
    if whisper and device == "cuda":
        for lib, package, size in [
            ("cublas64_12.dll" if host.WINDOWS else "libcublas.so.12", "nvidia-cublas-cu12", 590),
            ("cudnn64_9.dll" if host.WINDOWS else "libcudnn.so.9", "nvidia-cudnn-cu12>=9,<10", 700),
        ]:
            loader = "import ctypes; ctypes.CDLL"
            if host.WINDOWS:
                loader = "import ctypes, shutil; ctypes.WinDLL"
                lib = shutil.which(lib, path=runtime_env().get("PATH")) or lib
            if local_check(f"{loader}({lib!r})") is None:
                cuda[package] = size
    return packages, cuda


def pip_lines(stream):
    # pip перемальовує рядок через CR, іноді без наступного LF до кінця завантаження.
    tail = b""
    while chunk := stream.read1(8192):
        *lines, tail = re.split(rb"[\r\n]", tail + chunk)
        for line in lines:
            if line:
                yield line.decode("utf-8", "replace")
    if tail:
        yield tail.decode("utf-8", "replace")


def pip_package(value):
    # Не передаємо до вікна URL приватних індексів, шляхи чи параметри запиту.
    if any(char in value for char in "/\\:@?#"):
        return ""
    name = re.split(r"[<>=!~\[]", value, 1)[0]
    if name.endswith((".whl", ".whl.metadata", ".tar.gz", ".zip")):
        name = re.split(r"-(?=\d)", name, 1)[0]
    return name if re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,99}", name) else ""


def pip_bytes(number, unit):
    factor = {"B": 1, "bytes": 1, "kB": 1000, "KB": 1000, "MB": 10**6, "GB": 10**9}
    return round(float(number) * factor[unit])


def pip_events(lines):
    """Перетворюємо лише відомі рядки pip на події без довільного тексту."""
    actions = {"Collecting": "collect", "Downloading": "download", "Using cached": "cache"}
    amount = r"(\d{1,12}(?:\.\d{1,6})?)"
    unit = r"([kK]B|MB|GB|bytes|B)"
    bar = re.compile(r"^\W*" + amount + r"(?:\s*" + unit + r"?\s*/\s*" + amount
                     + r")?\s*" + unit + r"(?!/s)\b")
    download = None
    installing = None
    collected = ""
    metadata_packages = {}
    for line in lines:
        line = re.sub(r"\x1b\[[0-9;?]*[ -/]*[@-~]", "", line).strip()
        if match := re.match(r"(Collecting|Downloading|Using cached) (\S+)", line):
            action, package = actions[match[1]], pip_package(match[2])
            # Не показуємо URL. Метадані та відповідне колесо мають спільну назву.
            if action != "collect" and not package:
                url = re.split(r"[?#]", match[2], 1)[0]
                package = collected or metadata_packages.get(url, "")
                if url.endswith(".whl.metadata"):
                    metadata_packages[url.removesuffix(".metadata")] = package
            collected = package if action == "collect" else ""
            size = re.search(r"\(" + amount + " " + unit + r"\)$", line)
            total = pip_bytes(*size.groups()) if size else None
            download = time.monotonic() if action == "download" else None
            installing = None
            previous = None
            yield dict(action=action, package=package, total=total)
        elif line.startswith("Installing collected packages: "):
            collected = ""
            download = None
            packages = line.split(": ", 1)[1].split(", ")
            names = ", ".join(filter(None, map(pip_package, packages[:2])))
            yield dict(action="install", package=names + (" …" if len(packages) > 2 else ""))
        elif match := re.search(r"\d+/\d+\s+\[([\w.-]+)\]$", line):
            download = None
            if installing != match[0]:
                installing = match[0]
                yield dict(action="install", package=pip_package(match[1]))
        elif download is not None:
            speed = None
            if match := re.fullmatch(r"Progress (\d{1,18}) of (\d{1,18})", line):
                done, total = int(match[1]), int(match[2]) or None
            elif match := bar.match(line):
                # Старі версії pip виводять звичайний індикатор Rich.
                done = pip_bytes(match[1], match[2] or match[4])
                if match[3]:
                    total = pip_bytes(match[3], match[4])
                if rate := re.search(amount + r"\s*" + unit + "/s", line):
                    speed = pip_bytes(*rate.groups())
            else:
                continue
            if previous == (done, total):
                continue
            elapsed = time.monotonic() - download
            if not speed and elapsed >= 0.1:
                speed = done / elapsed
            previous = done, total
            yield dict(action="download", package=package, done=done, total=total, speed=speed, elapsed=elapsed)


def install(packages):
    if not PYTHON.exists() or not (VENV / ("Scripts/pip.exe" if host.WINDOWS else "bin/pip")).exists():
        subprocess.run([sys.executable, "-m", "venv", str(VENV)], check=True, env=runtime_env())
    command = [str(PYTHON), "-m", "pip", "--disable-pip-version-check", "install"]
    options = ["--only-binary=:all:"] if host.WINDOWS else []
    env = runtime_env()
    if not CHANNEL:
        subprocess.run([*command, *options, *packages], check=True, env=env)
        return

    # Перевіряємо підтримку raw без мережі й без повторного встановлення у разі помилки.
    env.update(PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", COLUMNS="180")
    probe = subprocess.run([*command, "--progress-bar", "raw", "--help"], env=env,
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    mode = "on" if probe.returncode else "raw"
    if mode == "on":
        env.update(FORCE_COLOR="1", TERM="xterm")
    with subprocess.Popen([*command, "--progress-bar", mode, *options, *packages], env=env,
                          stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
        for event in pip_events(pip_lines(process.stdout)):
            notify("pip", **event)
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, process.args)


def run_worker(task, data, threads=1):
    env = runtime_env(threads)
    if task != "download":
        env["HF_HUB_OFFLINE"] = "1"
    fds = ()
    output = None
    if LOG and host.WINDOWS:
        data = dict(data, log_path=LOG.name)
    elif LOG:
        fds = (LOG.fileno(),)
        data = dict(data, log_fd=fds[0])
    if CHANNEL and host.WINDOWS:
        data = dict(data, pipe_events=True)
        output = CHANNEL.output
    elif CHANNEL:
        fds += (CHANNEL.fileno(),)
        data = dict(data, event_fd=CHANNEL.fileno())
    notify("worker", task=task, device=data.get("device"))
    started = time.monotonic()
    debug("worker_start", task=task, device=data.get("device"))
    try:
        streams = {"stdout": output} if host.WINDOWS else {"pass_fds": fds}
        subprocess.run([str(PYTHON), "-X", "utf8", "-u", __file__, "--_worker", task], **streams,
                       input=json.dumps(data, default=str), text=True, env=env, check=True)
    except subprocess.CalledProcessError as error:
        debug("worker_failed", task=task, returncode=error.returncode)
        raise
    finally:
        debug("worker_end", task=task, seconds=round(time.monotonic() - started, 3))


def download(data):
    from huggingface_hub import hf_hub_download
    try:
        for repo, (path, files) in data["models"].items():
            revision = Path(path).name if path else "main"
            for name in files:
                hf_hub_download(repo_id=repo, filename=name, cache_dir=HUB,
                                revision=revision, token=data["token"])
    except Exception as error:
        # Виняток HTTP може містити заголовки запиту.
        sys.exit(shared("engine.download", "Не удалось загрузить {repo} ({error}). Проверьте сеть и токен.",
                        repo=repo, error=type(error).__name__))


def prepare(args, wizard, whisper):
    speakers = args.speakers is not None and args.speakers != 1
    packages, cuda = packages_needed(whisper, speakers, args.device)
    if args.offline and cuda:
        status(shared("engine.offline_cpu", "Нет локальных библиотек CUDA. В автономном режиме использую CPU."))
        args.device, cuda = "cpu", {}
    repos = ([WHISPER_MODELS[args.model]] if whisper else []) + ([SPEAKER] if speakers else [])
    models = {repo: cached_model(repo) for repo in repos}
    print(f"Whisper {args.model}: {args.device}, потоки CPU: {args.threads}, язык: {args.language}")
    print("Оценка загрузки до установки (МБ):")
    total = 0
    for package, size in (packages | cuda).items():
        print(f"  пакет {package}: ~{size}")
        total += size
    if packages or cuda:
        print("  Точный размер зависимостей неизвестен. pip может использовать свой кэш.")
    else:
        print("  пакеты: 0")
    for repo, (_, files) in models.items():
        size = sum(files.values()) / 1e6
        total += size
        print(f"  {repo}:", f"~{size:.3f}" if size else "0 (в кэше)")
    extra = " + неизвестные зависимости" if packages or cuda else ""
    print(f"Итого ориентировочно {total:.3f} МБ{extra}")
    notify("summary", packages=packages | cuda, models={
        repo: sum(files.values()) for repo, (_, files) in models.items()
    }, total=total, device=args.device, offline=args.offline, model=args.model,
           threads=args.threads, language=args.language, speakers=args.speakers)
    if total and args.offline:
        sys.exit(shared("engine.offline", "Автономный режим. Не хватает указанных выше пакетов или моделей."))
    if CHANNEL:
        if request("approve", download=bool(total)) is not True:
            sys.exit(0)
    elif (total or wizard) and not args.yes and not confirm("Продолжить?"):
        sys.exit(0)
    missing = {repo: model for repo, model in models.items() if model[1]}
    token = token_for_download(wizard) if missing else False
    if packages:
        notify("install", cuda=False)
        install(packages)
    if cuda:
        notify("install", cuda=True)
        try:
            install(cuda)
        except subprocess.CalledProcessError:
            status(shared("engine.install_cuda", "Установка CUDA не удалась, продолжаю на CPU."))
            args.device = "cpu"
    if missing:
        run_worker("download", dict(models=missing, token=token))
    paths = {}
    for repo in models:
        path, files = cached_model(repo)
        if files:
            sys.exit(shared("engine.cache", "В кэше нет всех файлов {repo}.", repo=repo))
        paths[repo] = path
    return paths


def extract(video, start, wav):
    left = max(0, start - 5)
    subprocess.run([host.media_tool("ffmpeg"), "-protocol_whitelist", "file", "-nostdin", "-loglevel", "error", "-y", "-ss", str(left),
                    "-i", str(video), "-t", str(start + STEP + 5 - left), "-map", "0:a:0",
                    "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)], check=True, env=clean_env())
    return left


def progress(done, total, since):
    elapsed = time.monotonic() - since
    average = elapsed / done
    notify("progress", done=done, total=total, elapsed=elapsed, remaining=average * (total - done))

    def duration(seconds):
        hours, rest = divmod(round(seconds), 3600)
        return f"{hours:02}:{rest // 60:02}:{rest % 60:02}"

    print(f"{done}/{total} ({done / total:.0%}) • прошло {duration(elapsed)}"
          f" • осталось ~{duration(average * (total - done))}"
          f" • весь этап ~{duration(average * total)}")


def word_probability(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 1:
        return float(value)
    return None


@dataclass
class Word:
    start: float
    end: float
    text: str
    segment: int
    probability: float | None = None

    def __post_init__(self):
        self.probability = word_probability(self.probability)

    @property
    def center(self):
        return (self.start + self.end) / 2


def segment_words(segments, left):
    for index, segment in enumerate(segments):
        words = getattr(segment, "words", None) or []
        if not words and segment.text.strip():
            # На деяких ділянках Whisper не може вирівняти окремі слова.
            yield Word(left + segment.start, left + segment.end, segment.text, index)
        for word in words:
            if word.word.strip():
                yield Word(left + word.start, left + word.end, word.word, index,
                           getattr(word, "probability", None))


def stitch(words, part, boundary):
    # Через похибки вирівнювання однакове слово може потрапити по різні боки межі.
    # Знаходимо спільну точку склейки у п'ятисекундному перекритті.
    def key(word):
        return word.text.strip().strip(".,?!:;…").casefold()

    left = bisect_left(words, boundary - 5, key=lambda w: w.center)
    right = bisect_left(part, boundary + 5, key=lambda w: w.center)
    # Спершу зіставляємо цілі послідовності, щоб повтори слів не зсували стик.
    pairs = {(i, j) for i in range(left, len(words)) for j in range(right)
             if abs(words[i].center - part[j].center) <= 0.8
             and key(words[i]) and key(words[i]) == key(part[j])}
    matches = []
    for i, j in pairs:
        if (i - 1, j - 1) in pairs:
            continue
        length = 1
        while (i + length, j + length) in pairs:
            length += 1
        for k in range(length + 1):
            cut, skip = i + k, j + k
            if cut and skip < len(part) and words[cut - 1].end > part[skip].start:
                continue
            # За можливості лишаємо збіг із попереднього фрагмента.
            a, b = words[max(i, cut - 1)], part[max(j, skip - 1)]
            cost = abs(a.center - boundary) + 2 * abs(a.center - b.center)
            matches.append((-length, k == 0, cost, cut, skip))
    if matches:
        *_, cut, skip = min(matches)
    elif left == len(words) or not right:
        # Лише один фрагмент містить мовлення в зоні перекриття.
        cut, skip = len(words), 0
    else:
        cut = bisect_left(words, boundary, key=lambda w: w.center)
        skip = bisect_left(part, boundary, key=lambda w: w.center)
    debug("stitch", boundary=boundary, matched=bool(matches), cut=cut, skip=skip)
    words[cut:] = part[skip:]


def load_words(parts, *, trace=False):
    words = []
    for start, path in parts:
        part = [Word(**item) for item in json.loads(Path(path).read_text(encoding="utf-8"))]
        if words:
            base = words[-1].segment + 1
            for word in part:
                word.segment += base
        if start:
            stitch(words, part, start)
        else:
            words = part
    if LOG and trace:
        for i, word in enumerate(words):
            debug("word", index=i, segment=word.segment, start=word.start, end=word.end)
        for index, group in groupby(words, key=lambda word: word.segment):
            segment = list(group)
            debug("segment", index=index, start=segment[0].start, end=segment[-1].end, count=len(segment))
    return words


def recognize(job):
    from faster_whisper import WhisperModel
    device = job["device"]
    model = WhisperModel(job["model"], device=device, cpu_threads=job["threads"],
                         compute_type="float16" if device == "cuda" else "int8", local_files_only=True)
    if device == "cuda":
        import numpy as np
        status(shared("engine.testing", "Проверяю запуск Whisper на GPU…"))
        segments, _ = model.transcribe(np.zeros(16000, dtype=np.float32), language="en", beam_size=1)
        list(segments)
        status(shared("engine.ready", "Whisper успешно запущен на GPU."))
    automatic = job["language"] == "auto"
    hotwords = job.get("hotwords")
    if hotwords:
        # Повторюємо підрахунок токенів у WhisperModel.get_prompt.
        limit = model.max_length // 2 - 1
        count = len(model.hf_tokenizer.encode(" " + hotwords, add_special_tokens=False).ids)
        if count > limit:
            status(shared("engine.truncated",
                          "Внимание: словарь занимает {count} токенов. Whisper использует только первые {limit}.",
                          count=count, limit=limit))
    pending = [(start, Path(path)) for start, path in job["parts"] if not Path(path).is_file()]
    since = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "audio.wav"
        for i, (start, path) in enumerate(pending, 1):
            notify("part", index=i, total=len(pending), start=start)
            print("Распознаю", ts(start), "на", device)
            left = extract(job["video"], start, wav)
            words = []
            started = time.monotonic()
            if wav.stat().st_size > 128:
                segments, _ = model.transcribe(
                    str(wav), beam_size=3, vad_filter=True, condition_on_previous_text=False,
                    word_timestamps=True, initial_prompt=PROMPT if job["language"] in ("auto", "ru") else None,
                    multilingual=automatic, language=None if automatic else job["language"], hotwords=hotwords)
                words = list(segment_words(segments, left))
            atomic_write(path, json.dumps([vars(word) for word in words], ensure_ascii=False))
            debug("recognized", part=start, count=len(words), seconds=round(time.monotonic() - started, 3))
            progress(i, len(pending), since)


def recognize_fragment(job):
    """Окремий автономний процес без запису фрагментів у кеш."""
    from faster_whisper import WhisperModel

    model_path, missing = cached_model(WHISPER_MODELS[job["model"]])
    if missing:
        sys.exit(shared("engine.incomplete", "Модель не установлена полностью."))
    paths = [Path(job["wav"])]
    uncertain = False
    if "separator" in job:
        import separation
        uncertain = separation.split_wav(paths[0], Path(job["separator"]), job["threads"])
        paths = separation.tracks(paths[0])
    device = job.get("device", "cpu")
    if device == "auto":
        import ctranslate2
        try:
            device = "cuda" if ctranslate2.get_cuda_device_count() else "cpu"
        except RuntimeError:
            device = "cpu"
    if "device" in job:
        # Позначка дозволяє повторити запит навіть після аварійної зупинки драйвера.
        paths[0].with_suffix(".device").write_text(device, encoding="ascii")
    model = WhisperModel(str(model_path.resolve()), device=device, cpu_threads=job["threads"],
                         compute_type="float16" if device == "cuda" else "int8", local_files_only=True)
    language = job["language"]
    terms = ", ".join(read_terms()) or None
    results = []
    for path in paths:
        segments, _ = model.transcribe(
            str(path), beam_size=7, condition_on_previous_text=False, word_timestamps=True,
            initial_prompt=PROMPT if language in ("auto", "ru") else None,
            language=None if language == "auto" else language, hotwords=terms)
        # Без вирівнювання не можна відокремити сусідні слова від вибраного інтервалу.
        words = segment_words((s for s in segments if s.words), job["left"])
        results.append([vars(word) for word in words])
    print(json.dumps(results[0] if len(paths) == 1 else dict(tracks=results, uncertain=uncertain),
                     allow_nan=False))


def embedding(samples, session):
    import kaldi_native_fbank as knf
    import numpy as np

    opts = knf.FbankOptions()
    opts.frame_opts.dither = 0
    opts.mel_opts.num_bins = 80
    bank = knf.OnlineFbank(opts)
    bank.accept_waveform(16000, samples.astype(np.float32))
    bank.input_finished()
    features = np.stack([bank.get_frame(i) for i in range(bank.num_frames_ready)])
    features -= features.mean(axis=0)
    vector = session.run(None, {session.get_inputs()[0].name: features[None]})[0].flatten()
    return vector / max(np.linalg.norm(vector), 1e-9)


def cluster(vectors, count):
    """Сферичний k-means, початкові центри максимально віддалені один від одного."""
    import numpy as np
    data = np.stack(vectors)
    centers = [data[0]]
    similarity = data @ centers[0]
    while len(centers) < min(count or 32, len(data)):
        index = similarity.argmin()
        if not count and similarity[index] >= SIMILARITY:
            break
        centers.append(data[index])
        similarity = np.maximum(similarity, data @ data[index])
    centers = np.stack(centers)
    labels = None
    for _ in range(20):
        updated = (data @ centers.T).argmax(axis=1)
        if np.array_equal(labels, updated):
            break
        labels = updated
        for index in range(len(centers)):
            group = data[labels == index]
            if len(group):
                center = group.mean(axis=0)
                centers[index] = center / max(np.linalg.norm(center), 1e-9)
    ids = {}
    return [ids.setdefault(label, len(ids) + 1) for label in labels]


def speech_windows(words):
    """Вікна на сітці з малим кроком лише там, де є слова."""
    ticks = set()
    for word in words:
        ticks.update(range(round(word.start / HOP), round(word.end / HOP) + 1))
    return [round(tick * HOP, 3) for tick in sorted(ticks)]


def voice_scores(vectors, speakers):
    import numpy as np
    labels = np.asarray(cluster(vectors, speakers))
    data = np.stack(vectors)
    sums = np.stack([data[labels == i].sum(axis=0) for i in range(1, labels.max() + 1)])
    while True:
        centers = sums / np.maximum(np.linalg.norm(sums, axis=1, keepdims=True), 1e-9)
        if speakers or len(centers) < 2:
            break
        # Після усереднення короткі зашумлені вікна можуть належати одному голосу.
        similarity = np.triu(centers @ centers.T, k=1)
        if similarity.max() < SIMILARITY:
            break
        i, j = np.unravel_index(similarity.argmax(), similarity.shape)
        debug("merge", first=int(i), second=int(j), similarity=float(similarity[i, j]))
        sums[i] += sums[j]
        sums = np.delete(sums, j, axis=0)
    return data @ centers.T


def speech_boundary(previous, following):
    gap = round(following.start - previous.end, 3)
    return (gap >= 0.35 or previous.text.rstrip().endswith((".", "!", "?", "…"))
            or (gap >= 0.15 and previous.segment != following.segment))


def label_words(words, times, scores):
    import numpy as np
    votes = []
    for i, word in enumerate(words):
        # Перекривні вікна голосують за слово. Поблизу центру їхня вага вища.
        lo = bisect_left(times, word.center - 2 * HOP)
        hi = bisect_left(times, word.center + 2 * HOP)
        weights = [max(0.01, 2 * HOP - abs(t - word.center)) for t in times[lo:hi]]
        vote = np.average(scores[lo:hi], axis=0, weights=weights)
        # Біля короткої відповіді сусідні вікна часто містять попереднього мовця.
        if (i and speech_boundary(words[i-1], word) and round(word.end - word.start, 3) <= 1
                and (i+1 == len(words) or speech_boundary(word, words[i+1]))):
            nearest = min(range(lo, hi), key=lambda j: abs(times[j] - word.center))
            vote = (vote + scores[nearest]) / 2
        votes.append((vote, int(vote.argmax()), lo, hi))

    labels = []
    ids = {}
    for i, (vote, best, lo, hi) in enumerate(votes):
        reason = "start" if not labels else "same"
        if labels and best != labels[-1]:
            boundary = speech_boundary(words[i-1], words[i])
            supported = i+1 < len(words) and votes[i+1][1] == best
            isolated = (i+1 < len(words) and votes[i+1][1] == labels[-1]
                        and not speech_boundary(words[i], words[i+1]))
            threshold = 0.03 if boundary else 0.06 if supported else 0.08
            if isolated and not boundary:
                threshold = 0.25
            if vote[best] - vote[labels[-1]] < threshold:
                best = labels[-1]
                reason = "weak_margin"
            else:
                reason = "boundary" if boundary else "similarity"
        labels.append(best)
        speaker = ids.setdefault(best, len(ids) + 1)
        if LOG:
            debug("assignment", index=i, speaker=speaker, reason=reason,
                  cluster=best, similarities=vote.round(4).tolist(), windows=[lo, hi])
    return [ids[label] for label in labels]


def russian_ending(text, language, *, legacy=False):
    if (language not in ("auto", "ru") or not re.search("[А-Яа-яЁё]", text)
            or re.search("[ЇїІіЄєҐґ]", text) or not (text[-1].isalnum() or text.endswith(","))):
        return text
    if legacy:
        question = re.match(r"(?i)^(?:почему|зачем|когда|откуда|куда|сколько)\b", text)
    else:
        sentence = re.split(r"[.!?…]\s+", text)[-1].lstrip("—–- «„")
        question = re.match(
            r"(?i)^(?:(?:а|ну)\s+)?(?:почему|зачем|когда|откуда|куда|сколько|"
            r"где|кто|чей|чья|чьи|чем|кому|кого|какой|какая|какое|какие|"
            r"как (?:вы|ты|мы|это|там|дела)|что (?:за|это|случилось|думаете|делать)|"
            r"(?:можно|нужно|есть|будет|будут|готовы) ли|разве|неужели)\b", sentence)
    return text.rstrip(",") + ("?" if question else ".")


def render(words, labels=None, *, language="auto", project_lines=None):
    """Звичайний текст зберігає сегменти Whisper, репліки групуються за голосом."""
    lines = []
    first = 0
    if labels is not None and len(labels) != len(words):
        raise ValueError(shared("engine.labels", "Число меток не соответствует числу слов."))
    for i, word in enumerate(words):
        reason = "end"
        if i + 1 < len(words):
            following = words[i + 1]
            gap = round(following.start - word.end, 3)
            duration = round(word.end - words[first].start, 3)
            terminal = word.text.rstrip().endswith((".", "!", "?", "…"))
            if labels is None:
                if word.segment == following.segment:
                    continue
                reason = "segment"
            elif labels[i] != labels[i + 1]:
                reason = "speaker"
            elif gap >= 1.2 or (gap >= 0.35 and terminal):
                reason = "pause"
            elif ((duration >= 10 and terminal)
                  or (duration >= 18 and (gap >= 0.35 or word.segment != following.segment))
                  or duration >= 30):
                reason = "length"
            else:
                continue
        chunks = []
        timed = []
        offset = 0
        start_ms, end_ms = round(words[first].start * 1000), round(word.end * 1000)
        for j in range(first, i + 1):
            token = words[j].text
            if j > first and words[j - 1].segment != words[j].segment and token[0].isalnum():
                chunks.append(" ")
                offset += 1
            if j == first:
                token = token.lstrip()
            if project_lines is not None:
                source = words[j]
                a, b = round(source.start * 1000), round(source.end * 1000)
                # Whisper інколи дає час цілого сегмента замість окремих слів.
                if start_ms <= a < b <= end_ms and len(token.split()) == 1:
                    timed.append(dict(first=offset + len(token) - len(token.lstrip()),
                                      last=offset + len(token.rstrip()), start=a, end=b,
                                      probability=source.probability))
                offset += len(token)
            chunks.append(token)
        text = "".join(chunks).strip()
        mark = None
        if reason in ("speaker", "pause", "end") or (reason == "segment" and language == "ru" and gap >= 1.2):
            completed = russian_ending(text, language)
            if completed != text:
                text, mark = completed, completed[-1]
        if LOG:
            debug("line", first=first, last=i, reason=reason, speaker=labels[i] if labels else None,
                  punctuation_added=mark, punctuation_count=len(re.findall(r"[.,!?…]", text)))
        speaker = i18n.speaker_label(labels[i]) if labels else ""
        if project_lines is not None:
            project_lines.append(dict(start=start_ms, end=end_ms, text=text, speaker=speaker,
                                      words=[w for w in timed if w["last"] <= len(text)]))
        prefix = speaker + ": " if speaker else ""
        lines.append(f"[{ts(words[first].start)} – {ts(word.end)}] {prefix}{text}\n")
        first = i + 1
    return "".join(lines)


def speaker_session(job):
    import onnxruntime as ort

    model = Path(job["model"]) / ONNX
    if hashlib.sha256(model.read_bytes()).hexdigest() != SPEAKER_SHA256:
        sys.exit(shared("engine.checksum", "Контрольная сумма WeSpeaker не совпала. Проверьте файл модели."))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = job["threads"]
    providers = ["CPUExecutionProvider"]
    if job["device"] == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers():
        providers.insert(0, "CUDAExecutionProvider")
    session = ort.InferenceSession(str(model), opts, providers=providers)
    notify("provider", provider=session.get_providers()[0])
    print("WeSpeaker:", session.get_providers()[0])
    return session


def voice_profiles(job):
    import numpy as np
    from voice_library import MAX_MS, MIN_MS

    session = speaker_session(job)
    vectors = []
    examples = []
    for index, group in enumerate(job["groups"], 1):
        notify("part", index=index, total=len(job["groups"]))
        samples = []
        first = None
        for position, (start, end) in enumerate(group):
            if start < 0 or not MIN_MS <= end - start <= MAX_MS:
                sys.exit(shared("engine.bounds", "Проверьте границы реплик."))
            command = [host.media_tool("ffmpeg"), "-nostdin", "-v", "error", "-xerror",
                       "-protocol_whitelist", "file", "-ss", str(start / 1000), "-threads", "1",
                       "-i", job["media"], "-t", str((end-start) / 1000), "-map", "0:a:0",
                       "-ac", "1", "-ar", "16000", "-f", "s16le", "-"]
            try:
                pcm = subprocess.check_output(command, env=clean_env(), stderr=subprocess.DEVNULL)
            except subprocess.CalledProcessError:
                sys.exit(shared("engine.read", "Не удалось прочитать звук. Проверьте запись и FFmpeg."))
            audio = np.frombuffer(pcm, dtype="<i2")
            if audio.size >= MIN_MS * 16 and audio.std() >= 30:
                vector = embedding(audio, session)
                if np.isfinite(vector).all() and np.linalg.norm(vector) > 0.9:
                    if first is None:
                        first = position
                    samples.append(vector)
        # У парі навіть ортогональні вектори близькі до спільного центру.
        consistent = len(samples) != 2 or samples[0] @ samples[1] >= SIMILARITY
        result = None
        if samples and consistent and (job["search"] or len(samples) == len(group)):
            center = np.mean(samples, axis=0)
            center /= max(np.linalg.norm(center), 1e-9)
            if np.min(samples @ center) >= 0.6:
                result = center.tolist()
        vectors.append(result)
        examples.append(first if result is not None else None)
    notify("voice_vectors", vectors=vectors, examples=examples)


def analyze_voices(request):
    if not PYTHON.is_file():
        sys.exit(shared("engine.environment", "Сначала установите среду распознавания с пакетами для разделения по голосам."))
    if not host.executable("ffmpeg"):
        sys.exit(shared("fragment.ffmpeg", "Не найден FFmpeg. Проверьте PATH или VIDEO_TRANSCRIBER_FFMPEG_DIR."))
    model, missing = cached_model(SPEAKER)
    if missing:
        sys.exit(shared("engine.wespeaker", "Установите WeSpeaker в разделе «Настройки → Модели»."))
    threads = min(2, THREADS)
    run_worker("voice_profiles", dict(media=request["media"], groups=request["groups"],
                                      search=request["search"], model=model, device="cpu", threads=threads), threads)


def diarize(job):
    import numpy as np

    session = speaker_session(job)
    words = load_words(job["parts"])
    times = speech_windows(words)
    debug("diarize", gpu=session.get_providers()[0] == "CUDAExecutionProvider",
          window=WINDOW, hop=HOP, windows=len(times))
    vectors = []
    since = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "audio.wav"
        for i, (start, path) in enumerate(job["parts"], 1):
            notify("part", index=i, total=len(job["parts"]), start=start)
            print("Анализирую голоса", ts(start))
            left = extract(job["video"], start, wav)
            first = len(vectors)
            last = bisect_left(times, start + STEP) if i < len(job["parts"]) else len(times)
            with wave.open(str(wav), "rb") as audio:
                frames = round(16000 * WINDOW)
                for center in times[first:last]:
                    offset = round(16000 * (center - left)) - frames // 2
                    audio.setpos(max(0, min(offset, audio.getnframes() - frames)))
                    samples = np.frombuffer(audio.readframes(frames), dtype="<i2")
                    if not samples.size:
                        sys.exit(shared("engine.silence", "Нет аудио для определения голоса."))
                    if samples.size < 16000:
                        samples = np.pad(samples, (0, 16000 - samples.size))
                    vectors.append(embedding(samples, session))
            progress(i, len(job["parts"]), since)
    notify("clustering")
    scores = voice_scores(vectors, job["speakers"])
    if LOG:
        for i, center in enumerate(times):
            debug("window", index=i, center=center, similarities=scores[i].round(4).tolist())
    labels = label_words(words, times, scores)
    rows = [] if job.get("project_result") else None
    text = render(words, labels, language=job["language"], project_lines=rows)
    atomic_write(Path(job["labeled"]), text, overwrite=can_replace(job, "labeled"))
    if rows is not None:
        atomic_write(Path(job["project_result"]), json.dumps(rows, ensure_ascii=False))
    notify("voices", count=len(set(labels)))
    print("Различено голосов:", len(set(labels)))


def can_replace(job, key):
    return job.get("overwrite", False) or str(job[key]) in job.get("approved_paths", ())


def write_labels(result, labeled, labels, *, overwrite=False, text=None):
    lines = (text if text is not None else result.read_text(encoding="utf-8")).splitlines(keepends=True)
    output = []
    for line, speaker in zip(lines, labels, strict=True):
        stamp, text = line.split("] ", 1)
        output.append(f"{stamp}] {i18n.speaker_label(speaker)}: {text}")
    atomic_write(labeled, "".join(output), overwrite=overwrite)
    notify("voices", count=len(set(labels)))
    print("Различено голосов:", len(set(labels)))


STAMP = r"\d{2,}:\d{2}:\d{2}\.\d{3}"


def _speaker_pattern(prefixes):
    alternatives = "|".join(map(re.escape, sorted(prefixes)))
    return re.compile(rf"^(\ufeff?\[{STAMP} – {STAMP}\][ \t]+)(?:{alternatives}) ([1-9][0-9]*):([^\r\n]*)",
                      re.MULTILINE)


SPEAKER_LINE = _speaker_pattern(i18n.SPEAKER_PREFIXES)


def speaker_lines():
    prefixes = i18n.speaker_prefixes()
    return SPEAKER_LINE if prefixes == i18n.SPEAKER_PREFIXES else _speaker_pattern(prefixes)


def speaker_examples(lines):
    length = 0
    for i, line in enumerate(lines[:5], 1):
        yield line.group(1) + line.group(3).lstrip()
        length += len(line.group(3).strip())
        if i >= 3 and length >= 100:
            break


def resolve_names(groups, entries):
    names = {}
    for number in groups:
        current = number
        seen = set()
        while True:
            value = entries.get(current, "").strip()
            if not value.startswith("="):
                break
            seen.add(current)
            current = value[1:].strip()
            if current not in groups or current in seen:
                raise ValueError(shared("engine.cycle", "Укажите существующий номер без ссылки на себя или цикла."))
        if value and (":" in value or not value.isprintable() or i18n.speaker_number(value, strict=False)):
            raise ValueError(shared("engine.name",
                                    "Введите имя без двоеточия и служебных символов. Для объединения используйте =N."))
        names[number] = value or i18n.speaker_label(current)
    return names


def speaker_names(groups):
    entries = {}
    print("Номера голосов:", ", ".join(groups))
    for number, lines in groups.items():
        print(f"\n{i18n.speaker_label(number)} • реплик: {len(lines)}")
        for example in speaker_examples(lines):
            print(example)
        while True:
            entries[number] = input("Имя, Enter оставить номер, =N объединить с голосом N: ")
            try:
                names = resolve_names(groups, entries)
                break
            except ValueError as error:
                print(error)
    return names


def read_speakers(source):
    # Не нормалізуємо переведення рядків, пробіли та вже підписані репліки.
    text = source.read_bytes().decode("utf-8")
    groups = {}
    for line in speaker_lines().finditer(text):
        groups.setdefault(line.group(2), []).append(line)
    if not groups:
        sys.exit(shared("engine.numbered", "В файле нет реплик с метками «{label}».", label=i18n.speaker_label("N")))
    return text, groups


def named_target(source, output_dir=None):
    folder = local_path(output_dir) if output_dir else source.parent
    target = folder / (source.name.removesuffix(".speakers.txt") + ".named.speakers.txt")
    if target.resolve() == source.resolve() or target.is_dir():
        sys.exit(shared("engine.folder", "Выберите другую папку для подписанной копии."))
    return target


def save_speakers(target, text, names, *, overwrite=False):
    result = speaker_lines().sub(lambda line: line[1] + names[line[2]] + ":" + line[3], text)
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(target, result, overwrite=overwrite)


def name_speakers(source, *, output_dir=None, overwrite=False, wizard=False):
    target = named_target(source, output_dir)
    if not overwrite and (target.exists() or target.is_symlink()):
        if not wizard:
            sys.exit(f"Файл уже существует: {target}. Выберите другую папку или добавьте --overwrite.")
        if not confirm(f"Заменить {target}?"):
            return
        overwrite = True
    text, groups = read_speakers(source)
    names = speaker_names(groups)
    print("\nИтоговые подписи:")
    for number, name in names.items():
        print(f"{i18n.speaker_label(number)} → {name}")
    if not confirm(f"Сохранить {target}?"):
        return
    save_speakers(target, text, names, overwrite=overwrite)
    print("Готово:", target)


def main():
    parameters = request("ready") if CHANNEL else None
    if isinstance(parameters, dict) and parameters.get("task") == "voice_profiles":
        return analyze_voices(parameters)
    project_result = None
    if isinstance(parameters, dict) and parameters.get("task") == "transcribe":
        project_result = Path(parameters["project_result"])
        parameters = parameters["options"]
    args, wizard = options(parameters) if CHANNEL else options()
    if getattr(args, "terms", False):
        return edit_terms()
    if getattr(args, "name_only", False):
        return name_speakers(args.video, output_dir=args.output_dir, overwrite=args.overwrite, wizard=wizard)
    debug("options", wizard=wizard, model=args.model, device=args.device, threads=args.threads,
          language=args.language, speakers=args.speakers, duration=args.duration, offline=args.offline,
          word_timestamps=True, punctuation_prompt=args.language in ("ru", "auto"))
    terms = read_terms()
    hotwords = ", ".join(terms) or None
    if terms:
        print("Терминов в словаре Whisper:", len(terms))
    folder = cache_dir(args.video, args.language, args.model, hotwords)
    parts = [(start, folder / f"{start:06}.json") for start in range(0, math.ceil(args.duration), STEP)]
    for start, path in parts:
        debug("cache", part=start, hit=path.is_file())
    ready = sum(path.is_file() for _, path in parts)
    cached = sum(min(STEP, args.duration - start) for start, path in parts if path.is_file())
    print(f"В кэше фрагментов: {ready}/{len(parts)}, готово {ts(cached)}")
    notify("cache", ready=ready, total=len(parts), cached=cached, terms=len(terms))
    paths = prepare(args, wizard, ready < len(parts))
    folder.mkdir(parents=True, exist_ok=True)
    job = dict(vars(args), parts=parts)
    repo = WHISPER_MODELS[args.model]
    if repo in paths:
        recognition = dict(job, model=paths[repo], hotwords=hotwords)
        try:
            run_worker("recognize", recognition, args.threads)
        except subprocess.CalledProcessError:
            if args.device != "cuda":
                raise
            status(shared("engine.gpu_failed", "Ошибка при работе на GPU. Продолжаю с последнего готового фрагмента на CPU."))
            run_worker("recognize", dict(recognition, device="cpu"), args.threads)
    notify("render")
    rows = [] if project_result and args.speakers in (None, 1) else None
    text = render(load_words(parts, trace=True), language=args.language, project_lines=rows)
    if not text.strip():
        sys.exit(shared("engine.empty", "Речь не распознана. Проверьте первую аудиодорожку."))
    atomic_write(args.result, text, overwrite=can_replace(job, "result"))
    notify("result", path=str(args.result), labeled=False)
    print("Готово:", args.result)
    if rows is not None:
        if args.speakers == 1:
            for row in rows:
                row["speaker"] = i18n.speaker_label(1)
        atomic_write(project_result, json.dumps(rows, ensure_ascii=False))
    if args.speakers is not None:
        if args.speakers == 1:
            write_labels(args.result, args.labeled, [1] * len(text.splitlines()),
                         overwrite=can_replace(job, "labeled"), text=text)
        else:
            if project_result:
                job["project_result"] = project_result
            job["model"] = paths[SPEAKER]
            try:
                run_worker("diarize", job, args.threads)
            except subprocess.CalledProcessError:
                if args.device != "cuda":
                    raise
                status(shared("engine.voices", "Ошибка анализа голосов, повторяю на CPU."))
                run_worker("diarize", dict(job, device="cpu"), args.threads)
        notify("result", path=str(args.labeled), labeled=True)
        print("Готово:", args.labeled)
        if getattr(args, "name_speakers", False) or (wizard and confirm("Подписать голоса по репликам?")):
            name_speakers(args.labeled, overwrite=args.overwrite, wizard=wizard)


def execute():
    global LOG, CHANNEL
    started = time.monotonic()
    if sys.argv[1:2] in (["--_worker"], ["--_gui"]):
        i18n.activate_worker()
    try:
        if sys.argv[1:2] == ["--_worker"]:
            data = json.load(sys.stdin)
            dlls = host.register_dlls(VENV)  # Утримуємо дескриптори до завершення обчислень.
            if data.pop("pipe_events", False):
                CHANNEL = host.PipeChannel()
            elif "event_fd" in data:
                CHANNEL = os.fdopen(data.pop("event_fd"), "wb")
            if "log_path" in data:
                LOG = Path(data.pop("log_path")).open("a", encoding="utf-8")
            elif "log_fd" in data:
                LOG = os.fdopen(data.pop("log_fd"), "w", encoding="utf-8")
            if LOG:
                versions = {}
                for package in ("faster-whisper", "ctranslate2", "onnxruntime", "numpy", "kaldi-native-fbank"):
                    try:
                        versions[package] = metadata.version(package)
                    except metadata.PackageNotFoundError:
                        pass
                debug("versions", packages=versions)
            with host.model_guard(HUB):
                {"download": download, "recognize": recognize, "diarize": diarize,
                 "fragment": recognize_fragment, "voice_profiles": voice_profiles}[sys.argv[2]](data)
        else:
            if sys.argv[1:2] == ["--_gui"]:
                CHANNEL = host.PipeChannel() if host.WINDOWS else os.fdopen(int(sys.argv[2]), "r+b", buffering=0)
            main()
            debug("complete", seconds=round(time.monotonic() - started, 3))
    except BaseException as error:
        if isinstance(error, SystemExit) and error.code == 0:
            debug("cancelled")
            notify("cancelled")
        else:
            debug("error", kind=type(error).__name__)
            if CHANNEL:
                if isinstance(error, SystemExit) and isinstance(error.code, str):
                    notify("error", message=error.code)
                elif isinstance(error, OSError):
                    notify("error", message=shared("engine.filesystem", "Ошибка файловой системы: {error}.",
                                                   error=error.strerror or type(error).__name__))
                elif not isinstance(error, subprocess.CalledProcessError):
                    notify("error", message=shared("engine.error", "Ошибка обработки ({error}).", error=type(error).__name__))
        raise
    finally:
        if CHANNEL:
            CHANNEL.close()
            CHANNEL = None
        if LOG:
            LOG.close()
            LOG = None


if __name__ == "__main__":
    os.umask(0o077)
    try:
        execute()
    except (EOFError, KeyboardInterrupt):
        sys.exit("Остановлено.")
    except (OSError, subprocess.CalledProcessError, ValueError, RuntimeError, ImportError) as error:
        sys.exit(f"Ошибка: {error}")

"""Запуск і поетапна перевірка інсталяції Windows без обов'язкових завантажень."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

if sys.version_info < (3, 10) or sys.maxsize <= 2**32:
    sys.exit("Нужен Python x64 версии 3.10 или новее. Задайте путь через VIDEO_TRANSCRIBER_PYTHON.")

import i18n
from i18n import shared
import host
import transcribe as tr
from transfer import import_bundle


GUI_PYTHON = host.python_in(host.GUI_VENV)
GUI_SCRIPT = Path(__file__).with_name("gui.py").absolute()


def gui_version(player=False):
    if not GUI_PYTHON.is_file():
        return None
    code = "from PySide6 import QtWidgets, __version__; "
    if player:
        code += "from PySide6.QtMultimedia import QMediaPlayer; "
    try:
        return subprocess.check_output([str(GUI_PYTHON), "-B", "-c", code + "print(__version__)"],
                                       env=tr.clean_env(), text=True, timeout=30,
                                       stderr=subprocess.DEVNULL).strip()
    except (subprocess.SubprocessError, OSError):
        return None


def approved(packages):
    for name, size in packages.items():
        print(f"{name}: ~{size} МБ")
    print(f"Всего около {sum(packages.values())} МБ плюс зависимости неизвестного размера. Модели не входят.")
    if os.getenv("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes", "on"):
        sys.exit("Автономный режим. Установка отключена.")
    return tr.confirm("Установить пакеты?")


def setup_gui(*, launch=False):
    version = gui_version()
    if version and (launch or gui_version(player=True)):
        print("Интерфейс Qt:", version)
        return True
    packages = ({"PySide6-Addons==" + version: 150} if version else
                {"PySide6-Essentials>=6.7,<7": 100, "PySide6-Addons>=6.7,<7": 150})
    print("Окно, редактор и плеер без пакетов распознавания:", host.GUI_VENV)
    if not approved(packages):
        return False
    if not GUI_PYTHON.is_file():
        subprocess.run([sys.executable, "-m", "venv", str(host.GUI_VENV)], env=tr.clean_env(), check=True)
    subprocess.run([str(GUI_PYTHON), "-m", "pip", "--disable-pip-version-check", "install",
                    "--only-binary=:all:", *packages], env=tr.clean_env(), check=True)
    if not gui_version():
        sys.exit("Не удалось загрузить Qt. Проверьте версию Python и библиотеки Visual C++ x64.")
    if not gui_version(player=True):
        print("Qt Multimedia недоступен. Можно редактировать и экспортировать без воспроизведения.")
    return True


def create_shortcut():
    root = GUI_SCRIPT.parent.parent
    target = root / "Video Transcriber.lnk"
    if os.path.lexists(target):
        sys.exit(shared("setup.exists", "Video Transcriber.lnk уже существует. Для создания нового ярлыка переименуйте старый."))
    pythonw = GUI_PYTHON.with_name("pythonw.exe")
    if not pythonw.is_file() or not gui_version():
        sys.exit(shared("setup.install", "Сначала установите интерфейс командой tools\\setup.bat gui."))
    # Шляхи передаємо окремо від коду PowerShell, включно з пробілами та лапками в іменах.
    script = """
$ErrorActionPreference = 'Stop'
$link = (New-Object -ComObject WScript.Shell).CreateShortcut($env:VT_LINK)
$link.TargetPath = $env:VT_PYTHONW
$link.WorkingDirectory = $env:VT_ROOT
$link.Arguments = '-B -X utf8 "' + $env:VT_GUI + '"'
$icon = Join-Path $env:VT_ROOT 'transcript-pulse-yellow.ico'
if (Test-Path -LiteralPath $icon) { $link.IconLocation = "$icon,0" }
$link.Save()
"""
    with tempfile.TemporaryDirectory(dir=root) as temp:
        link = Path(temp) / target.name
        env = dict(tr.clean_env(), VT_LINK=str(link), VT_PYTHONW=str(pythonw), VT_ROOT=str(root),
                   VT_GUI=str(GUI_SCRIPT))
        try:
            subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
                           env=env, check=True)
        except (OSError, subprocess.CalledProcessError):
            sys.exit(shared("setup.failed",
                            "Не удалось создать ярлык через PowerShell и WScript.Shell. Запустите tools\\gui.bat."))
        host.publish(link, target)
    print(shared("setup.created", "Ярлык Video Transcriber.lnk создан в папке программы."))


def check_media():
    for name in ("ffmpeg", "ffprobe"):
        try:
            path = host.media_tool(name)

            def query(flag):
                return subprocess.check_output([path, "-hide_banner", flag], env=tr.clean_env(),
                                               stderr=subprocess.DEVNULL, timeout=15).decode(errors="replace")

            print(path, query("-version").splitlines()[0])
            if name == "ffmpeg":
                for flag, item in (("-filters", "ass"), ("-encoders", "libx264")):
                    print(item, "OK" if item in query(flag).split() else shared("setup.missing", "не найден"))
        except (OSError, subprocess.SubprocessError, IndexError):
            print(shared("setup.tool", "{name}: проверьте PATH или VIDEO_TRANSCRIBER_FFMPEG_DIR.", name=name))


def check():
    print("Python:", sys.executable, sys.version.split()[0])
    no = shared("setup.no", "нет")
    print("Qt:", gui_version() or no, "• Qt Multimedia:", gui_version(player=True) or no)
    check_media()
    print(shared("setup.recognition", "Распознавание:"), tr.PYTHON)
    tr.gpu_available()
    packages, cuda = tr.packages_needed(True, True, "cuda")
    for stage, items in ((shared("setup.voices", "CPU и голоса"), packages), (shared("setup.cuda", "Библиотеки CUDA"), cuda)):
        print(stage, shared("setup.missing_list", "• не хватает: ") + ", ".join(items) if items else "OK")
    print(shared("setup.dictionary", "Словарь:"), tr.TERMS, "•", shared("setup.yes", "есть") if tr.TERMS.is_file() else no)
    print(shared("setup.cache", "Кэш моделей:"), tr.HUB)
    for repo in tr.MODELS:
        missing = tr.cached_model(repo)[1]
        size = f"{sum(missing.values()) / 1e6:.1f}"
        print(repo, shared("setup.missing_size", "• не хватает ~{size} МБ", size=size) if missing else "OK")


def setup_recognition(cuda):
    def missing():
        cpu, gpu = tr.packages_needed(True, not cuda, "cuda" if cuda else "cpu")
        return gpu if cuda else cpu

    print("Библиотеки CUDA" if cuda else "Распознавание на CPU и разделение голосов", tr.VENV)
    packages = missing()
    if not packages:
        print("Уже установлено.")
    elif approved(packages):
        tr.install(packages)
        failed = missing()
        if failed:
            sys.exit("Не удалось загрузить библиотеки: " + ", ".join(failed) +
                     ". Проверьте Python, Visual C++ x64 и драйвер для CUDA.")
        print("Готово.")


def main(argv):
    if argv[:1] == ["launch-cli"]:
        return subprocess.call([sys.executable, "-B", "-X", "utf8", "-u", tr.__file__, *argv[1:]])
    parser = argparse.ArgumentParser(description="Настройка Windows. По умолчанию — проверка без загрузок.")
    parser.add_argument("stage", nargs="?", default="check",
                        choices=("check", "gui", "launch-gui", "shortcut", "recognition", "cuda", "import"))
    parser.add_argument("folder", nargs="?", type=Path, help="Папка переноса для import")
    args = parser.parse_args(argv)
    if args.stage == "import":
        if not args.folder:
            parser.error("Укажите папку переноса.")
        with host.model_guard(tr.HUB):
            import_bundle(args.folder)
    elif args.folder:
        parser.error("Папка используется только для import.")
    elif args.stage == "check":
        check()
    elif args.stage == "shortcut":
        create_shortcut()
    elif args.stage in ("gui", "launch-gui"):
        launch = args.stage == "launch-gui"
        if setup_gui(launch=launch) and launch:
            code = subprocess.call([str(GUI_PYTHON), "-B", "-X", "utf8", str(GUI_SCRIPT)])
            host.trace_shutdown(f"launcher received GUI exit code {code}")
            return code
    else:
        setup_recognition(args.stage == "cuda")


if __name__ == "__main__":
    try:
        i18n.activate_worker()
        sys.exit(main(sys.argv[1:]))
    except (KeyboardInterrupt, EOFError):
        sys.exit(shared("setup.stopped", "Остановлено."))
    except subprocess.CalledProcessError:
        sys.exit(shared("setup.installation",
                        "Ошибка установки. Проверьте доступность пакетов для выбранного Python x64 и доступ к папке."))
    except (OSError, ValueError) as error:
        sys.exit(shared("setup.error", "Ошибка: {error}", error=error))

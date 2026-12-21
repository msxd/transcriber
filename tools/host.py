"""Операції, які залежать від платформи. Для запуску достатньо стандартної бібліотеки."""

from contextlib import nullcontext
import ctypes
import errno
import os
from pathlib import Path
import shutil
import subprocess
import sys

from i18n import shared

WINDOWS = os.name == "nt"
LOCAL = Path(os.getenv("LOCALAPPDATA") or Path.home() / "AppData/Local") / "video-transcriber"
DATA = LOCAL if WINDOWS else Path.home() / ".local/share/video-transcriber"
CONFIG = LOCAL / "config" if WINDOWS else Path.home() / ".config/video-transcriber"
GUI_VENV = DATA / "gui-venv"
GUI_COMMAND = r"tools\gui.bat" if WINDOWS else "./tools/gui.sh"
CLI_COMMAND = r"tools\transcribe.bat" if WINDOWS else "./tools/transcribe.sh"
MEDIA_PATH = "Путь Windows" if WINDOWS else "Путь Windows или Linux"


def python_in(venv):
    return venv / ("Scripts/python.exe" if WINDOWS else "bin/python")


def cpu_count():
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return getattr(os, "process_cpu_count", os.cpu_count)() or 1


def display_path(path, start=None):
    try:
        return os.path.relpath(path, start)
    except ValueError:  # Різні диски Windows
        return str(path)


def executable(name):
    folder = os.getenv("VIDEO_TRANSCRIBER_FFMPEG_DIR")
    if folder:
        path = Path(folder).expanduser().absolute() / (name + ".exe" if WINDOWS else name)
        return str(path) if path.is_file() else None
    if not WINDOWS:
        return shutil.which(name)
    tools = ("ffmpeg", "ffprobe")
    paths = {tool: shutil.which(tool + ".exe") for tool in tools}
    if not all(paths.values()):
        # Не змішуємо неповний PATH з комплектом іншої програми.
        root = Path(os.getenv("ProgramFiles") or r"C:\Program Files")
        for directory in (root / "Krita (x64)" / "bin", root / "Virtual Desktop Streamer"):
            if all((directory / (tool + ".exe")).is_file() for tool in tools):
                return str(directory / (name + ".exe"))
    return paths[name]


def media_tool(name):
    path = executable(name)
    if not path:
        raise FileNotFoundError(shared("host.missing", "Не найден {name}. Проверьте PATH или VIDEO_TRANSCRIBER_FFMPEG_DIR.", name=name))
    return str(Path(path).absolute())


def trace_shutdown(stage):
    if os.getenv("VIDEO_TRANSCRIBER_DEBUG_SHUTDOWN") == "1" and sys.stderr is not None:
        try:
            print(f"[gui] {stage}", file=sys.stderr, flush=True)
        except (OSError, ValueError):
            # Закрита консоль не повинна перервати обробник destroyed.
            pass


def exit_windows_gui():
    """Лише для повністю закритого GUI. Оминає фіналізацію DLL у Windows."""
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.argtypes = []
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel.TerminateProcess.restype = wintypes.BOOL
    current = kernel.GetCurrentProcess()
    trace_shutdown("streams flushed, calling TerminateProcess on GUI")
    if not kernel.TerminateProcess(current, 0):
        raise ctypes.WinError(ctypes.get_last_error())


def gui_process_options():
    if WINDOWS and Path(sys.executable).name.lower() == "pythonw.exe":
        return {"creationflags": subprocess.CREATE_NO_WINDOW}
    return {}


def publish(source, target):
    # На Windows rename відмовляє, якщо файл уже є, у тому числі на диску без hard links.
    if WINDOWS:
        source.rename(target)
    else:
        os.link(source, target)


def lock_file(file):
    if WINDOWS:
        import msvcrt
        file.seek(0)
        msvcrt.locking(file.fileno(), msvcrt.LK_LOCK, 1)
    else:
        import fcntl
        fcntl.flock(file, fcntl.LOCK_EX)


def cuda_dirs(venv):
    pattern = "Lib/site-packages/nvidia/*/bin" if WINDOWS else "lib/python*/site-packages/nvidia/*/lib"
    return [p.absolute() for p in venv.glob(pattern) if p.is_dir()]


def register_dlls(venv):
    if WINDOWS:
        return [os.add_dll_directory(p) for p in cuda_dirs(venv)]
    return []


def working_set():
    if not WINDOWS:
        pages = int(Path("/proc/self/statm").read_text().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE")
    from ctypes import wintypes as wt

    class Counters(ctypes.Structure):
        _fields_ = [("size", wt.DWORD), ("faults", wt.DWORD), ("peak", ctypes.c_size_t),
                    ("current", ctypes.c_size_t), ("remaining", ctypes.c_size_t * 6)]

    counters = Counters()
    size = ctypes.sizeof(counters)
    counters.size = size
    if not ctypes.windll.psapi.GetProcessMemoryInfo(wt.HANDLE(-1), ctypes.byref(counters), size):
        raise ctypes.WinError()
    return counters.current


def protect_token(value, *, decrypt=False):
    """Windows DPAPI прив'язує секрет до поточного профілю. Забороняємо діалоги системи."""
    import base64
    from ctypes import wintypes as wt

    class Blob(ctypes.Structure):
        _fields_ = [("length", wt.DWORD), ("data", ctypes.c_void_p)]

    raw = base64.b64decode(value, validate=True) if decrypt else value.encode()
    buffer = ctypes.create_string_buffer(raw)
    source = Blob(len(raw), ctypes.addressof(buffer))
    target = Blob()
    api = ctypes.WinDLL("crypt32", use_last_error=True)
    call = api.CryptUnprotectData if decrypt else api.CryptProtectData
    if not call(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(target)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        result = ctypes.string_at(target.data, target.length)
        return result.decode() if decrypt else base64.b64encode(result).decode("ascii")
    finally:
        ctypes.windll.kernel32.LocalFree(ctypes.c_void_p(target.data))


class PipeChannel:
    """Виділяємо stdout для подій, звичайний вивід бібліотек перенаправляємо в stderr."""

    def __init__(self):
        self.output = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

    def write(self, data):
        self.output.write(data)

    def flush(self):
        self.output.flush()

    def readline(self):
        return sys.stdin.buffer.readline()

    def close(self):
        self.output.close()


def read_pipe(pipe):
    """Не блокуємо потік Qt у проміжках між повідомленнями."""
    import msvcrt
    from ctypes import wintypes as wt

    handle = wt.HANDLE(msvcrt.get_osfhandle(pipe.fileno()))
    available = wt.DWORD()
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    if not kernel.PeekNamedPipe(handle, None, 0, None, ctypes.byref(available), None):
        error = ctypes.get_last_error()
        if error == 109:  # ERROR_BROKEN_PIPE
            return b""
        raise ctypes.WinError(error)
    return pipe.read(min(65536, available.value)) if available.value else b""


class ProcessTree:
    """Власний Windows Job Object закриває також FFmpeg і процеси моделей при виході GUI."""

    def __init__(self, pid):
        from ctypes import wintypes as wt

        class Limits(ctypes.Structure):
            _fields_ = [("times", ctypes.c_int64 * 2), ("flags", wt.DWORD),
                        ("working_set", ctypes.c_size_t * 2), ("active", wt.DWORD),
                        ("affinity", ctypes.c_size_t), ("priority", wt.DWORD), ("scheduling", wt.DWORD)]

        class Extended(ctypes.Structure):
            _fields_ = [("basic", Limits), ("io", ctypes.c_uint64 * 6), ("memory", ctypes.c_size_t * 4)]

        api = self.api = ctypes.WinDLL("kernel32", use_last_error=True)
        api.CreateJobObjectW.restype = api.OpenProcess.restype = wt.HANDLE
        self.handle = wt.HANDLE(api.CreateJobObjectW(None, None))
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            limits = Extended()
            limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if not api.SetInformationJobObject(self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
                raise ctypes.WinError(ctypes.get_last_error())
            process = wt.HANDLE(api.OpenProcess(0x0101, False, pid))  # SET_QUOTA | TERMINATE
            if not process:
                raise ctypes.WinError(ctypes.get_last_error())
            try:
                if not api.AssignProcessToJobObject(self.handle, process):
                    raise ctypes.WinError(ctypes.get_last_error())
            finally:
                api.CloseHandle(process)
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.handle:
            self.api.CloseHandle(self.handle)
            self.handle = None


def model_guard(hub, exclusive=False):
    """Спільна блокада для роботи з моделями, виняткова для видалення."""
    path = hub / ".video-transcriber.lock"
    try:
        hub.mkdir(parents=True, exist_ok=True)
        if path.is_symlink():
            raise ValueError(shared("host.lock", "Некорректный файл блокировки кэша."))
        file = path.open("a+b")
    except OSError as error:
        if exclusive or error.errno not in (errno.EACCES, errno.EROFS, errno.EPERM):
            raise
        # Моделі з носія тільки для читання доступні й без створення блокади.
        if not path.is_file():
            return nullcontext()
        file = path.open("rb")
    try:
        if WINDOWS:
            import msvcrt
            from ctypes import wintypes

            # LockFileEx підтримує спільне читання. Закриття дескриптора звільняє блокаду.
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            lock = kernel.LockFileEx
            lock.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
                             wintypes.DWORD, ctypes.c_void_p]
            lock.restype = wintypes.BOOL
            overlap = ctypes.create_string_buffer(32)
            if not lock(msvcrt.get_osfhandle(file.fileno()), 3 if exclusive else 1, 0, 1, 0, overlap):
                raise OSError(ctypes.get_last_error(), shared("host.busy", "Кэш занят"))
        else:
            import fcntl
            fcntl.flock(file, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
    except OSError as error:
        file.close()
        raise ValueError(shared("host.locked", "Кэш занят другой операцией. Повторите позже.")) from error
    return file

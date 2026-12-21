"""Перевірки GUI, протоколу та спільних операцій без завантаження моделей."""

from concurrent.futures import Future
from contextlib import redirect_stdout
from dataclasses import asdict, replace
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
from threading import Event
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch
import wave

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
import transcribe as tr
import host
import i18n
from gui_bridge import Job
from gui_settings import Settings, SettingsStore

HAS_QT = importlib.util.find_spec("PySide6") is not None
if HAS_QT:
    import gui


class GuiTestCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.config = self.root / "config"
        self.venv = self.root / "venv"
        self.hub = self.root / "hub"
        self.video = self.root / "Запис з пробілами.wav"
        self.output = self.root / "Результати"
        self.output.mkdir()
        env = patch.dict(os.environ, {
            "HOME": str(self.root),
            "USERPROFILE": str(self.root),
            "LOCALAPPDATA": str(self.root / "local"),
            "VIDEO_TRANSCRIBER_CONFIG_DIR": str(self.config),
            "VIDEO_TRANSCRIBER_CACHE_DIR": str(self.root / "cache"),
            "VIDEO_TRANSCRIBER_VENV": str(self.venv),
            "HF_HUB_CACHE": str(self.hub),
        })
        env.start()
        self.addCleanup(env.stop)
        for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_OFFLINE", "HF_HOME",
                    "HUGGINGFACE_HUB_CACHE", "VIDEO_TRANSCRIBER_FFMPEG_DIR", "VIDEO_TRANSCRIBER_NO_PREVIEW",
                    "VIDEO_TRANSCRIBER_DEBUG_SHUTDOWN"):
            os.environ.pop(key, None)
        for name, value in (("TERMS", self.config / "terms.txt"), ("TOKEN", self.config / tr.TOKEN.name),
                            ("CONFIG", self.config), ("HUB", self.hub)):
            change = patch.object(tr, name, value)
            change.start()
            self.addCleanup(change.stop)
        previous = Path.cwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, previous)


class SettingsStoreTests(GuiTestCase):
    def test_history_round_trip_limit_order_uniqueness_and_disable(self):
        from editor import Style

        store = SettingsStore()
        defaults = Settings()
        self.assertEqual(store.settings, defaults)
        self.assertFalse(store.path.exists())
        settings = replace(defaults, output=str(self.output), model="large-v3-turbo", language="uk",
                           style=Style(font="Шрифт", size=48), rate=1.25, offline=True,
                           follow=False, fragment_language="en")
        store.update(settings=settings)
        paths = tuple(self.root / f"Проєкт {i}.sqlite" for i in range(12))
        for path in paths:
            path.touch()
            store.update(add=path)
        self.assertEqual(store.settings.recent, tuple(map(str, reversed(paths[2:]))))
        store.update(add=paths[5])
        expected = (str(paths[5]), *(str(p) for p in reversed(paths[2:]) if p != paths[5]))
        self.assertEqual(store.settings.recent, expected)
        reopened = SettingsStore()
        self.assertEqual(reopened.settings, replace(settings, recent=expected))
        self.assertIn("Проєкт", store.path.read_text(encoding="utf-8"))
        if not host.WINDOWS:
            self.assertEqual(store.path.stat().st_mode & 0o777, 0o600)
        reopened.update(remove=paths[5])
        self.assertEqual(reopened.settings.recent, expected[1:])
        reopened.update(clear=True)
        self.assertEqual(reopened.settings.recent, ())
        reopened.update(add=paths[0])
        reopened.update(settings=replace(reopened.settings, history=False))
        reopened.update(add=paths[1])
        self.assertFalse(SettingsStore().settings.history)
        self.assertEqual(SettingsStore().settings.recent, ())
        self.assertTrue(all(p.exists() for p in paths))

    def test_invalid_settings_defaults_and_preserves_unreadable_file(self):
        store = SettingsStore()
        self.config.mkdir()
        for raw in ("{", "[]", '{"version": 999}', '{"version": true}'):
            with self.subTest(raw=raw):
                store.path.write_text(raw, encoding="utf-8")
                reopened = SettingsStore()
                second = SettingsStore()
                self.assertEqual(reopened.settings, Settings())
                self.assertTrue(reopened.warning)
                self.assertTrue(second.warning)
                reopened.update(add=self.root / "example.sqlite")
                self.assertEqual(store.path.read_text(encoding="utf-8"), raw)
                reopened.update(settings=replace(Settings(), offline=True))
                self.assertEqual(reopened.warning, "")
                self.assertTrue(SettingsStore().settings.offline)
                second.update(settings=replace(second.settings, history=False))
                self.assertEqual(second.warning, "")
                self.assertEqual(SettingsStore().settings, replace(Settings(), offline=True, history=False))

        valid = self.root / "Дійсний.sqlite"
        raw = dict(version=1, model="unknown", language="uk", threads=True, rate=9.0,
                   output="relative", quality=-1, history=True, style=dict(asdict(Settings().style), size=0),
                   recent=[1, "relative.sqlite", str(self.output), str(valid), str(valid)])
        store.path.write_text(json.dumps(raw), encoding="utf-8")
        reopened = SettingsStore()
        self.assertEqual(reopened.warning, "")
        self.assertEqual(reopened.settings, replace(Settings(), language="uk", recent=(str(valid),)))

    def test_paths_take_effect_at_startup_and_environment_wins(self):
        os.environ.pop("HF_HUB_CACHE")
        os.environ.pop("VIDEO_TRANSCRIBER_CACHE_DIR")
        ffmpeg, hub, cache = (self.root / name for name in ("FFmpeg tools", "Моделі", "Кеш"))
        ffmpeg.mkdir()
        media_tool = ffmpeg / ("ffmpeg.exe" if host.WINDOWS else "ffmpeg")
        media_tool.touch()
        self.video.touch()
        store = SettingsStore()
        settings = replace(store.settings, ffmpeg=str(ffmpeg), hub=str(hub), cache=str(cache),
                           debug_shutdown=True)
        store.update(settings=settings)
        store.activate()
        self.assertNotIn("HF_HUB_CACHE", os.environ)
        self.assertNotIn("VIDEO_TRANSCRIBER_CACHE_DIR", os.environ)
        self.assertNotIn("VIDEO_TRANSCRIBER_FFMPEG_DIR", os.environ)
        self.assertNotIn("VIDEO_TRANSCRIBER_DEBUG_SHUTDOWN", os.environ)
        restarted = SettingsStore()
        cli_paths = subprocess.check_output([sys.executable, "-B", "-c",
                                             "import sys, json, transcribe as tr; from pathlib import Path; "
                                             "print(json.dumps([str(tr.HUB), "
                                             "str(tr.cache_dir(Path(sys.argv[1]), 'auto').parent)]))", str(self.video)],
                                            cwd=TOOLS, timeout=10)
        self.assertNotIn(str(hub), json.loads(cli_paths))
        self.assertNotIn(str(cache), json.loads(cli_paths))
        restarted.activate()
        self.assertEqual(tr.HUB, hub)
        self.assertEqual(host.media_tool("ffmpeg"), str(media_tool))
        self.assertEqual(tr.cache_dir(self.video, "auto").parent, cache)
        self.assertEqual(os.environ["VIDEO_TRANSCRIBER_DEBUG_SHUTDOWN"], "1")
        with patch.dict(os.environ, {"HF_HUB_CACHE": str(self.hub),
                                     "VIDEO_TRANSCRIBER_CACHE_DIR": str(self.root / "override cache"),
                                     "VIDEO_TRANSCRIBER_FFMPEG_DIR": str(self.root / "override tools"),
                                     "VIDEO_TRANSCRIBER_DEBUG_SHUTDOWN": "0"}):
            with patch.object(tr, "HUB", self.hub):
                overridden = SettingsStore()
                overridden.activate()
                self.assertEqual(tr.HUB, self.hub)
                self.assertEqual(tr.cache_dir(self.video, "auto").parent, self.root / "override cache")
                self.assertIsNone(host.executable("ffmpeg"))
                self.assertEqual(os.environ["VIDEO_TRANSCRIBER_DEBUG_SHUTDOWN"], "0")
                self.assertEqual(overridden.settings, settings)

    def test_write_failure_preserves_previous_settings_and_history(self):
        store = SettingsStore()
        store.update(add=self.root / "first.sqlite")
        previous = store.settings
        saved_bytes = store.path.read_bytes()
        with patch.object(tr, "atomic_write", side_effect=OSError("write failed")):
            with self.assertRaises(OSError):
                store.update(settings=replace(previous, history=False))
        self.assertEqual(store.settings, previous)
        self.assertEqual(store.path.read_bytes(), saved_bytes)


class JobTests(GuiTestCase):
    def start_job(self):
        job = Job()

        def cleanup():
            if not host.WINDOWS and job.process.poll() is None:
                try:
                    os.killpg(job.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            job.close()

        self.addCleanup(cleanup)
        return job

    def wait_events(self, job, *, until=None, reply=None):
        events = []
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            code = job.process.poll()
            for event in job.events():
                events.append(event)
                if reply:
                    reply(event)
                if until and event["event"] == until:
                    return events
            if code is not None:
                if until:
                    self.fail(f"Процес завершився з кодом {code} до події {until}: {events}")
                return events
            time.sleep(0.01)
        self.fail(f"Очікування подій вичерпано: {events}")

    def args(self, *flags):
        return ["--device", "cpu", "--threads", "1", "--output-dir=" + str(self.output),
                *flags, "--", str(self.video)]

    def run_job(self, *flags, answers=None):
        job = self.start_job()
        questions = {name: iter(values) for name, values in (answers or {}).items()}

        def reply(event):
            name = event["event"]
            if name == "ready":
                job.reply(self.args(*flags))
            elif name in ("confirm", "approve", "token"):
                self.assertIn(name, questions, f"Неочікуваний запит: {event}")
                job.reply(next(questions[name]))

        events = self.wait_events(job, reply=reply)
        for name, values in questions.items():
            self.assertEqual(list(values), [], f"Не було запиту {name}")
        return job.process.returncode, events

    def wave_file(self, seconds=1):
        if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
            self.skipTest("Потрібні встановлені FFmpeg та ffprobe")
        with wave.open(str(self.video), "wb") as output:
            output.setparams((1, 2, 1000, 0, "NONE", "not compressed"))
            output.writeframes(b"\x00\x00" * 1000 * seconds)

    def stub_runtime(self, worker="raise SystemExit('Unexpected worker')\n", *, packages_present=True,
                     cuda=False):
        # Локальний тестовий Python відповідає лише на перевірку залежностей і GPU.
        # Жоден виклик pip або Hugging Face не потрібен.
        if host.WINDOWS:
            self.skipTest("Тестове середовище з POSIX-скриптом замість Python")
        python = self.venv / "bin/python"
        python.parent.mkdir(parents=True, exist_ok=True)
        python.write_text("#!/usr/bin/env python3\nimport sys\n"
                          "if sys.argv[1] == '-c':\n"
                          "    if 'get_cuda_device_count' in sys.argv[2]:\n"
                          f"        print({int(cuda)})\n"
                          "        raise SystemExit(0)\n"
                          f"    if {cuda!r} and 'ctypes' in sys.argv[2]:\n"
                          "        raise SystemExit(1)\n"
                          f"    raise SystemExit({0 if packages_present else 1})\n" + worker, encoding="utf-8")
        python.chmod(0o700)
        (python.parent / "pip").touch()

    def cached_part(self, *, text="SYNTHETIC_PRIVATE_TEXT"):
        folder = tr.cache_dir(self.video, "auto", hotwords=", ".join(tr.read_terms()) or None)
        folder.mkdir(parents=True)
        part = folder / "000000.json"
        part.write_text(json.dumps([dict(start=0.0, end=0.5, text=text, segment=0)]), encoding="utf-8")
        return part

    def cached_model(self):
        folder = self.hub / ("models--" + tr.WHISPER.replace("/", "--")) / "snapshots" / "fixture"
        folder.mkdir(parents=True)
        for filename in tr.MODELS[tr.WHISPER]:
            (folder / filename).write_bytes(b"fixture")

    @unittest.skipIf(host.WINDOWS, "Перевірка POSIX-сокетів")
    def test_socket_buffers_incomplete_events(self):
        receiver, sender = socket.socketpair()
        with receiver, sender:
            job = Job.__new__(Job)
            job.channel = receiver
            job.buffer = b""
            os.write(sender.fileno(), b'{"event":"ready"}\n{"eve')
            self.assertEqual(list(job.events()), [{"event": "ready"}])
            os.write(sender.fileno(), b'nt":"part","index":1}\n{"event":"result"}\n')
            self.assertEqual(list(job.events()), [{"event": "part", "index": 1}, {"event": "result"}])
            self.assertEqual(job.buffer, b"")
            job.reply(["--", "Запис.wav"])
            self.assertEqual(json.loads(os.read(sender.fileno(), 1024)), ["--", "Запис.wav"])

    def test_job_uses_interface_language_independently_of_whisper(self):
        with patch.object(i18n, "_language", "uk"):
            code, events = self.run_job("--language", "en")
        self.assertNotEqual(code, 0)
        self.assertEqual([event["event"] for event in events], ["ready", "error"])
        self.assertIn("Файл не знайдено", events[-1]["message"])

    def test_job_ready_and_missing_source_error(self):
        code, events = self.run_job()
        self.assertNotEqual(code, 0)
        self.assertEqual([event["event"] for event in events], ["ready", "error"])
        self.assertIn("Файл не найден", events[-1]["message"])
        self.assertFalse(list(self.output.iterdir()))

    def test_decline_creating_directory_or_replacing_result(self):
        self.wave_file()
        self.stub_runtime()
        self.output.rmdir()
        code, events = self.run_job(answers={"confirm": [False]})
        self.assertEqual(code, 0)
        self.assertIn("Создать папку", events[1]["message"])
        self.assertEqual(events[-1]["event"], "cancelled")
        self.assertFalse(self.output.exists())
        self.output.mkdir()
        result = self.output / self.video.with_suffix(".txt").name
        result.write_text("PREVIOUS", encoding="utf-8")
        code, events = self.run_job(answers={"confirm": [False]})
        self.assertEqual(code, 0)
        self.assertIn("Заменить", next(event["message"] for event in events if event["event"] == "confirm"))
        self.assertEqual(events[-1]["event"], "cancelled")
        self.assertEqual(result.read_text(encoding="utf-8"), "PREVIOUS")
        self.assertFalse(any(event["event"] == "approve" for event in events))

    def test_download_refusal_offline_and_token_dialog_cancellation(self):
        self.wave_file()
        self.stub_runtime(packages_present=False)
        with patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}):
            code, events = self.run_job()
        self.assertNotEqual(code, 0)
        summary = next(event for event in events if event["event"] == "summary")
        self.assertTrue(summary["offline"])
        self.assertGreater(summary["total"], 0)
        self.assertTrue(summary["packages"])
        self.assertIn("Автономный режим", events[-1]["message"])
        self.assertFalse(any(event["event"] in ("approve", "install", "worker", "token") for event in events))
        for answers in ({"approve": [False]}, {"approve": [True], "token": [None]}):
            with self.subTest(answers=answers):
                code, events = self.run_job(answers=answers)
                self.assertEqual(code, 0)
                names = [event["event"] for event in events]
                self.assertLess(names.index("summary"), names.index("approve"))
                self.assertTrue(next(event["download"] for event in events if event["event"] == "approve"))
                self.assertEqual(names[-1], "cancelled")
                self.assertEqual("token" in names, "token" in answers)
                self.assertFalse({"install", "worker", "result"} & set(names))
        self.assertFalse(list(self.output.iterdir()))
        self.assertFalse((self.config / "hf_token").exists())
        self.assertFalse((self.root / "cache").exists())

    def test_pip_failure_emits_progress_but_omits_private_output_and_stops_processing(self):
        self.wave_file()
        self.cached_model()
        self.stub_runtime("""
assert sys.argv[1:3] == ['-m', 'pip']
if '--help' in sys.argv:
    raise SystemExit(0)
assert '--progress-bar' in sys.argv and 'raw' in sys.argv
sys.stdout.write('Downloading fixture_package-1.0.whl (40.0 MB)\\r')
sys.stdout.write('Progress 10000000 of 40000000\\r')
sys.stdout.write('ERROR: fixture private URL https://example.invalid/?secret=private_value\\n')
raise SystemExit(3)
""", packages_present=False)
        code, events = self.run_job("--debug", answers={"approve": [True]})
        self.assertNotEqual(code, 0)
        install = next(i for i, event in enumerate(events) if event["event"] == "install")
        self.assertEqual(events[install], {"event": "install", "cuda": False})
        progress = [event for event in events if event["event"] == "pip"]
        self.assertEqual(len(progress), 2)
        self.assertEqual(progress[0], dict(event="pip", action="download",
                                           package="fixture_package", total=40000000))
        self.assertEqual((progress[1]["done"], progress[1]["total"]), (10000000, 40000000))
        self.assertFalse(any(event["event"] in ("worker", "result") for event in events))
        self.assertFalse(list(self.output.iterdir()))
        raw_log = Path(next(event["path"] for event in events if event["event"] == "log")).read_text(encoding="utf-8")
        self.assertIn("CalledProcessError", raw_log)
        self.assertNotIn("private_value", raw_log + json.dumps(events))

    def test_cuda_pip_failure_continues_recognition_on_cpu(self):
        self.wave_file()
        self.cached_model()
        self.stub_runtime("""
if sys.argv[1:3] == ['-m', 'pip']:
    if '--help' in sys.argv:
        raise SystemExit(0)
    assert 'nvidia-cublas-cu12' in sys.argv
    print('Downloading nvidia_cublas_cu12-12.1.whl (590.0 MB)', flush=True)
    print('Progress 100000000 of 590000000', flush=True)
    raise SystemExit(3)
import json
from pathlib import Path
assert sys.argv[1:4] == ['-X', 'utf8', '-u']
assert sys.argv[-2:] == ['--_worker', 'recognize']
job = json.load(sys.stdin)
assert job['device'] == 'cpu'
for _, part in job['parts']:
    Path(part).write_text(json.dumps([dict(start=0, end=.5, text='fixture', segment=0)]), encoding='utf-8')
""", cuda=True)
        code, events = self.run_job("--device", "cuda", answers={"approve": [True]})
        self.assertEqual(code, 0, events)
        install = next(i for i, event in enumerate(events) if event["event"] == "install")
        self.assertTrue(events[install]["cuda"])
        self.assertEqual(events[install + 1]["event"], "pip")
        self.assertEqual(events[install + 2]["done"], 100000000)
        self.assertEqual(events[install + 3],
                         dict(event="status", message="Установка CUDA не удалась, продолжаю на CPU."))
        self.assertEqual(events[install + 4], dict(event="worker", task="recognize", device="cpu"))
        self.assertTrue(any(event["event"] == "result" for event in events))
        self.assertEqual((self.output / self.video.with_suffix(".txt").name).read_text(encoding="utf-8").strip(),
                         "[00:00:00.000 – 00:00:00.500] fixture")

    def test_cancelling_pip_stops_the_child_without_starting_recognition(self):
        self.wave_file()
        self.cached_model()
        marker = self.root / "pip-stopped"
        self.stub_runtime(f"""
import signal
import time
from pathlib import Path
assert sys.argv[1:3] == ['-m', 'pip']
if '--help' in sys.argv:
    raise SystemExit(0)
def stop(signum, frame):
    Path({str(marker)!r}).touch()
    raise SystemExit(1)
signal.signal(signal.SIGTERM, stop)
print('Downloading fixture-1.0.whl (40.0 MB)', flush=True)
print('Progress 10000000 of 40000000', flush=True)
while True:
    time.sleep(1)
""", packages_present=False)
        job = self.start_job()

        def reply(event):
            if event["event"] == "ready":
                job.reply(self.args())
            elif event["event"] == "approve":
                job.reply(True)
            elif event["event"] == "pip" and event.get("done") is not None:
                job.cancel()

        events = self.wait_events(job, reply=reply)
        self.assertTrue(job.cancelled)
        self.assertNotEqual(job.process.returncode, 0)
        self.assertTrue(any(event["event"] == "pip" and event.get("done") == 10000000 for event in events))
        self.assertFalse(any(event["event"] in ("worker", "result") for event in events))
        deadline = time.monotonic() + 5
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue(marker.exists())
        job.close()
        self.assertFalse(list(self.output.iterdir()))

    def test_token_saved_only_on_request_and_absent_from_events_and_log(self):
        self.wave_file()
        self.stub_runtime("""
import json
import os
job = json.load(sys.stdin)
assert job['token'] == 'dummy_fixture_token'
assert job['token'] not in ' '.join(sys.argv)
assert 'HF_TOKEN' not in os.environ
assert 'HUGGING_FACE_HUB_TOKEN' not in os.environ
with open(job['event_fd'], 'wb', closefd=False) as channel:
    channel.write(b'{"event":"status","message":"fixture token verified"}\\n')
raise SystemExit(1)
""")
        token = self.config / "hf_token"
        for save in (False, True):
            with self.subTest(save=save):
                code, events = self.run_job("--debug", answers={
                    "approve": [True], "token": [{"token": "dummy_fixture_token", "save": save}],
                })
                self.assertNotEqual(code, 0)
                self.assertTrue(any(event["event"] == "worker" and event["task"] == "download" for event in events))
                self.assertIn({"event": "status", "message": "fixture token verified"}, events)
                self.assertEqual(token.exists(), save)
                log = Path(next(event["path"] for event in events if event["event"] == "log"))
                self.assertNotIn("dummy_fixture_token", log.read_text(encoding="utf-8"))
                self.assertNotIn("dummy_fixture_token", json.dumps(events))
        self.assertEqual(token.read_text(encoding="utf-8"), "dummy_fixture_token")
        self.assertEqual(token.stat().st_mode & 0o777, 0o600)

    def test_structured_result_survives_removing_exports_and_cache(self):
        from editor import Line, Word

        self.wave_file()
        self.stub_runtime()
        part = self.cached_part()
        words = [tr.Word(0, .2, " Так", 0, .42), tr.Word(.2, .2, " а", 0),
                 tr.Word(.2, .5, " два слова", 0), tr.Word(.5, .9, " ні", 0, .8)]
        part.write_text(json.dumps([asdict(w) for w in words]), encoding="utf-8")
        job = self.start_job()

        def reply(event):
            if event["event"] == "ready":
                job.transcribe(self.args("--offline", "--speakers", "1"))
            elif event["event"] == "approve":
                job.reply(True)

        events = self.wait_events(job, reply=reply)
        self.assertEqual(job.process.returncode, 0, events)
        shutil.rmtree(self.output)
        shutil.rmtree(part.parent)
        expected = (Word(0, 3, 0, 200, .42), Word(16, 18, 500, 900, .8))
        self.assertEqual(job.result_lines(), [Line(0, 900, "Так а два слова ні", "Собеседник 1", expected)])
        job.result_path.write_text("[{", encoding="utf-8")
        with self.assertRaises(ValueError):
            job.result_lines()

    def test_cached_cli_data_reused_and_diagnostics_private(self):
        self.wave_file()
        self.stub_runtime()
        terms = tr.add_terms([], "PRIVATE_TEST_TERM")
        self.assertTrue(tr.save_terms([], terms))
        part = self.cached_part()
        previous = part.stat().st_mtime_ns
        with patch.dict(os.environ, {"HF_TOKEN": "dummy_private_token"}):
            code, events = self.run_job("--offline", "--debug", "--speakers", "1", answers={"approve": [True]})
        self.assertEqual(code, 0)
        cache = next(event for event in events if event["event"] == "cache")
        self.assertEqual((cache["ready"], cache["total"], cache["terms"]), (1, 1, 1))
        self.assertFalse(next(event["download"] for event in events if event["event"] == "approve"))
        self.assertFalse(any(event["event"] in ("worker", "install", "token") for event in events))
        self.assertEqual(part.stat().st_mtime_ns, previous)
        paths = {event["labeled"]: Path(event["path"]) for event in events if event["event"] == "result"}
        self.assertEqual(paths, {False: self.output / (self.video.stem + ".txt"),
                                 True: self.output / (self.video.stem + ".speakers.txt")})
        self.assertIn("SYNTHETIC_PRIVATE_TEXT", paths[False].read_text(encoding="utf-8"))
        self.assertIn("Собеседник 1: SYNTHETIC_PRIVATE_TEXT", paths[True].read_text(encoding="utf-8"))
        log = Path(next(event["path"] for event in events if event["event"] == "log"))
        self.assertEqual(log.stat().st_mode & 0o777, 0o600)
        raw = log.read_text(encoding="utf-8")
        for secret in ("PRIVATE_TEST_TERM", "dummy_private_token", "SYNTHETIC_PRIVATE_TEXT", str(self.root), self.video.name):
            self.assertNotIn(secret, raw)
        self.assertTrue({"start", "cache", "complete"}.issubset({json.loads(line)["event"] for line in raw.splitlines()}))

    def test_cancel_terminates_worker_cleans_audio_and_preserves_cache(self):
        self.wave_file(seconds=601)
        self.cached_model()
        part = self.cached_part()
        before = part.read_bytes()
        marker = self.root / "worker-state"
        self.stub_runtime(f"""
import json
import os
import signal
import tempfile
import time
from pathlib import Path
sys.path.insert(0, {str(TOOLS)!r})
import transcribe as tr
marker = Path({str(marker)!r})
def stop(signum, frame):
    marker.with_suffix('.stopped').touch()
    os._exit(0)
signal.signal(signal.SIGTERM, stop)
job = json.load(sys.stdin)
work = tempfile.TemporaryDirectory()
wav = Path(work.name) / 'audio.wav'
tr.extract(job['video'], 600, wav)
with open(job['event_fd'], 'wb', closefd=False) as channel:
    channel.write(b'{{"event":"status","message":"fixture ready"}}\\n')
marker.touch()
while True:
    time.sleep(1)
""")
        job = self.start_job()

        def reply(event):
            if event["event"] == "ready":
                job.reply(self.args("--offline"))
            elif event["event"] == "approve":
                job.reply(True)

        events = self.wait_events(job, until="status", reply=reply)
        self.assertEqual(events[-1]["message"], "fixture ready")
        deadline = time.monotonic() + 5
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue(marker.exists())
        temp_root = Path(job.temp.name)
        audio, = temp_root.rglob("audio.wav")
        with wave.open(str(audio), "rb") as extracted:
            self.assertEqual(extracted.getframerate(), 16000)
            self.assertGreater(extracted.getnframes(), 0)
        job.cancel()
        self.assertTrue(job.cancelled)
        job.cancel()
        self.wait_events(job)
        self.assertNotEqual(job.process.returncode, 0)
        stopped = marker.with_suffix(".stopped")
        deadline = time.monotonic() + 5
        while not stopped.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue(stopped.exists())
        self.assertTrue(audio.exists())
        job.close()
        self.assertFalse(temp_root.exists())
        self.assertEqual(part.read_bytes(), before)
        self.assertFalse(list(self.output.iterdir()))


class WindowsJobTests(GuiTestCase):
    def test_exit_windows_gui_targets_current_process_only(self):
        kernel = Mock()
        handle = kernel.GetCurrentProcess.return_value = object()
        kernel.TerminateProcess.return_value = 0
        with patch.object(host.ctypes, "WinDLL", create=True, return_value=kernel), \
             patch.object(host.ctypes, "get_last_error", create=True, return_value=5), \
             patch.object(host.ctypes, "WinError", create=True, return_value=OSError(5, "failure")):
            with self.assertRaises(OSError):
                host.exit_windows_gui()
        self.assertEqual(kernel.method_calls, [call.GetCurrentProcess(), call.TerminateProcess(handle, 0)])

    @unittest.skipUnless(os.name == "nt", "Windows API")
    def test_windows_gui_exit_in_disposable_process(self):
        result = subprocess.run([sys.executable, "-B", "-c",
                                 "import host; host.exit_windows_gui(); raise SystemExit(9)"],
                                cwd=TOOLS, timeout=10)
        self.assertEqual(result.returncode, 0)

    def test_pythonw_launches_hidden_console_worker_and_failed_cleanup_is_not_success(self):
        pythonw = self.root / "Python Home/pythonw.exe"
        with patch.object(host, "WINDOWS", True), patch.object(sys, "executable", str(pythonw)), \
             patch.object(sys, "_base_executable", str(pythonw)), patch.object(host, "ProcessTree"), \
             patch.object(subprocess, "CREATE_NO_WINDOW", 0x08000000, create=True), \
             patch.object(subprocess, "Popen") as popen:
            job = Job()
            self.addCleanup(job.temp.cleanup)
            self.assertEqual(popen.call_args.args[0][0], str(pythonw.with_name("python.exe")))
            self.assertEqual(popen.call_args.kwargs["creationflags"], subprocess.CREATE_NO_WINDOW)
            with patch.object(job.temp, "cleanup", side_effect=OSError("cleanup")), self.assertRaises(OSError):
                job.close()
            self.assertFalse(job.closed)

    def test_pipe_events_partial_requests_and_process_cleanup(self):
        process = Mock(pid=1234, returncode=None)
        process.poll.return_value = None
        process.stdin.write.side_effect = lambda packet: min(7, len(packet))
        with patch.object(host, "WINDOWS", True), patch.object(subprocess, "Popen", return_value=process) as popen, \
             patch.object(host, "ProcessTree") as tree, patch.object(socket, "socketpair") as socketpair, \
             patch.object(host, "read_pipe", side_effect=[b'{"event":"ready"}\n{"eve', b"",
                                                        b'nt":"result"}\n', b""]):
            job = Job()

            def cleanup():
                with patch.object(host, "WINDOWS", True):
                    job.close()

            self.addCleanup(cleanup)
            temp_root = Path(job.temp.name)
            audio = temp_root / "sample.wav"
            audio.write_bytes(b"fixture")
            command = popen.call_args.args[0]
            self.assertEqual(command[0], sys._base_executable)
            self.assertEqual(command[-1], "--_gui")
            self.assertEqual(popen.call_args.kwargs["stdin"], subprocess.PIPE)
            self.assertEqual(popen.call_args.kwargs["stdout"], subprocess.PIPE)
            self.assertNotIn("pass_fds", popen.call_args.kwargs)
            for variable in ("TMP", "TEMP", "TMPDIR"):
                self.assertEqual(popen.call_args.kwargs["env"][variable], str(temp_root))
            socketpair.assert_not_called()
            tree.assert_called_once_with(process.pid)
            self.assertEqual(list(job.events()), [{"event": "ready"}])
            self.assertEqual(list(job.events()), [{"event": "result"}])
            self.assertEqual(job.buffer, b"")
            job.reply(["--", "Запис.wav"])
            raw = b"".join(record.args[0][:7] for record in process.stdin.write.call_args_list)
            self.assertEqual(json.loads(raw), ["--", "Запис.wav"])
            job.cancel()
            job.cancel()
            self.assertTrue(job.cancelled)
            tree.return_value.close.assert_called_once_with()
            self.assertTrue(audio.exists())
            job.close()
            job.close()
            process.stdin.close.assert_called_once_with()
            process.stdout.close.assert_called_once_with()
            process.wait.assert_called_once_with()
            self.assertFalse(temp_root.exists())

    def test_windows_job_assignment_failure_stops_process_and_cleans_temp(self):
        process = Mock(pid=1234, returncode=None)
        with patch.object(host, "WINDOWS", True), patch.object(subprocess, "Popen", return_value=process) as popen, \
             patch.object(host, "ProcessTree", side_effect=OSError("fixture job assignment failure")), \
             self.assertRaisesRegex(OSError, "fixture job assignment failure"):
            Job()
        process.kill.assert_called_once_with()
        process.wait.assert_called_once_with()
        process.stdin.close.assert_called_once_with()
        process.stdout.close.assert_called_once_with()
        self.assertFalse(Path(popen.call_args.kwargs["env"]["TMPDIR"]).exists())


class SharedOperationsTests(GuiTestCase):
    def test_low_disk_space_rejected_before_gpu_check_or_processing(self):
        self.video.touch()
        with patch.object(tr, "CHANNEL", Mock()), patch.object(tr, "probe", return_value=1), \
             patch.object(tr.shutil, "disk_usage", return_value=SimpleNamespace(free=100)), \
             patch.object(tr, "gpu_available") as gpu, redirect_stdout(io.StringIO()), \
             self.assertRaisesRegex(SystemExit, "Нужно от 1 МБ"):
            tr.options(["--output-dir=" + str(self.output), "--", str(self.video)])
        gpu.assert_not_called()
        self.assertFalse(list(self.output.iterdir()))

    def test_dictionary_updates_preserve_newer_terms_and_order(self):
        initial = tr.read_terms()
        terms = tr.add_terms(initial, "  Нова   назва, API, api, ,Нова назва")
        self.assertEqual(terms, ["Нова назва", "API"])
        self.assertTrue(tr.save_terms(initial, terms))
        self.assertFalse(tr.save_terms(initial, ["Stale update"]))
        self.assertEqual(tr.read_terms(), terms)
        self.assertTrue(tr.save_terms(terms, terms[1:]))
        self.assertEqual(tr.read_terms(), ["API"])
        if not host.WINDOWS:
            self.assertEqual(tr.TERMS.stat().st_mode & 0o777, 0o600)

    def test_localized_speaker_output_and_mixed_language_rename(self):
        source = self.root / "demo.speakers.txt"
        stamp = "[00:00:00.000 – 00:00:01.000] "
        lines = []
        for code, label in (("en", "Speaker 1"), ("ru", "Собеседник 1"), ("uk", "Співрозмовник 1")):
            with self.subTest(code=code), patch.object(i18n, "_language", code):
                rows = []
                line = tr.render([tr.Word(0, 1, "A", 0)], [1], project_lines=rows)
                self.assertEqual(line, stamp + label + ": A\n")
                self.assertEqual(rows[0]["speaker"], label)
                lines.append(line)
                with self.assertRaises(ValueError):
                    tr.resolve_names(["1"], {"1": label})
        source.write_text("".join(lines) + stamp + "Speaker 2: B\n", encoding="utf-8")
        with patch.object(i18n, "_language", "uk"):
            text, groups = tr.read_speakers(source)
            self.assertEqual(len(groups["1"]), 3)
            target = tr.named_target(source)
            tr.save_speakers(target, text, tr.resolve_names(groups, {"1": "Аня"}))
            self.assertEqual(target.read_text(encoding="utf-8"),
                             (stamp + "Аня: A\n") * 3 + stamp + "Співрозмовник 2: B\n")

    def test_speaker_labels_preserve_source_and_reject_invalid_merges(self):
        source = self.root / "demo.speakers.txt"
        line = "[00:00:00.000 – 00:00:01.000] "
        original = (line + "Собеседник 1: A\r\n" + line + "Собеседник 2: B\r\n" + line + "Ім'я: C\r\n").encode()
        source.write_bytes(original)
        text, groups = tr.read_speakers(source)
        self.assertEqual(list(groups), ["1", "2"])
        self.assertEqual(list(tr.speaker_examples(groups["1"])), [line + "A"])
        for entries in ({"1": "=2", "2": "=1"}, {"1": "=9"}, {"1": "A:B"}):
            with self.subTest(entries=entries), self.assertRaises(ValueError):
                tr.resolve_names(groups, entries)
        names = tr.resolve_names(groups, {"1": "=2", "2": "Голос А"})
        target = tr.named_target(source)
        tr.save_speakers(target, text, names)
        self.assertEqual(source.read_bytes(), original)
        self.assertEqual(target.read_bytes(), original.replace("Собеседник 1".encode(), "Голос А".encode())
                         .replace("Собеседник 2".encode(), "Голос А".encode()))
        with self.assertRaises(SystemExit):
            tr.save_speakers(target, text, tr.resolve_names(groups, {}))


@unittest.skipIf(host.WINDOWS, "Перевірка POSIX-обгортки GUI")
class LauncherTests(GuiTestCase):
    def test_gui_install_refusal_and_offline_mode_create_no_environment(self):
        command = [str(TOOLS / "gui.sh")]
        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        python = bin_dir / "python3"
        python.write_text('#!/bin/sh\n[ "$1" = "-c" ]\n', encoding="utf-8")
        python.chmod(0o700)
        env = dict(os.environ, QT_QPA_PLATFORM="offscreen", PATH=str(bin_dir) + os.pathsep + os.environ["PATH"])
        declined = subprocess.run(command, input="\n", capture_output=True, text=True, env=env, timeout=10)
        self.assertEqual(declined.returncode, 0)
        self.assertIn("100 МБ", declined.stdout)
        offline = subprocess.run(command, input="y\n", capture_output=True, text=True,
                                 env=dict(env, HF_HUB_OFFLINE="1"), timeout=10)
        self.assertNotEqual(offline.returncode, 0)
        self.assertIn("Автономный режим", offline.stderr)
        self.assertFalse((self.root / ".local/share/video-transcriber/gui-venv").exists())


@unittest.skipUnless(HAS_QT, "PySide6 не встановлено")
class QtTests(GuiTestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.env = patch.dict(os.environ, {"QT_QPA_PLATFORM": "offscreen"})
        cls.env.start()
        cls.addClassCleanup(cls.env.stop)
        cls.app = QApplication.instance() or QApplication([])

    def wait_until(self, condition):
        from PySide6.QtTest import QTest

        deadline = time.monotonic() + 5
        while not condition() and time.monotonic() < deadline:
            QTest.qWait(10)
        self.assertTrue(condition())

    def close_window(self, window):
        with patch.object(gui, "message", return_value=True):
            window.close()
        self.wait_until(lambda: window.shutdown.ready_for_deletion)
        self.assertFalse(window.waiter.is_alive())

    def mock_player(self):
        from PySide6.QtCore import QTimer

        player = Mock(destroyed=Mock(name="destroyed"))
        # Для кожного повторного відкриття зберігаємо окремий обробник до наступного такту.
        player.deleteLater.side_effect = lambda: QTimer.singleShot(0, player.destroyed.connect.call_args.args[0])
        return player

    def test_pip_progress_uses_current_file_and_replaces_speed_after_five_seconds(self):
        tab = gui.Transcription(Mock())
        self.addCleanup(tab.close)
        with patch.object(gui.time, "monotonic", return_value=10) as now:
            tab.handle(dict(event="install", cuda=True))
            self.assertEqual(tab.stage.text(), "Установка библиотек CUDA")
            history = tab.history.toPlainText()
            tab.handle(dict(event="pip", action="collect", package="package-a", total=None))
            self.assertEqual(tab.stage.text(), "Подбор пакета · package-a")
            tab.handle(dict(event="pip", action="download", package="package-a", total=10000000))
            self.assertEqual(tab.stage.text(), "Загрузка · package-a · 10.00 МБ")
            self.assertEqual((tab.bar.minimum(), tab.bar.maximum()), (0, 0))
            tab.handle(dict(event="pip", action="download", package="package-a", done=4000000,
                            total=10000000, speed=2000000, elapsed=2))
            self.assertEqual(tab.stage.text(), "Загрузка · package-a · 4.00 / 10.00 МБ · 40%")
            self.assertEqual((tab.bar.minimum(), tab.bar.maximum(), tab.bar.value()), (0, 100, 40))
            self.assertIn("Прошло 00:00:02", tab.estimate.text())
            self.assertIn("2.00 МБ/с", tab.estimate.text())
            self.assertIn("Осталось для файла ~00:00:03", tab.estimate.text())
            now.return_value = 14.999
            tab.update_timing()
            self.assertIn("2.00 МБ/с", tab.estimate.text())
            self.assertNotIn("Без обновлений", tab.estimate.text())
            now.return_value = 15
            tab.update_timing()
            self.assertIn("Без обновлений 00:00:05", tab.estimate.text())
            self.assertNotIn("МБ/с", tab.estimate.text())
            self.assertNotIn("Осталось", tab.estimate.text())
            tab.handle(dict(event="pip", action="download", package="package-a", done=6000000,
                            total=10000000, speed=1000000, elapsed=7))
            self.assertEqual(tab.bar.value(), 60)
            self.assertIn("1.00 МБ/с", tab.estimate.text())
            self.assertNotIn("Без обновлений", tab.estimate.text())
            now.return_value = 16
            tab.handle(dict(event="pip", action="cache", package="package-b", total=3000000))
            self.assertEqual(tab.stage.text(), "Из кэша · package-b · 3.00 МБ")
            self.assertEqual((tab.bar.minimum(), tab.bar.maximum()), (0, 0))
            self.assertNotIn("МБ/с", tab.estimate.text())
            tab.handle(dict(event="pip", action="download", package="package-c", done=500000,
                            total=None, speed=250000, elapsed=2))
            self.assertEqual(tab.stage.text(), "Загрузка · package-c · 0.50 МБ")
            self.assertEqual((tab.bar.minimum(), tab.bar.maximum()), (0, 0))
            self.assertIn("0.25 МБ/с", tab.estimate.text())
            self.assertNotIn("Осталось", tab.estimate.text())
            tab.handle(dict(event="pip", action="install", package="package-a, package-b …"))
            self.assertEqual(tab.stage.text(), "Установка · package-a, package-b …")
            self.assertNotIn("МБ/с", tab.estimate.text())
            self.assertEqual(tab.history.toPlainText(), history)
            fallback = "Установка CUDA не удалась, продолжаю на CPU."
            tab.handle(dict(event="status", message=fallback))
            self.assertIsNone(tab.pip)
            self.assertEqual(tab.stage.text(), fallback)
            tab.handle(dict(event="worker", task="recognize", device="cpu"))
            self.assertEqual(tab.stage.text(), "Распознавание · CPU")
            self.assertEqual(tab.history.toPlainText().splitlines(),
                             ["Установка библиотек CUDA", fallback, "Распознавание · CPU"])

    def test_pip_progress_clears_on_failure_and_cancellation(self):
        tab = gui.Transcription(Mock())
        self.addCleanup(tab.close)
        tab.project = SimpleNamespace(lines=[])
        tab.editor = Mock()
        progress = dict(event="pip", action="download", package="package", done=4000000,
                        total=10000000, speed=2000000, elapsed=2)
        for cancelled in (False, True):
            with self.subTest(cancelled=cancelled):
                job = tab.job = Mock(cancelled=False)
                job.process.poll.return_value = None
                job.events.return_value = [progress]
                job.cancel.side_effect = lambda: setattr(job, "cancelled", True)
                tab.history.clear()
                tab.error = None
                tab.declined = False
                tab.settings.setEnabled(False)
                tab.stop.setEnabled(True)
                tab.handle(dict(event="install", cuda=False))
                tab.poll()
                self.assertEqual(tab.bar.value(), 40)
                if cancelled:
                    tab.cancel()
                    self.assertFalse(tab.stop.isEnabled())
                    job.cancel.assert_called_once_with()
                    tab.poll()  # Після зупинки можуть прийти вже буферизовані події pip.
                    self.assertEqual(tab.stage.text(), "Остановка")
                    self.assertIsNone(tab.pip)
                job.process.poll.return_value = 1
                tab.poll()
                self.assertIsNone(tab.job)
                self.assertIsNone(tab.pip)
                self.assertEqual(tab.stage.text(), "Остановлено" if cancelled else "Обработка прервана")
                self.assertEqual(tab.estimate.text(), "")
                self.assertEqual((tab.bar.minimum(), tab.bar.maximum(), tab.bar.value()), (0, 100, 0))
                self.assertTrue(tab.settings.isEnabled())
                self.assertTrue(tab.stop.isHidden())
                self.assertNotIn("40%", tab.history.toPlainText())
                if not cancelled:
                    self.assertIn("Ошибка на этапе «Установка пакетов»", tab.history.toPlainText())
                job.result_lines.assert_not_called()
                job.close.assert_called_once_with()

    def test_export_filter_spacing_preserves_mp4_track_and_burn_modes(self):
        import editor_gui

        with patch.object(i18n, "_language", "en"):
            for selected, burn in (("MP4  track (*.mp4)", False), ("Burn  into MP4 (*.mp4)", True)):
                with self.subTest(selected=selected):
                    editor = Mock(jobs={})
                    editor.project = SimpleNamespace(exports=self.output, source_key=None, path=self.video)
                    target = str(self.output / "edited")
                    with patch.object(editor_gui.QFileDialog, "getSaveFileName", return_value=(target, selected)), \
                            patch.object(editor_gui, "message") as notice:
                        editor_gui.Editor.export(editor)
                    notice.assert_not_called()
                    task, _ = editor.jobs["export"]
                    editor.executor.submit.assert_called_once_with(task.export, editor.project,
                                                                   target + ".mp4", burn=burn)

    def test_interface_language_after_restart_preserves_recognition_languages(self):
        self.config.mkdir()
        SettingsStore().path.write_text(json.dumps({
            "version": 1, "language": "uk", "fragment_language": "en",
        }), encoding="utf-8")
        self.addCleanup(setattr, i18n, "_language", i18n._language)
        for code, title, tabs, next_code in (
            ("ru", "Настройки", ["Транскрипция", "Словарь", "Собеседники", "Редактор"], "en"),
            ("en", "Settings", ["Transcription", "Dictionary", "Speakers", "Editor"], "uk"),
            ("uk", "Налаштування", ["Транскрипція", "Словник", "Співрозмовники", "Редактор"], "ru"),
        ):
            with self.subTest(code=code):
                window = gui.Window()
                try:
                    self.assertFalse(window.store.warning)
                    self.assertEqual(window.preferences.text(), title)
                    self.assertEqual([window.tabs.tabText(i) for i in range(window.tabs.count())], tabs)
                    dialog = gui.SettingsDialog(window, window.store, window.apply_settings)
                    self.assertEqual(dialog.windowTitle(), title)
                    choice = dialog.fields["ui_language"]
                    self.assertEqual(choice.currentData(), code)
                    self.assertEqual(dialog.fields["language"].currentData(), "uk")
                    self.assertEqual(dialog.fields["fragment_language"].currentData(), "en")
                    choice.setCurrentIndex(choice.findData(next_code))
                    self.assertTrue(dialog.apply())
                    self.assertEqual(dialog.status.text(), i18n.t("settings.restart"))
                    self.assertEqual(i18n.current_language(), code)
                    self.assertEqual(window.transcription.language.currentData(), "uk")
                    self.assertEqual(SettingsStore().settings.ui_language, next_code)
                    dialog.reject()
                finally:
                    self.close_window(window)

    def test_settings_dialog_apply_cancel_reset_and_invalid_paths(self):
        from PySide6.QtWidgets import QDialog
        from settings_dialog import SettingsDialog

        window = gui.Window()
        self.addCleanup(self.close_window, window)
        dialog = SettingsDialog(window, window.store, window.apply_settings)
        fields = dialog.fields
        self.assertTrue(fields["copy_media"].isChecked())
        self.assertFalse(fields["ask_location"].isChecked())
        fields["projects"].edit.setText(str(self.root / "Projects"))
        fields["copy_media"].setChecked(False)
        fields["ask_location"].setChecked(True)
        fields["output"].edit.setText(str(self.output))
        fields["model"].setCurrentIndex(fields["model"].findData("large-v3"))
        fields["fragment_model"].setCurrentIndex(fields["fragment_model"].findData("large-v3-turbo"))
        fields["fragment_device"].setCurrentIndex(fields["fragment_device"].findData("cuda"))
        fields["language"].setCurrentIndex(fields["language"].findData("uk"))
        fields["device"].setCurrentIndex(fields["device"].findData("cpu"))
        fields["split"].setChecked(True)
        fields["speakers"].setValue(2)
        fields["offline"].setChecked(True)
        fields["debug"].setChecked(True)
        self.assertFalse(window.store.path.exists())
        self.assertTrue(dialog.apply())
        persisted = SettingsStore().settings
        self.assertEqual(window.store.settings, persisted)
        self.assertEqual(persisted.projects, str(self.root / "Projects"))
        self.assertFalse(persisted.copy_media)
        self.assertTrue(persisted.ask_location)
        self.assertEqual(window.transcription.options(), [
            "--output-dir=" + str(self.output), "--threads", str(persisted.threads),
            "--model", "large-v3", "--device", "cpu", "--language", "uk",
            "--speakers", "2", "--debug", "--offline", "--", "",
        ])
        self.assertEqual(persisted.fragment_model, "large-v3-turbo")
        self.assertEqual(persisted.fragment_device, "cuda")
        self.assertEqual(window.editor.defaults.fragment_model, persisted.fragment_model)
        self.assertEqual(window.editor.defaults.fragment_device, persisted.fragment_device)
        with patch("editor_gui.message") as notify, patch("editor_gui.QProcess") as process:
            window.editor.install_player()
            self.assertIn("автономном", notify.call_args.args[1])
            process.assert_not_called()

        self.video.touch()
        for path in ("relative", str(self.video)):
            with self.subTest(path=path):
                fields["output"].edit.setText(path)
                self.assertFalse(dialog.apply())
                self.assertEqual(SettingsStore().settings, persisted)
        dialog.reset()
        self.assertEqual(fields["model"].currentData(), Settings().model)
        dialog.reject()
        self.assertEqual(SettingsStore().settings, persisted)

        reopened = SettingsDialog(window, window.store, window.apply_settings)
        self.assertEqual(reopened.fields["model"].currentData(), persisted.model)
        reopened.reset()
        reopened.save()
        self.assertEqual(reopened.result(), QDialog.Accepted)
        self.assertEqual(SettingsStore().settings, Settings())
        self.assertNotIn("--offline", window.transcription.options())
        self.assertEqual(window.transcription.model.currentData(), Settings().model)

    def test_settings_environment_offline_override_and_busy_guard(self):
        from settings_dialog import SettingsDialog

        store = SettingsStore()
        store.update(settings=replace(store.settings, offline=True, cache=str(self.root / "saved cache")))
        with patch.dict(os.environ, {"HF_HUB_OFFLINE": "0"}):
            window = gui.Window()
            self.addCleanup(self.close_window, window)
            dialog = SettingsDialog(window, window.store, window.apply_settings)
            self.assertFalse(dialog.fields["offline"].isEnabled())
            self.assertFalse(dialog.fields["offline"].isChecked())
            self.assertNotIn("--offline", window.transcription.options())
            self.assertFalse(dialog.fields["cache"].isEnabled())
            self.assertEqual(dialog.fields["cache"].edit.text(), os.environ["VIDEO_TRANSCRIBER_CACHE_DIR"])
            dialog.reset()
            self.assertTrue(dialog.apply())
            self.assertTrue(SettingsStore().settings.offline)
            self.assertEqual(SettingsStore().settings.cache, str(self.root / "saved cache"))
        with patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}):
            overridden = gui.Window()
            self.addCleanup(self.close_window, overridden)
            self.assertTrue(overridden.transcription.offline.isChecked())
            self.assertFalse(overridden.transcription.offline.isEnabled())
            self.assertIn("--offline", overridden.transcription.options())

        with patch.object(gui, "message") as notice, patch.object(gui, "SettingsDialog") as dialog_type:
            window.editor.busy(True)
            window.show_settings()
            window.editor.busy(False)
            window.transcription.job = Mock()
            try:
                window.show_settings()
            finally:
                window.transcription.job = None
            self.assertEqual(notice.call_count, 2)
            dialog_type.assert_not_called()

    def test_settings_dialog_merges_changes_from_two_stores(self):
        from PySide6.QtWidgets import QWidget
        from settings_dialog import SettingsDialog

        parent = QWidget()
        self.addCleanup(parent.close)
        first = SettingsStore()
        first.update(add=self.root / "first.sqlite")
        second = SettingsStore()
        first_dialog = SettingsDialog(parent, first, Mock())
        second_dialog = SettingsDialog(parent, second, Mock())
        first_dialog.fields["history"].setChecked(False)
        first_dialog.fields["offline"].setChecked(True)
        self.assertTrue(first_dialog.apply())

        # Поновлення історії читає актуальний файл, поки поля діалогу ще містять початкові значення.
        second.update(add=self.root / "second.sqlite")
        self.assertFalse(second.settings.history)
        self.assertTrue(second_dialog.fields["history"].isChecked())
        self.assertFalse(second_dialog.fields["offline"].isChecked())
        second_dialog.fields["model"].setCurrentIndex(second_dialog.fields["model"].findData("large-v3-turbo"))
        self.assertTrue(second_dialog.apply())
        expected = replace(Settings(), history=False, offline=True, model="large-v3-turbo")
        self.assertEqual(second.settings, expected)
        self.assertEqual(SettingsStore().settings, expected)
        self.assertFalse(second_dialog.fields["history"].isChecked())
        self.assertTrue(second_dialog.fields["offline"].isChecked())

    def test_replaced_external_recording_imports_a_new_project_before_launch(self):
        import editor_gui
        from editor import Line, Project
        from project_files import MediaImport

        self.video.touch()
        SettingsStore().update(settings=replace(Settings(), projects=str(self.output), copy_media=False))
        window = gui.Window()
        self.addCleanup(self.close_window, window)
        tab = window.transcription
        with patch.object(editor_gui, "QMediaPlayer", None), patch("editor.duration", return_value=5000), \
             patch.object(editor_gui.MediaTask, "waveform", return_value=bytearray()), \
             patch.object(tab, "run_job") as launch:
            original = MediaImport(self.video, self.output, copy=False).run()
            original.add_version([Line(0, 500, "Оригінал")], "A")
            window.editor.load(original)
            self.wait_until(lambda: not window.editor.jobs)
            self.video.write_bytes(b"replacement")
            tab.start()
            launch.assert_not_called()
            self.wait_until(lambda: tab.job is None)
            launch.assert_called_once()
            self.assertNotEqual(tab.project.path, original.path)
            self.assertEqual(tab.project.media, self.video)
            self.assertEqual(tab.project.versions, {})
            self.assertEqual(Project.open(original.path).lines[0].text, "Оригінал")

    def test_cancel_completed_import_before_poll_keeps_database_without_launch(self):
        from editor import Project

        self.video.write_bytes(b"audio")
        SettingsStore().update(settings=replace(Settings(), projects=str(self.output)))
        window = gui.Window()
        self.addCleanup(self.close_window, window)
        tab = window.transcription
        with patch("editor.duration", return_value=5000), patch.object(tab, "run_job") as launch, \
             patch.object(window.editor, "load") as load:
            tab.video.edit.setText(str(self.video))
            tab.start()
            # Не запускаємо цикл подій Qt між завершенням копіювання та скасуванням.
            project = tab.future.result(timeout=5)
            tab.cancel()
            tab.poll()
            load.assert_not_called()
            launch.assert_not_called()
            self.assertIsNone(tab.job)
            self.assertTrue(tab.settings.isEnabled())
            self.assertEqual(Project.open(project.path).media.read_bytes(), b"audio")

    def test_other_txt_adds_version_but_video_and_txt_creates_separate_database(self):
        import editor_gui
        from editor import Line, Project
        from project_files import MediaImport

        self.video.touch()
        text = self.root / "Другий.txt"
        text.write_text("[00:00:00.000 – 00:00:01.000] Другий\n", encoding="utf-8")
        target = self.root / "Окремий.sqlite"
        window = gui.Window()
        self.addCleanup(self.close_window, window)
        edit = window.editor
        with patch.object(editor_gui, "QMediaPlayer", None), patch("editor.duration", return_value=5000), \
             patch.object(editor_gui.MediaTask, "waveform", return_value=bytearray()), \
             patch.object(editor_gui.QFileDialog, "getOpenFileName") as choose, \
             patch.object(editor_gui.QFileDialog, "getSaveFileName", return_value=(str(target), "")) as save:
            project = MediaImport(self.video, self.output).run()
            project.add_version([Line(0, 500, "Перший")], "A")
            edit.load(project)
            self.wait_until(lambda: not edit.jobs)
            choose.side_effect = [(str(text), ""), (str(project.media), ""), (str(text), "")]
            edit.other_txt.click()
            self.wait_until(lambda: not edit.jobs)
            save.assert_not_called()
            self.assertEqual(edit.project.path, project.path)
            self.assertEqual(edit.project.active, 2)
            self.assertEqual(edit.project.lines[0].text, "Другий")
            edit.create.click()
            self.wait_until(lambda: not edit.jobs)
            save.assert_called_once()
            self.assertEqual(edit.project.path, target)
            self.assertEqual(edit.project.media, project.media)
            self.assertEqual(edit.project.active, 1)
            self.assertEqual(Project.open(project.path).versions, {1: "A", 2: text.name})

    def test_auto_import_runs_and_version_selection(self):
        import editor_gui
        from editor import Line, Project

        self.video.touch()
        SettingsStore().update(settings=replace(Settings(), ask_location=True, copy_media=False))
        window = gui.Window()
        self.addCleanup(self.close_window, window)
        tab, edit = window.transcription, window.editor
        with patch.object(editor_gui, "QMediaPlayer", None), \
             patch("editor.duration", return_value=5000), \
             patch.object(editor_gui.MediaTask, "waveform", return_value=bytearray()), \
             patch.object(gui.QFileDialog, "getExistingDirectory", side_effect=["", str(self.output)]):
            tab.video.edit.setText(str(self.video))
            self.wait_until(lambda: not tab.import_timer.isActive())
            self.assertIsNone(tab.project)
            self.assertIsNone(tab.job)
            tab.video.edit.returnPressed.emit()
            self.wait_until(lambda: tab.job is None)
            project = edit.project
            self.assertIs(tab.project, project)
            self.assertEqual(project.path, self.output / self.video.stem / "project.sqlite")
            self.assertEqual(project.media, self.video)
            self.assertEqual(tab.output.value(), str(project.exports))
            previous = project.exports / (project.media.stem + ".txt")
            previous.write_bytes(b"original")
            for code, cancelled, count in [(0, False, 1), (1, False, 1), (0, True, 1), (0, False, 2)]:
                with patch.object(gui, "Job") as new_job:
                    job = new_job.return_value
                    job.cancelled = cancelled
                    job.process.poll.return_value = code
                    job.result_lines.return_value = [Line(100, 900, str(count), "Собеседник 1")]
                    tab.start()
                    self.assertEqual(Path(tab.run_output).parent, project.exports)
                    self.assertEqual(previous.read_bytes(), b"original")
                    tab.poll()
                    job.close.assert_called_once()
                    self.assertEqual(job.result_lines.called, not (code or cancelled))
                self.assertEqual(Project.open(project.path).active, count)
            self.assertEqual(edit.versions.count(), 2)
            edit.versions.activated.emit(0)
            self.assertEqual(tab.version, 1)
            self.assertEqual(Project.open(project.path).lines[0].text, "1")

    def test_recent_projects_quick_open_remove_clear_and_subtitle_defaults(self):
        import editor_gui
        from editor import Project, Style
        from settings_dialog import SettingsDialog

        self.video.touch()
        source = self.root / "fixture.txt"
        source.write_text("[00:00:00.100 – 00:00:01.000] A\n", encoding="utf-8")
        previous_path = self.root / "Проєкт & старий.sqlite"
        new_path = self.root / "Новий.sqlite"
        missing = self.root / "Відсутній.sqlite"
        window = gui.Window()
        self.addCleanup(self.close_window, window)
        edit = window.editor
        dialog = SettingsDialog(window, window.store, window.apply_settings)
        style = Style(size=52, color="#fedcba")
        with patch.object(editor_gui, "QMediaPlayer", None), \
             patch("editor.duration", return_value=120000), \
             patch.object(editor_gui.MediaTask, "waveform", return_value=bytearray()):
            previous = Project.create(previous_path, self.video, source)
            edit.load(previous)
            dialog.show_style(style)
            dialog.fields["quality"].setCurrentIndex(3)
            dialog.fields["rate"].setCurrentIndex(dialog.fields["rate"].findData(1.5))
            dialog.fields["zoom"].setCurrentIndex(dialog.fields["zoom"].findData(10000))
            dialog.fields["follow"].setChecked(False)
            self.assertTrue(dialog.apply())
            self.assertEqual(previous.style, Style())
            self.assertEqual(Project.open(previous_path).style, Style())
            self.assertEqual(edit.quality.currentIndex(), 3)
            self.assertEqual(edit.rate.currentData(), 1.5)
            self.assertEqual(edit.timeline.span, 10000)
            self.assertFalse(edit.follow.isChecked())
            with patch.object(editor_gui.QFileDialog, "getSaveFileName", return_value=(str(new_path), "")):
                edit.new_project(self.video, source)
                self.wait_until(lambda: not edit.jobs)
            self.assertEqual(edit.project.path, new_path)
            self.assertEqual(Project.open(new_path).style, style)
            self.assertEqual(window.store.settings.recent, (str(new_path), str(previous_path)))

            edit.show_recent()
            old_action = edit.recent_menu.actions()[1]
            self.assertEqual(old_action.toolTip(), str(previous_path))
            self.assertIn("&&", old_action.text())
            edit.busy(True)
            self.assertFalse(edit.recent.isEnabled())
            with patch.object(edit, "start_project") as start, patch.object(edit, "save_edit", return_value=True) as save:
                old_action.trigger()
                start.assert_not_called()
                save.assert_not_called()
            edit.busy(False)
            edit.phrase.clear()
            self.assertTrue(edit.dirty)
            with patch.object(edit, "start_project") as start, patch.object(editor_gui, "message") as notice:
                old_action.trigger()
                start.assert_not_called()
                notice.assert_called_once()
            self.assertTrue(edit.dirty)
            self.assertEqual(Project.open(new_path).lines[0].text, "A")
            edit.phrase.setPlainText("Уточнено")
            old_action.trigger()
            self.wait_until(lambda: not edit.jobs)
            self.assertEqual(Project.open(new_path).lines[0].text, "Уточнено")
            self.assertEqual(edit.project.path, previous_path)
            self.assertEqual(edit.project.style, Style())
            self.assertEqual(window.store.settings.recent, (str(previous_path), str(new_path)))

        broken = self.root / "Пошкоджений.sqlite"
        broken.write_bytes(b"not a database")
        with patch.object(editor_gui.QFileDialog, "getOpenFileName", return_value=(str(broken), "")), \
             patch.object(editor_gui, "message") as notice:
            edit.open_project()
            self.wait_until(lambda: not edit.jobs)
            notice.assert_called_once()
        self.assertEqual(edit.project.path, previous_path)
        self.assertNotIn(str(broken), window.store.settings.recent)
        edit.change_history(add=missing)
        edit.show_recent()
        with patch.object(editor_gui, "message", return_value=False):
            edit.recent_menu.actions()[0].trigger()
        self.assertIn(str(missing), window.store.settings.recent)
        with patch.object(editor_gui, "message", return_value=True):
            edit.recent_menu.actions()[0].trigger()
        self.assertNotIn(str(missing), window.store.settings.recent)
        edit.show_recent()
        edit.remove_menu.actions()[1].trigger()
        self.assertEqual(window.store.settings.recent, (str(previous_path),))
        with patch.object(editor_gui, "message", return_value=True):
            edit.clear_history()
        self.assertEqual(window.store.settings.recent, ())
        self.assertFalse(edit.recent.isEnabled())
        edit.change_history(add=previous_path)
        dialog.fields["history"].setChecked(False)
        self.assertTrue(dialog.apply())
        self.assertTrue(edit.recent.isHidden())
        self.assertEqual(SettingsStore().settings.recent, ())
        self.assertTrue(previous_path.exists())
        self.assertTrue(new_path.exists())

    def test_fragment_recognition_uses_settings_and_cached_model_fallback(self):
        import editor_gui
        from editor import Fragment, Line
        from PySide6.QtWidgets import QWidget

        self.video.touch()
        parent = QWidget()
        self.addCleanup(parent.close)
        parent.project = SimpleNamespace(media=self.video)
        parent.executor = Mock()
        parent.pending_players = set()
        parent.defaults = replace(Settings(), fragment_model="large-v3", fragment_language="uk",
                                  fragment_device="cuda")
        fragment = Fragment.select(Line(0, 1000, "Текст"))
        with patch.object(editor_gui, "QMediaPlayer", None), \
             patch.object(tr, "PYTHON", Path(sys.executable)), \
             patch.object(host, "executable", return_value=True), \
             patch.object(tr, "cached_model", return_value=(self.hub, {})):
            dialog = editor_gui.RecognitionDialog(parent, fragment, False)
            self.assertTrue(dialog.run_btn.isEnabled())
            self.assertEqual(dialog.model.currentData(), "large-v3")
            self.assertEqual(dialog.language.currentData(), "uk")
            self.assertEqual(dialog.device.currentData(), "cuda")
            future = Future()
            future.set_result(Line(0, 1000, "Після"))
            parent.executor.submit.return_value = future
            dialog.run_btn.click()
            self.assertEqual(parent.executor.submit.call_args.kwargs["device"], "cuda")
            self.assertEqual(parent.executor.submit.call_args.args[3], "large-v3")
            dialog.task.device_info = "Ошибка CUDA · повтор на CPU"
            dialog.poll()
            self.assertIn("повтор на CPU", dialog.device_info.text())
            self.assertTrue(dialog.apply_btn.isEnabled())
            dialog.device.setCurrentIndex(dialog.device.findData("cpu"))
            self.assertFalse(dialog.apply_btn.isEnabled())
            dialog.reject()
        with patch.object(editor_gui, "QMediaPlayer", None), \
             patch.object(tr, "PYTHON", Path(sys.executable)), \
             patch.object(host, "executable", return_value=True), \
             patch.object(tr, "cached_model", side_effect=lambda repo: (self.hub, {} if repo == tr.WHISPER
                                                                         else {"model.bin": 1})):
            dialog = editor_gui.RecognitionDialog(parent, fragment, False)
            self.assertEqual(dialog.model.currentData(), "small")
            self.assertEqual(dialog.model.count(), 1)
            self.assertEqual(dialog.language.currentData(), "uk")
            dialog.reject()

    def test_model_manager_lists_models_and_requires_consent_for_download_and_removal(self):
        import model_cache
        import settings_dialog
        from PySide6.QtWidgets import QWidget
        from settings_dialog import SettingsDialog

        parent = QWidget()
        self.addCleanup(parent.close)
        dialog = SettingsDialog(parent, SettingsStore(), Mock())
        self.assertEqual(set(dialog.model_rows), {*tr.WHISPER_MODELS.values(), tr.SPEAKER, model_cache.MOSS})
        for caption, fetch, remove in dialog.model_rows.values():
            self.assertIn("Нет", caption.text())
            self.assertTrue(fetch.isEnabled())
            self.assertFalse(remove.isEnabled())
        snapshot = self.hub / ("models--" + tr.LARGE.replace("/", "--")) / "snapshots/revision"
        snapshot.mkdir(parents=True)
        model_file = snapshot / "model.bin"
        model_file.write_bytes(b"fixture")
        expected_missing = sum(tr.MODELS[tr.LARGE].values()) - tr.MODELS[tr.LARGE]["model.bin"]
        dialog.refresh_model()
        caption, fetch, remove = dialog.model_rows[tr.LARGE]
        self.assertIn("Частично", caption.text())
        self.assertEqual(caption.toolTip(), str(snapshot))
        self.assertIn(f"{expected_missing / 1e6:.1f}", fetch.text())
        self.assertTrue(remove.isEnabled())

        with patch.object(tr, "PYTHON", Path(sys.executable)), \
             patch.object(settings_dialog, "message", return_value=False) as confirm, \
             patch.object(settings_dialog, "QProcess") as process_type:
            process = process_type.return_value
            dialog.fields["offline"].setChecked(True)
            fetch.click()
            confirm.assert_not_called()
            process_type.assert_not_called()
            dialog.fields["offline"].setChecked(False)
            fetch.click()
            self.assertIn(tr.LARGE, confirm.call_args.args[1])
            process_type.assert_not_called()
            confirm.return_value = True
            fetch.click()
            self.assertEqual(process.start.call_args.args[1][-2:], [tr.LARGE, str(expected_missing)])
            self.assertFalse(fetch.isEnabled())
            self.assertFalse(remove.isEnabled())
            self.assertEqual(process.setProcessEnvironment.call_args.args[0].value("HF_HUB_CACHE"), str(self.hub))
            with self.assertRaises(ValueError):
                host.model_guard(self.hub, exclusive=True)
            dialog.stop_model()
            process.kill.assert_called_once()
            dialog.finish_model(1)
            self.assertIn("отменена", dialog.status.text())
            self.assertTrue(model_file.exists())
            with host.model_guard(self.hub, exclusive=True):
                pass
            self.assertTrue(fetch.isEnabled())

            confirm.return_value = False
            remove.click()
            self.assertTrue(model_file.exists())
            self.assertIn(str(snapshot), confirm.call_args.args[1])
            confirm.return_value = True
            dialog.fields["offline"].setChecked(True)
            remove.click()
            self.assertFalse(model_file.exists())
            self.assertFalse(remove.isEnabled())
        dialog.reject()

    def test_separation_settings_allow_only_explicit_download_and_preserve_model_on_cancel(self):
        import separation
        import settings_dialog
        from PySide6.QtWidgets import QWidget
        from settings_dialog import SettingsDialog

        parent = QWidget()
        self.addCleanup(parent.close)
        dialog = SettingsDialog(parent, SettingsStore(), Mock())
        target = separation.model_path(self.hub)
        with patch.object(dialog, "install_model") as install, \
             patch.object(settings_dialog, "message", return_value=False) as confirm:
            dialog.fields["offline"].setChecked(True)
            dialog.fetch_model()
            self.assertIn("Автономный режим", dialog.status.text())
            confirm.assert_not_called()
            install.assert_not_called()
            dialog.fields["offline"].setChecked(False)
            with patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}):
                dialog.fetch_model()
                confirm.assert_not_called()
                install.assert_not_called()
            dialog.fetch_model()
            self.assertIn("245 МБ", confirm.call_args.args[1])
            install.assert_not_called()
            confirm.return_value = True
            dialog.fetch_model()
            install.assert_called_once_with()
        self.assertFalse(target.exists())

        source = self.root / "fixture.onnx"
        payload = b"fixture model"
        source.write_bytes(payload)
        with patch.object(separation, "SIZE", len(payload)), \
             patch.object(settings_dialog, "QProcess") as process_type, \
             patch.dict(os.environ, {"HF_TOKEN": "dummy_fixture", "HF_HUB_OFFLINE": "1"}):
            process = process_type.return_value
            process.exitStatus.return_value = process_type.NormalExit
            # Локальне встановлення доступне навіть у автономному режимі.
            dialog.install_model(str(source))
            self.assertFalse(dialog.download_model.isEnabled())
            self.assertFalse(dialog.import_model.isEnabled())
            temporary = dialog.partial
            self.assertEqual(temporary.parent, target.parent)
            self.assertEqual(process.start.call_args.args[1][-2:], [str(temporary), str(source)])
            env = process.setProcessEnvironment.call_args.args[0]
            self.assertFalse(env.contains("HF_TOKEN"))
            self.assertEqual(env.value("HF_HUB_OFFLINE"), "1")
            temporary.write_bytes(payload)
            dialog.finish_model(0)
            self.assertTrue(separation.available(self.hub))
            self.assertEqual(target.read_bytes(), payload)
            self.assertFalse(temporary.exists())
            self.assertTrue(dialog.download_model.isEnabled())

            dialog.install_model(str(source))
            temporary = dialog.partial
            temporary.write_bytes(b"partial")
            dialog.stop_model()
            process.kill.assert_called_once()
            dialog.finish_model(1)
            self.assertFalse(temporary.exists())
            self.assertEqual(target.read_bytes(), payload)
            self.assertIn("отменена", dialog.status.text())
            self.assertTrue(dialog.import_model.isEnabled())
        dialog.reject()

    def test_system_check_is_local_and_token_actions_are_separate(self):
        from PySide6.QtWidgets import QDialog, QLineEdit
        from settings_dialog import SettingsDialog
        import settings_dialog

        store = SettingsStore()
        parent = gui.Window(store=store)
        self.addCleanup(self.close_window, parent)
        dialog = SettingsDialog(parent, store, parent.apply_settings)
        fixture = "dummy_settings_fixture_token"
        with patch.object(settings_dialog.QInputDialog, "getText", return_value=(fixture, True)) as prompt:
            dialog.set_token()
            self.assertEqual(prompt.call_args.args[-1], QLineEdit.Password)
        self.assertTrue(tr.TOKEN.is_file())
        self.assertNotIn(fixture, dialog.token_status.text())
        self.assertFalse(store.path.exists())
        self.assertTrue(dialog.apply())
        self.assertNotIn(fixture, store.path.read_text(encoding="utf-8"))
        if not host.WINDOWS:
            self.assertEqual(tr.TOKEN.read_text(encoding="utf-8"), fixture)
            self.assertEqual(tr.TOKEN.stat().st_mode & 0o777, 0o600)
        with patch.dict(os.environ, {"HF_TOKEN": "dummy_override", "HUGGING_FACE_HUB_TOKEN": "dummy_legacy"}), \
             patch.object(settings_dialog, "QProcess") as process_type:
            dialog.refresh_token()
            self.assertIn("HF_TOKEN", dialog.token_status.text())
            dialog.run("check")
            process = process_type.return_value
            env = process.setProcessEnvironment.call_args.args[0]
            self.assertEqual(env.value("HF_HUB_OFFLINE"), "1")
            self.assertFalse(env.contains("HF_TOKEN"))
            self.assertFalse(env.contains("HUGGING_FACE_HUB_TOKEN"))
            self.assertEqual(process.start.call_args.args[1][-1], "check")
            self.assertEqual(Path(process.start.call_args.args[1][-2]), TOOLS / "windows_setup.py")
            self.assertFalse(dialog.check.isEnabled())
            dialog.show()
            dialog.reject()
            self.assertTrue(dialog.isVisible())
            process.readAllStandardOutput.return_value = "Локальна перевірка".encode("utf-8")
            dialog.finished_check(0)
            self.assertTrue(dialog.check.isEnabled())
            self.assertIn("Локальна перевірка", dialog.report.toPlainText())
        with patch.object(settings_dialog, "message", return_value=False):
            dialog.remove_token()
            self.assertTrue(tr.TOKEN.exists())
        with patch.object(settings_dialog, "message", return_value=True):
            dialog.remove_token()
            self.assertFalse(tr.TOKEN.exists())
        dialog.reject()
        self.assertEqual(dialog.result(), QDialog.Rejected)

    def test_main_returns_event_loop_code_without_explicit_qt_shutdown(self):
        app = Mock()
        app.exec.return_value = 7
        with patch.object(gui, "QApplication", return_value=app), patch.object(gui, "Window"), \
                patch.object(gui.os, "umask"), patch.object(gui.gc, "collect") as collect:
            self.assertEqual(gui.main(), 7)
        collect.assert_called_once_with()
        app.shutdown.assert_not_called()

    def test_destroyed_releases_player_even_if_debug_stderr_breaks(self):
        from editor_gui import delete_player
        from PySide6.QtCore import QEvent, QObject

        for error in (BrokenPipeError, ValueError):
            with self.subTest(error=error), patch.dict(os.environ, {"VIDEO_TRANSCRIBER_DEBUG_SHUTDOWN": "1"}), \
                 patch.object(sys, "stderr") as stderr:
                pending = set()
                player = QObject()
                delete_player(player, "player", pending)
                stderr.write.side_effect = error("closed")
                self.app.sendPostedEvents(player, QEvent.DeferredDelete)
                stderr.write.assert_any_call("[gui] player destroyed")
                self.assertEqual(len(pending), 1)
                self.wait_until(lambda: not pending)

    def test_windows_run_destroys_window_after_esc_then_flushes_before_exit(self):
        events = Mock()
        shutdown = gui.Shutdown()
        window = gui.Window(shutdown)
        player = window.editor.player = self.mock_player()
        window.destroyed.connect(lambda: events.destroyed())
        app = Mock(quit=events.quit)

        def close_after_esc():
            window.editor.escape.activated.emit()
            self.assertIsNone(window.editor.player)
            self.assertTrue(window.editor.pending_players)
            self.assertTrue(window.close())
            self.assertFalse(shutdown.ready_for_deletion)
            self.wait_until(lambda: app.quit.called)
            self.assertTrue(shutdown.complete())
            return 0

        app.exec.side_effect = close_after_esc
        with patch.object(host, "WINDOWS", True), patch.object(gui, "Shutdown", return_value=shutdown), \
             patch.object(gui, "QApplication", return_value=app), patch.object(gui, "Window", return_value=window), \
             patch.object(os, "umask"), patch.object(gui.gc, "collect", events.collect), \
             patch.dict(os.environ, {"VIDEO_TRANSCRIBER_DEBUG_SHUTDOWN": "0"}), \
             patch.object(sys, "stdout", events.stdout), patch.object(sys, "stderr", events.stderr), \
             patch.object(host, "exit_windows_gui", events.exit):
            gui.run()
        player.deleteLater.assert_called_once_with()
        app.setQuitOnLastWindowClosed.assert_called_once_with(False)
        self.assertEqual(events.mock_calls, [call.destroyed(), call.quit(), call.collect(),
                                             call.stdout.flush(), call.stderr.flush(), call.exit()])

    def test_windows_exit_requires_every_stage_and_success_and_accepts_missing_streams(self):
        shutdown = gui.Shutdown(confirmed=True, playback_released=True, transcription_closed=True,
                                editor_stopped=True, search_stopped=True, ready_for_deletion=True,
                                window_destroyed=True)
        with patch.object(gui, "Shutdown", return_value=shutdown), patch.object(gui, "main", return_value=0) as main, \
             patch.object(host, "WINDOWS", True), patch.object(host, "exit_windows_gui") as exit_process:
            for stage in vars(shutdown):
                with self.subTest(stage=stage), patch.object(shutdown, stage, False):
                    self.assertNotEqual(gui.run(), 0)
                    exit_process.assert_not_called()
            main.return_value = 7
            self.assertEqual(gui.run(), 7)
            main.return_value = 0
            with patch.object(host, "WINDOWS", False):
                self.assertEqual(gui.run(), 0)
            with patch.object(sys, "stdout") as stdout:
                stdout.flush.side_effect = OSError("flush")
                with self.assertRaisesRegex(OSError, "flush"):
                    gui.run()
            exit_process.assert_not_called()
            with patch.object(sys, "stdout", None), patch.object(sys, "stderr", None), \
                 patch.dict(os.environ, {"VIDEO_TRANSCRIBER_DEBUG_SHUTDOWN": "1"}):
                gui.run()
            exit_process.assert_called_once_with()

    def test_declined_close_keeps_job_and_failed_cleanup_prevents_clean_shutdown(self):
        window = gui.Window()
        self.addCleanup(self.close_window, window)
        job = window.transcription.job = Mock(closed=False)
        job.close.side_effect = OSError("cleanup")
        with patch.object(gui, "message", return_value=False):
            self.assertFalse(window.close())
        self.assertFalse(window.shutdown.confirmed)
        job.cancel.assert_not_called()
        job.close.assert_not_called()
        self.close_window(window)
        self.assertEqual(job.method_calls, [call.cancel(), call.close()])
        self.assertIs(window.transcription.job, job)
        self.assertFalse(window.shutdown.transcription_closed)
        self.assertTrue(window.shutdown.editor_stopped)
        self.assertTrue(window.shutdown.search_stopped)

    def test_failed_editor_pool_shutdown_still_joins_search_and_tracks_failure(self):
        shutdown = gui.Shutdown()
        editor, search = Mock(), Mock()
        editor.shutdown.side_effect = RuntimeError("shutdown")
        shutdown.wait_workers(Mock(closed=False), editor, search)
        self.assertFalse(shutdown.transcription_closed)
        self.assertFalse(shutdown.editor_stopped)
        search.shutdown.assert_called_once_with(wait=True, cancel_futures=True)
        self.assertTrue(shutdown.search_stopped)

    def test_build_number_tracks_code_across_copies(self):
        module = self.root / "sample.py"
        module.write_bytes(b"x = 1\n")
        number = gui.build_number(self.root)
        module.write_bytes(b"x = 1\r\n")
        self.assertEqual(gui.build_number(self.root), number)
        module.write_bytes(b"x = 2\n")
        self.assertNotEqual(gui.build_number(self.root), number)

    def test_window_options_and_result_actions(self):
        window = gui.Window()
        self.addCleanup(self.close_window, window)
        self.assertRegex(window.windowTitle(), r"^Video Transcriber — сборка [0-9A-F]{8}$")
        self.assertEqual(window.tabs.count(), 4)
        self.assertIs(window.tabs.widget(3), window.editor)
        self.assertEqual(window.tabs.tabText(3), "Редактор")
        form = window.transcription
        form.video.edit.setText(str(self.video))
        form.output.edit.setText(str(self.output))
        form.model.setCurrentIndex(1)
        form.language.setCurrentIndex(2)
        form.device.setCurrentIndex(2)
        form.split.setChecked(True)
        form.speakers.setValue(2)
        form.offline.setChecked(True)
        form.debug.setChecked(True)
        self.assertEqual(form.options(), ["--output-dir=" + str(self.output), "--threads", str(form.threads.value()),
                                         "--model", "large-v3-turbo", "--device", "cpu", "--language", "uk",
                                         "--speakers", "2", "--debug", "--offline", "--", str(self.video)])
        self.assertTrue(form.show_txt.isHidden())
        self.assertTrue(form.edit.isHidden())
        self.assertTrue(form.to_editor.isHidden())
        form.handle({"event": "result", "path": str(self.output / "demo.txt"), "labeled": False})
        form.handle({"event": "result", "path": str(self.output / "demo.speakers.txt"), "labeled": True})
        self.assertFalse(form.show_txt.isHidden())
        self.assertFalse(form.edit.isHidden())
        self.assertFalse(form.to_editor.isHidden())
        form.recording = str(self.video)
        with patch.object(window.editor, "new_project") as create:
            form.to_editor.click()
            self.assertIs(window.tabs.currentWidget(), window.editor)
            create.assert_called_once_with(self.video, self.output / "demo.speakers.txt")
        form.job = Mock()
        try:
            with patch.object(gui, "review", return_value=False) as review:
                form.handle({"event": "approve", "download": True})
                self.assertEqual(review.call_args.args[-1], "Разрешить загрузку и начать")
                form.job.reply.assert_called_once_with(False)
        finally:
            form.job = None

    def test_editor_uses_saved_copy_only_for_current_speaker_result(self):
        window = gui.Window()
        self.addCleanup(self.close_window, window)
        form, speakers = window.transcription, window.speakers
        source = self.root / "demo.speakers.txt"
        original = "[00:00:00.000 – 00:00:01.000] Собеседник 1: A\n"
        source.write_text(original, encoding="utf-8")
        form.recording = str(self.video)
        form.handle({"event": "result", "path": str(source), "labeled": True})
        form.edit.click()
        speakers.name.setText("Голос А")
        speakers.destination.edit.setText(str(self.output))
        target = self.output / "demo.named.speakers.txt"
        with patch.object(gui, "review", return_value=False) as review, patch.object(gui, "preview"):
            speakers.save()
            self.assertEqual(form.ready_txt, source)
            review.return_value = True
            with patch.object(tr, "save_speakers", side_effect=OSError("disk full")), \
                 patch.object(gui, "message") as message:
                speakers.save()
                message.assert_called_once()
            self.assertEqual(form.ready_txt, source)
            speakers.save()
            self.assertEqual(target.read_text(encoding="utf-8"), original.replace("Собеседник 1", "Голос А"))
            self.assertEqual(source.read_text(encoding="utf-8"), original)
            self.assertEqual(form.labeled, source)
            self.assertEqual(form.ready_txt, target)
            other = self.root / "other.speakers.txt"
            other.write_text(original, encoding="utf-8")
            speakers.load(other)
            speakers.name.setText("Голос Д")
            speakers.save()
            self.assertTrue(tr.named_target(other).exists())
        with patch.object(window.editor, "new_project") as create:
            form.to_editor.click()
            create.assert_called_once_with(self.video, target)
        updated = self.output / "demo.named.named.speakers.txt"
        updated.write_text(target.read_text(encoding="utf-8"), encoding="utf-8")
        speakers.saved.emit(target, updated)
        self.assertEqual(form.ready_txt, updated)
        speakers.saved.emit(source, target)
        self.assertEqual(form.ready_txt, target)
        # Інший запис із таким самим ім’ям може перезаписати вибрану копію.
        collision = self.output / source.name
        collision.write_text(original.replace(": A", ": B"), encoding="utf-8")
        speakers.load(collision)
        speakers.name.setText("Голос Г")
        with patch.object(gui, "review", return_value=True), patch.object(gui, "message", return_value=True), \
             patch.object(gui, "preview"):
            speakers.save()
        self.assertIn("Голос Г: B", target.read_text(encoding="utf-8"))
        self.assertEqual(form.ready_txt, source)
        form.video.edit.setText(str(self.video))
        with patch.object(gui, "Job"):
            form.start()
        form.timer.stop()
        form.job = None
        self.assertIsNone(form.labeled)
        self.assertIsNone(form.ready_txt)
        self.assertTrue(form.to_editor.isHidden())

    def test_other_txt_preserves_edits_and_reuses_current_media(self):
        import editor_gui
        from editor import Project

        window = gui.Window()
        self.addCleanup(self.close_window, window)
        edit = window.editor
        self.assertFalse(edit.other_txt.isEnabled())
        self.video.touch()
        source = self.root / "first.txt"
        other = self.root / "second.txt"
        prefix = "[00:00:00.000 – 00:00:01.000] "
        source.write_text(prefix + "Перший\n", encoding="utf-8")
        other.write_text(prefix + "Другий\n", encoding="utf-8")
        target = other.with_suffix(".sqlite")
        with patch.object(editor_gui, "QMediaPlayer", None), patch("editor.duration", return_value=5000), \
             patch.object(editor_gui.MediaTask, "waveform", return_value=bytearray()), \
             patch.object(editor_gui.QFileDialog, "getOpenFileName", return_value=("", "")) as choose, \
             patch.object(editor_gui.QFileDialog, "getSaveFileName", return_value=("", "")) as save:
            previous = Project.create(source.with_suffix(".sqlite"), self.video, source)
            edit.load(previous)
            self.wait_until(lambda: not edit.jobs)
            edit.phrase.setPlainText("Правка")
            with patch.object(previous, "edit", side_effect=ValueError("invalid")), \
                 patch.object(editor_gui, "message") as message:
                edit.other_txt.click()
                message.assert_called_once()
                choose.assert_not_called()
                self.assertTrue(edit.dirty)
            edit.other_txt.click()
            choose.assert_called_once()
            save.assert_not_called()
            self.assertIs(edit.project, previous)
            self.assertEqual(Project.open(previous.path).lines[0].text, "Правка")
            choose.return_value = (str(other), "")
            edit.other_txt.click()
            save.assert_called_once()
            self.assertIs(edit.project, previous)
            choose.reset_mock()
            save.return_value = (str(target), "")
            edit.other_txt.click()
            choose.assert_called_once()
            self.assertFalse(edit.other_txt.isEnabled())
            self.wait_until(lambda: not edit.jobs)
            self.assertTrue(edit.other_txt.isEnabled())
            self.assertEqual(edit.project.path, target)
            self.assertEqual(edit.project.media, self.video)
            self.assertEqual(edit.project.lines[0].text, "Другий")
            self.assertEqual(Project.open(previous.path).lines[0].text, "Правка")

    def test_separation_dialog_keeps_drafts_and_applies_checked_tracks_together(self):
        import editor_gui
        import separation
        from editor import Line, Project
        from subtitles import VoiceComparison
        from PySide6.QtWidgets import QDialog
        from PySide6.QtCore import Qt

        self.video.touch()
        source = self.root / "separation.named.speakers.txt"
        source.write_text("[00:00:01.500 – 00:00:02.400] А: До\n"
                          "[00:00:02.500 – 00:00:04.000] Б: Інша репліка\n", encoding="utf-8")
        with patch("editor.duration", return_value=5000):
            project = Project.create(self.root / "separation.sqlite", self.video, source)
        original = project.lines.copy()
        revision = project.revision
        proposals = (replace(original[0], text="Разом"),
                     Line(1510, 2200, "Окремо"), Line(1700, 2350, "Інший"))
        comparison = VoiceComparison(proposals, (b"original", b"voice a", b"voice b"), True,
                                     segments=tuple((part,) for part in proposals))
        a = Line(1510, 2200, "Перша", "Голос Ж")
        b = Line(1700, 2350, "Друга", "Голос З")
        window = gui.Window()
        self.addCleanup(self.close_window, window)
        edit = window.editor
        window.tabs.setCurrentWidget(edit)

        def choose_track(dialog):
            self.assertFalse(dialog.separate.isChecked())
            self.assertTrue(dialog.separate.isEnabled())
            dialog.separate.setChecked(True)
            dialog.run_btn.click()
            self.assertFalse(dialog.separate.isEnabled())
            self.wait_until(dialog.future.done)
            dialog.poll()
            self.assertTrue(dialog.separate.isEnabled())
            self.assertFalse(dialog.tracks.isHidden())
            self.assertEqual(dialog.tracks.count(), 3)
            self.assertEqual(dialog.tracks.currentRow(), 1)
            self.assertEqual(dialog.result.toPlainText(), "Окремо")
            self.assertIn("Порядок голосов мог измениться", dialog.status.text())
            self.assertEqual(Project.open(project.path).lines, original)

            player = self.mock_player()
            with patch.object(editor_gui, "QMediaPlayer", return_value=player) as media, \
                 patch.object(editor_gui, "QAudioOutput"), \
                 patch.object(editor_gui, "QBuffer") as buffer:
                dialog.play()
                buffer.return_value.setData.assert_called_once_with(comparison.audio[1])
                player.setSourceDevice.assert_called_once()
                player.setSource.assert_not_called()
                player.playbackState.return_value = media.PausedState
                player.mediaStatus.return_value = media.LoadedMedia
                dialog.media_status(media.LoadedMedia)
                player.setPosition.assert_called_once_with(500)
                dialog.position(1400)
                player.pause.assert_called_once()
                dialog.result.setPlainText(a.text)
                dialog.speaker.setEditText(a.speaker)
                dialog.tracks.setCurrentRow(2)
                self.assertIsNone(dialog.player)
                self.wait_until(lambda: not edit.pending_players)

            dialog.result.setPlainText(b.text)
            dialog.speaker.setEditText(b.speaker)
            self.assertEqual(dialog.proposal, (a, b))
            dialog.tracks.item(1).setCheckState(Qt.Unchecked)
            self.assertEqual(dialog.proposal, (b,))
            dialog.tracks.item(2).setCheckState(Qt.Unchecked)
            self.assertIsNone(dialog.proposal)
            self.assertFalse(dialog.apply_btn.isEnabled())
            dialog.tracks.setCurrentRow(0)
            self.assertEqual(dialog.result.toPlainText(), "Разом")
            for row, line in enumerate((a, b), 1):
                dialog.tracks.setCurrentRow(row)
                self.assertEqual(dialog.result.toPlainText(), line.text)
                self.assertEqual(dialog.speaker.currentText(), line.speaker)
                self.assertEqual(dialog.tracks.item(row).checkState(), Qt.Unchecked)
                if line in selected:
                    dialog.tracks.item(row).setCheckState(Qt.Checked)
            self.assertEqual(dialog.proposal, selected)
            self.assertEqual(project.revision, revision)
            dialog.apply_btn.click()
            return QDialog.Accepted

        with patch.object(editor_gui, "QMediaPlayer", None), \
             patch.object(editor_gui.MediaTask, "waveform", return_value=bytearray()), \
             patch.object(tr, "PYTHON", Path(sys.executable)), \
             patch.object(host, "executable", return_value=True), \
             patch.object(tr, "cached_model", return_value=(self.hub, {})), \
             patch.object(separation, "available", return_value=True), \
             patch.object(editor_gui.MediaTask, "recognize", return_value=comparison) as worker, \
             patch.object(editor_gui.RecognitionDialog, "exec", choose_track):
            edit.load(project)
            for selected in ((b,), (a, b)):
                revision = project.revision
                edit.recognize()
                self.assertTrue(worker.call_args.args[-1])
                self.assertIsNone(edit.recognition)
                self.assertEqual(Project.open(project.path).lines, [*selected, original[1]])
                edit.undo.click()
                self.assertEqual(Project.open(project.path).lines, original)
                self.assertFalse(project.history)

    def test_boundary_buttons_use_playback_position_and_show_both_speakers(self):
        import editor_gui
        from editor import Project

        window = gui.Window()
        self.addCleanup(self.close_window, window)
        edit = window.editor
        window.tabs.setCurrentWidget(edit)
        self.video.touch()
        source = self.root / "edges.named.speakers.txt"
        source.write_text("[00:00:00.100 – 00:00:01.000] А: Так\n"
                          "[00:00:01.200 – 00:00:02.000] Б: Ні\n", encoding="utf-8")
        with patch.object(editor_gui, "message") as warning, patch("editor.duration", return_value=3000), \
             patch.object(editor_gui, "QMediaPlayer", None), \
             patch.object(editor_gui.MediaTask, "waveform", return_value=bytearray()):
            project = Project.create(self.root / "edges.sqlite", self.video, source)
            edit.load(project)
            edit.items.setCurrentRow(0)
            from PySide6.QtCore import QPoint, Qt
            from PySide6.QtTest import QTest
            timeline = edit.timeline
            timeline.resize(timeline.LEFT + timeline.span, timeline.height())
            QTest.mouseClick(timeline, Qt.LeftButton, Qt.ShiftModifier, QPoint(round(timeline.x(350)), 5))
            edit.start_here.click()
            QTest.mouseClick(timeline, Qt.LeftButton, Qt.ShiftModifier, QPoint(round(timeline.x(1530)), 5))
            self.assertEqual(edit.index, 0)
            edit.end_here.click()
            warning.assert_not_called()
            line = Project.open(project.path).lines[0]
            self.assertEqual((line.start, line.end), (350, 1530))
            edit.seek(1400)
            self.assertEqual(edit.screen.cue.text, "Так\nНі")

    def test_manual_range_markers_drag_play_reset_and_version_switch(self):
        import editor_gui
        from editor import Project
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtTest import QTest

        window = gui.Window()
        self.addCleanup(self.close_window, window)
        edit = window.editor
        window.tabs.setCurrentWidget(edit)
        self.video.touch()
        source = self.root / "range.txt"
        source.write_text("[00:00:00.100 – 00:00:01.000] А: Так\n"
                          "[00:00:01.200 – 00:00:02.000] Б: Ні\n", encoding="utf-8")
        with patch("editor.duration", return_value=3000), \
             patch.object(editor_gui, "QMediaPlayer", None), \
             patch.object(editor_gui.MediaTask, "waveform", return_value=bytearray()):
            project = Project.create(self.root / "range.sqlite", self.video, source)
            project.add_version(project.lines, "Друга версія")
            edit.load(project)
            timeline = edit.timeline
            self.assertFalse(edit.range_reset.isEnabled())
            self.assertFalse(edit.range_recognize.isEnabled())
            edit.scale_timeline(3000)
            timeline.resize(timeline.LEFT + timeline.span, timeline.height())
            edit.items.setCurrentRow(0)
            QTest.mouseClick(timeline, Qt.LeftButton, Qt.ShiftModifier, QPoint(round(timeline.x(1350)), 35))
            edit.mark_start.click()
            self.assertEqual(timeline.range_start, 1350)
            self.assertEqual(edit.index, 0)
            self.assertTrue(edit.range_reset.isEnabled())
            self.assertFalse(edit.range_recognize.isEnabled())
            edit.seek(1000, preview=False)
            edit.mark_end.click()
            self.assertFalse(edit.range_recognize.isEnabled())
            self.assertIn("00:00:01.350", edit.range_label.text())
            edit.seek(2300, preview=False)
            edit.mark_end.click()
            self.assertTrue(edit.range_recognize.isEnabled())
            self.assertFalse(edit.range_play.isEnabled())

            for before, after, side in ((1350, 1000, "start"), (2300, 2500, "end")):
                point = QPoint(round(timeline.x(before)), 35)
                destination = QPoint(round(timeline.x(after)), 35)
                QTest.mousePress(timeline, Qt.LeftButton, pos=point)
                self.assertEqual(timeline.range_drag[0], side)
                QTest.mouseMove(timeline, destination)
                QTest.mouseRelease(timeline, Qt.LeftButton, pos=destination)
                self.assertIsNone(timeline.range_drag)
            self.assertEqual((timeline.range_start, timeline.range_end), (1000, 2500))
            original = project.lines.copy()
            with patch.object(editor_gui, "QMediaPlayer", Mock()), \
                 patch.object(edit, "prepare_player"), patch.object(edit, "start_playback") as start:
                edit.update_range()
                self.assertTrue(edit.range_play.isEnabled())
                edit.range_play.click()
                self.assertEqual(edit.screen.ms, 1000)
                self.assertEqual(edit.interval, (1000, 2500))
                start.assert_called_once()
                edit.player = self.mock_player()
                edit.position(2500)
                self.assertIsNone(edit.interval)
                self.assertEqual(edit.screen.ms, 2499)
                edit.player.pause.assert_called_once()
                edit.range_play.click()
                edit.player.pause.reset_mock()
                handle = QPoint(round(timeline.x(2500)), 35)
                QTest.mousePress(timeline, Qt.LeftButton, pos=handle)
                self.assertIsNone(edit.interval)
                edit.player.pause.assert_called_once()
                QTest.mouseRelease(timeline, Qt.LeftButton, pos=handle)
                edit.stop_playback()
            self.wait_until(lambda: not edit.pending_players)
            edit.range_reset.click()
            self.assertEqual((timeline.range_start, timeline.range_end), (None, None))
            self.assertFalse(edit.range_recognize.isEnabled())
            edit.seek(0, preview=False)
            edit.mark_start.click()
            edit.seek(3000, preview=False)
            edit.mark_end.click()
            self.assertTrue(edit.range_recognize.isEnabled())
            edit.switch_version(edit.versions.findData(1))
            self.assertEqual((timeline.range_start, timeline.range_end), (None, None))
            self.assertFalse(edit.range_recognize.isEnabled())
            self.assertEqual(Project.open(project.path).lines, original)
            self.assertFalse(project.history)

            # За наявності лише медіа можна прослухати інтервал, але немає версії для заміни.
            empty = Project.create(self.root / "empty.sqlite", self.video)
            edit.load(empty)
            timeline.set_range(0, 1000)
            self.assertFalse(edit.range_recognize.isEnabled())

    def test_manual_range_dialog_requires_targets_and_confirmation_then_applies(self):
        import editor_gui
        from editor import Line, Project
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QDialog
        from subtitles import VoiceComparison

        window = gui.Window()
        self.addCleanup(self.close_window, window)
        edit = window.editor
        window.tabs.setCurrentWidget(edit)
        self.video.touch()
        with patch("editor.duration", return_value=2000):
            project = Project.create(self.root / "overlap.sqlite", self.video)
        original = [Line(100, 1100, "Без міток", "А"), Line(400, 1300, "Інший голос", "Б")]
        project.add_version(original, "Перекриття")
        a, b = Line(500, 600, "Перша", "А"), Line(650, 800, "Друга", "А")
        result = VoiceComparison((Line(500, 800, "Перша Друга", "А"),), (), False, ((a, b),))

        def choose(dialog):
            self.assertTrue(dialog.manual)
            self.assertEqual((dialog.fragment.start, dialog.fragment.end), (500, 800))
            self.assertEqual(dialog.target_indices(), set())
            dialog.run_btn.click()
            self.wait_until(dialog.future.done)
            dialog.poll()
            self.assertFalse(dialog.apply_btn.isEnabled())
            dialog.targets.item(0).setCheckState(Qt.Checked)
            self.assertFalse(dialog.apply_btn.isEnabled())
            self.assertIn("Подтвердите", dialog.status.text())
            dialog.confirm_whole.setChecked(True)
            self.assertTrue(dialog.apply_btn.isEnabled())
            dialog.targets.item(1).setCheckState(Qt.Checked)
            self.assertFalse(dialog.confirm_whole.isChecked())
            self.assertFalse(dialog.apply_btn.isEnabled())
            dialog.targets.item(1).setCheckState(Qt.Unchecked)
            dialog.confirm_whole.setChecked(True)
            dialog.tracks.setCurrentRow(0)
            dialog.speaker.setEditText("Б")
            self.assertFalse(dialog.apply_btn.isEnabled())
            dialog.speaker.setEditText("Новий голос")
            dialog.result.setPlainText("Уточнення")
            dialog.tracks.item(1).setCheckState(Qt.Unchecked)
            self.assertTrue(dialog.apply_btn.isEnabled())
            self.assertEqual(dialog.proposal, (replace(a, text="Уточнення", speaker="Новий голос"),))
            self.assertEqual(Project.open(project.path).lines, original)
            dialog.apply_btn.click()
            return QDialog.Accepted

        with patch.object(editor_gui, "QMediaPlayer", None), \
             patch.object(editor_gui.MediaTask, "waveform", return_value=bytearray()), \
             patch.object(tr, "PYTHON", Path(sys.executable)), \
             patch.object(host, "executable", return_value=True), \
             patch.object(tr, "cached_model", return_value=(self.hub, {})), \
             patch.object(editor_gui.MediaTask, "recognize", return_value=result) as worker, \
             patch.object(editor_gui.RecognitionDialog, "exec", choose):
            edit.load(project)
            edit.timeline.set_range(500, 800)
            edit.range_recognize.click()
            self.assertEqual((worker.call_args.args[1].audio_start, worker.call_args.args[1].audio_end), (500, 800))
        expected = [original[1], replace(a, text="Уточнення", speaker="Новий голос")]
        self.assertIsNone(edit.recognition)
        self.assertEqual(Project.open(project.path).lines, expected)
        self.assertEqual(len(project.history), 1)
        edit.undo.click()
        self.assertEqual(Project.open(project.path).lines, original)
        edit.redo.click()
        self.assertEqual(Project.open(project.path).lines, expected)

    def test_manual_range_dialog_in_pause_handles_error_empty_cancel_and_success(self):
        import editor_gui
        from editor import Line, Project
        from PySide6.QtWidgets import QDialog

        window = gui.Window()
        self.addCleanup(self.close_window, window)
        edit = window.editor
        window.tabs.setCurrentWidget(edit)
        self.video.touch()
        source = self.root / "pause.txt"
        source.write_text("[00:00:00.000 – 00:00:01.000] До\n", encoding="utf-8")
        with patch("editor.duration", return_value=3000):
            project = Project.create(self.root / "pause.sqlite", self.video, source)
        original = project.lines.copy()
        part = Line(1500, 2500, "Новий текст")

        def choose(dialog):
            self.assertEqual(dialog.target_indices(), set())
            for error in (ValueError("Ошибка FFmpeg"), ValueError("В выбранном интервале речь не распознана.")):
                failed = Future()
                failed.set_exception(error)
                with patch.object(dialog.executor, "submit", return_value=failed):
                    dialog.run_btn.click()
                    dialog.poll()
                self.assertFalse(dialog.apply_btn.isEnabled())
                self.assertIn(str(error), dialog.status.text())
                self.assertTrue(dialog.run_btn.isEnabled())
            if accept:
                future = Future()
                future.set_result(part)
                with patch.object(dialog.executor, "submit", return_value=future):
                    dialog.run_btn.click()
                    dialog.poll()
                self.assertTrue(dialog.apply_btn.isEnabled())
                dialog.apply_btn.click()
                return QDialog.Accepted
            with patch.object(dialog.executor, "submit", return_value=Future()):
                dialog.run_btn.click()
                task = dialog.task
                dialog.reject()
                self.assertTrue(task.cancelled)
                self.assertFalse(dialog.timer.isActive())
            return QDialog.Rejected

        with patch.object(editor_gui, "QMediaPlayer", None), \
             patch.object(editor_gui.MediaTask, "waveform", return_value=bytearray()), \
             patch.object(tr, "PYTHON", Path(sys.executable)), \
             patch.object(host, "executable", return_value=True), \
             patch.object(tr, "cached_model", return_value=(self.hub, {})), \
             patch.object(editor_gui.RecognitionDialog, "exec", choose):
            edit.load(project)
            edit.timeline.set_range(1500, 2500)
            accept = False
            edit.range_recognize.click()
            self.assertIsNone(edit.recognition)
            self.assertFalse(project.history)
            self.assertEqual(Project.open(project.path).lines, original)
            accept = True
            edit.range_recognize.click()
            self.assertEqual(Project.open(project.path).lines, [*original, part])
            self.assertEqual(len(project.history), 1)

    def test_separation_dialog_reset_and_cancel_pending_recognition(self):
        import editor_gui
        import separation
        from editor import Fragment, Line
        from subtitles import VoiceComparison
        from PySide6.QtWidgets import QWidget

        self.video.touch()
        parent = QWidget()
        self.addCleanup(parent.close)
        parent.project = SimpleNamespace(media=self.video)
        parent.executor = Mock()
        parent.pending_players = set()
        fragment = Fragment.select(Line(0, 1000, "До"))
        future = Future()
        future.set_result(VoiceComparison((None, Line(0, 1000, "Після"), None),
                                          (b"original", b"a", b"b"), False))
        parent.executor.submit.return_value = future
        with patch.object(tr, "PYTHON", Path(sys.executable)), \
             patch.object(host, "executable", return_value=True), \
             patch.object(tr, "cached_model", return_value=(self.hub, {})), \
             patch.object(editor_gui, "QMediaPlayer", None), \
             patch.object(separation, "available", return_value=False) as available:
            dialog = editor_gui.RecognitionDialog(parent, fragment, False)
            self.assertFalse(dialog.separate.isEnabled())
            self.assertTrue(dialog.run_btn.isEnabled())
            dialog.reject()
            available.return_value = True
            dialog = editor_gui.RecognitionDialog(parent, fragment, False)
            dialog.separate.setChecked(True)
            dialog.run_btn.click()
            dialog.poll()
            self.assertTrue(dialog.apply_btn.isEnabled())
            dialog.separate.setChecked(False)
            self.assertTrue(dialog.tracks.isHidden())
            self.assertIsNone(dialog.comparison)
            self.assertIsNone(dialog.proposal)
            self.assertFalse(dialog.apply_btn.isEnabled())
            dialog.separate.setChecked(True)
            parent.executor.submit.return_value = Future()
            dialog.run_btn.click()
            task = dialog.task
            self.assertTrue(parent.executor.submit.call_args.args[-1])
            dialog.reject()
            self.assertTrue(task.cancelled)
            self.assertFalse(dialog.timer.isActive())

    def test_recognition_dialog_compares_then_invalidates_or_cancels(self):
        import editor_gui
        from editor import Fragment, Line
        from PySide6.QtWidgets import QWidget

        self.video.touch()
        parent = QWidget()
        parent.project = SimpleNamespace(media=self.video)
        parent.executor = Mock()
        parent.pending_players = set()
        fragment = Fragment.select(Line(0, 1000, "До"))
        future = Future()
        future.set_result(Line(0, 1000, "Після"))
        parent.executor.submit.return_value = future
        with patch.object(tr, "PYTHON", Path(sys.executable)), patch.object(host, "executable", return_value=True), \
                patch.object(tr, "cached_model", return_value=(self.hub, 0)), patch.object(editor_gui, "QMediaPlayer", None):
            dialog = editor_gui.RecognitionDialog(parent, fragment, False)
        self.assertFalse(dialog.apply_btn.isEnabled())
        dialog.run_btn.click()
        dialog.poll()
        self.assertEqual(dialog.result.toPlainText(), "Після")
        self.assertTrue(dialog.apply_btn.isEnabled())
        self.assertEqual(fragment.line.text, "До")
        dialog.language.setCurrentIndex(1)
        self.assertIsNone(dialog.proposal)
        self.assertFalse(dialog.apply_btn.isEnabled())
        parent.executor.submit.return_value = Future()
        dialog.run_btn.click()
        task = dialog.task
        player = dialog.player = self.mock_player()
        dialog.reject()
        player.setSource.assert_not_called()
        player.assert_has_calls([call.blockSignals(True), call.stop(), call.setAudioOutput(None), call.deleteLater()])
        self.assertTrue(task.cancelled)
        self.assertFalse(dialog.timer.isActive())
        self.assertEqual(len(parent.pending_players), 1)
        self.wait_until(lambda: not parent.pending_players)

    def test_editor_offscreen_navigation_autosave_and_subtitles(self):
        import editor_gui
        from editor import Project, Word
        from subtitles import cues
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QTextCursor
        from PySide6.QtTest import QTest

        window = gui.Window()
        self.addCleanup(self.close_window, window)
        edit = window.editor
        window.tabs.setCurrentWidget(edit)
        self.video.touch()
        source = self.root / "fixture.named.speakers.txt"
        source.write_text("[00:00:00.100 – 00:00:01.000] А: Перший\n"
                          "[00:09:59.800 – 00:10:01.200] Б: Стик фрагмента\n"
                          "[02:00:00.000 – 02:00:01.000] А: Кінець\n", encoding="utf-8")
        cache = tr.cache_dir(self.video, "uk")
        cache.mkdir(parents=True)
        # Початок, стик і кінець двогодинної шкали, без декодування довгого відео.
        parts = {0: [(0.1, 1.0, "Перший", 0), (599.8, 600.1, "Стик", 1)],
                 600: [(599.8, 600.1, "Стик", 0), (600.2, 601.2, " фрагмента", 0)],
                 7200: [(7200.0, 7201.0, "Кінець", 0)]}
        for start in range(0, 7201, 600):
            words = [dict(start=a, end=b, text=text, segment=seg) for a, b, text, seg in parts.get(start, [])]
            (cache / f"{start:06}.json").write_text(json.dumps(words), encoding="utf-8")
        database = self.root / "project.sqlite"
        with patch.object(editor_gui, "QMediaPlayer", None), \
             patch("editor.duration", return_value=7202000), \
             patch.object(editor_gui.MediaTask, "waveform", return_value=bytearray([0, 20, 0])), \
             patch.object(editor_gui.QFileDialog, "getSaveFileName", return_value=(str(database), editor_gui.PROJECT)):
            edit.new_project(self.video, source)
            deadline = time.monotonic() + 5
            while edit.jobs and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(0.01)
        self.assertFalse(edit.jobs)
        self.assertIsNotNone(edit.project)
        self.assertEqual(edit.items.count(), 3)
        self.assertEqual(edit.timeline.peaks, bytearray([0, 20, 0]))
        self.assertEqual(edit.project.lines[1].words, (Word(0, 4, 599800, 600100), Word(5, 14, 600200, 601200)))
        window.show()
        self.app.processEvents()
        track = edit.timeline
        edit.scale_timeline(40000)
        edit.scroll_to(10000)
        edit.zoom_by(1, .25)
        self.assertAlmostEqual(track.left + track.span * .25, 20000, delta=1)
        edit.zoom_slider.setValue(edit.zoom_slider.maximum())
        self.assertEqual(track.span, 1000)
        edit.scroll_to(track.total)
        self.assertEqual(track.left, track.total - 1000)
        edit.scroll_to(-1)
        self.assertEqual(track.left, 0)
        edit.follow.setChecked(True)
        point = track.rect().center()
        target = point / 2
        QTest.mousePress(track, Qt.MiddleButton, pos=point)
        QTest.mouseMove(track, target)
        QTest.mouseRelease(track, Qt.MiddleButton, pos=target)
        self.assertGreater(track.left, 0)
        self.assertFalse(edit.follow.isChecked())
        left = track.left
        edit.position(600000)
        self.assertEqual(track.left, left)
        edit.follow.setChecked(True)
        self.assertEqual(track.left, 599500)
        edit.scale_timeline(track.total)
        edit.items.setCurrentRow(0)
        edit.items.setCurrentRow(1)
        self.assertEqual(edit.screen.ms, 599800)
        edit.phrase.wordClicked.emit(5)
        self.assertEqual(edit.screen.ms, 600200)
        self.assertEqual(edit.screen.cue.active(edit.screen.ms), edit.project.lines[1].words[1])
        marks = edit.phrase.extraSelections()
        self.assertEqual(marks[-1].cursor.selectedText(), "фрагмента")
        for ms, index in ((100, 0), (600000, 1), (7200050, 2)):
            edit.position(ms)
            self.assertEqual(edit.items.currentRow(), index)
            self.assertEqual(edit.seekbar.value(), ms)
            self.assertEqual(edit.screen.ms, ms)
            self.assertEqual(edit.screen.cue.text, edit.project.lines[index].text)
        edit.search.setText("СТИК")
        QTest.keyClick(edit.search, Qt.Key_Return)
        self.assertEqual(edit.index, 1)
        edit.phrase.setPlainText("Уточнення на стику")
        self.assertTrue(edit.dirty)
        edit.speaker.setEditText("Новий голос")
        deadline = time.monotonic() + 5
        while edit.dirty and time.monotonic() < deadline:
            QTest.qWait(25)
        self.assertFalse(edit.dirty)
        reopened = Project.open(database)
        self.assertEqual(reopened.lines[1].text, "Уточнення на стику")
        self.assertEqual(reopened.lines[1].speaker, "Новий голос")
        self.assertFalse(reopened.lines[1].words)
        self.assertEqual(edit.screen.cue.text, reopened.lines[1].text)
        self.assertEqual(edit.captions, cues(reopened.lines, reopened.style))
        edit.undo.click()
        self.assertEqual(edit.phrase.toPlainText(), "Стик фрагмента")
        edit.redo.click()
        self.assertEqual(edit.phrase.toPlainText(), "Уточнення на стику")
        edit.word(0)
        self.assertIn("нет точного времени", edit.precision.text())
        self.assertEqual(edit.screen.ms, 599800)
        edit.zoom.setCurrentIndex(edit.zoom.findData(10000))
        self.assertEqual(edit.timeline.span, 10000)
        edit.timeline.moved.emit(1, "end", 601400)
        self.assertEqual(Project.open(database).lines[1].end, 601400)
        cursor = edit.phrase.textCursor()
        cursor.setPosition(len("Уточнення"))
        edit.phrase.setTextCursor(cursor)
        edit.split_btn.click()
        self.assertEqual(edit.items.count(), 4)
        self.assertEqual(edit.project.lines[1].text, "Уточнення")
        self.assertEqual(edit.project.lines[2].text, "на стику")
        edit.merge_btn.click()
        self.assertEqual(edit.items.count(), 3)
        self.assertEqual(Project.open(database).lines, edit.project.lines)
        # Ім'я та мітки UTF-16 відповідають символам Python навіть після emoji.
        phrase = editor_gui.Phrase()
        self.addCleanup(phrase.close)
        phrase.setPlainText("😀 тест")
        cursor = phrase.textCursor()
        cursor.setPosition(3)
        cursor.setPosition(7, QTextCursor.KeepAnchor)
        phrase.setTextCursor(cursor)
        self.assertEqual(phrase.offsets(), (2, 6))

    def review_editor(self, first_words=None):
        import editor_gui
        from editor import Project

        window = gui.Window()
        self.addCleanup(self.close_window, window)
        self.video.touch()
        source = self.root / "review.txt"
        if first_words is None:
            first_words = [tr.Word(0, .4, "Один", 0, .5), tr.Word(.5, 1, " два", 0, 0)]
        first_text = "".join(word.text for word in first_words)
        source.write_text(f"[00:00:00.000 – 00:00:01.000] {first_text}\n"
                          "[00:00:01.000 – 00:00:02.000] Три\n", encoding="utf-8")
        cache = tr.cache_dir(self.video, "uk")
        cache.mkdir(parents=True)
        words = [*first_words, tr.Word(1, 2, "Три", 1, .2)]
        (cache / "000000.json").write_text(json.dumps([asdict(w) for w in words]), encoding="utf-8")
        with patch("editor.duration", return_value=2000), patch.object(editor_gui, "QMediaPlayer", None):
            window.editor.load(Project.create(self.root / "review.sqlite", self.video, source))
        return window.editor

    def test_word_navigation_highlights_and_seeks_between_lines(self):
        edit = self.review_editor()
        self.assertEqual(edit.threshold.value(), 70)
        edit.threshold.setValue(50)
        self.assertEqual([s.cursor.selectedText() for s in edit.phrase.warnings], ["два"])
        edit.threshold.setValue(70)
        with patch.object(edit, "prepare_player"):
            for step, line, token, ms in [(1, 0, "Один", 0), (1, 0, "два", 500),
                                          (1, 1, "Три", 1000), (-1, 0, "два", 500)]:
                (edit.next_word if step > 0 else edit.previous_word).click()
                self.assertEqual((edit.index, edit.phrase.textCursor().selectedText(), edit.selected_ms),
                                 (line, token, ms))

        self.assertIn("0.0%", edit.precision.text())
        edit.phrase.setTextCursor(edit.phrase.word_cursor(edit.project.lines[0].words[0]))
        self.assertIn("50.0%", edit.precision.text())
        cursor = edit.phrase.textCursor()
        cursor.clearSelection()
        edit.phrase.setTextCursor(cursor)
        self.assertNotIn("Whisper", edit.precision.text())

    def test_review_groups_only_line_text_after_sort_and_threshold_change(self):
        import editor_gui
        from PySide6.QtCore import Qt

        edit = self.review_editor()
        dialog = editor_gui.ReviewDialog(edit)
        model = dialog.model
        self.assertEqual(model.columnCount(), 7)
        self.assertEqual([model.headerData(c, Qt.Horizontal, Qt.DisplayRole) for c in range(7)],
                         ["Время", "Слово", "Уверенность", "Аудио", "Реплика", "Проверка", "Правки"])

        for order, expected, group_start in (
            (0, ["Один", "два", "Три"], 0),
            (1, ["Три", "два", "Один"], 1),
            (2, ["два", "Один", "Три"], 0),
            (3, ["Один", "два", "Три"], 0),
        ):
            with self.subTest(order=order):
                dialog.order.setCurrentIndex(order)
                self.assertEqual([model.index(r, model.WORD).data() for r in range(3)], expected)
                for r in range(3):
                    for c in range(7):
                        self.assertEqual(dialog.table.columnSpan(r, c), 1)
                        self.assertEqual(dialog.table.rowSpan(r, c),
                                         2 if c == model.TEXT and group_start <= r < group_start + 2 else 1)
        dialog.threshold.setValue(50)
        self.assertEqual([model.index(r, model.WORD).data() for r in range(model.rowCount())], ["Три", "два"])
        self.assertTrue(all(dialog.table.rowSpan(r, model.TEXT) == 1 for r in range(2)))
        dialog.threshold.setValue(70)
        self.assertEqual(dialog.table.rowSpan(0, model.TEXT), 2)
        dialog.reject()

    def test_review_shared_draft_sort_save_and_confirm(self):
        import editor_gui
        from editor import Project
        from PySide6.QtCore import Qt

        edit = self.review_editor()
        dialog = editor_gui.ReviewDialog(edit)
        model = dialog.model
        dialog.order.setCurrentIndex(2)
        self.assertEqual([model.index(i, model.WORD).data() for i in range(3)], ["два", "Один", "Три"])
        text = model.index(0, model.TEXT)
        dialog.show()
        self.app.processEvents()
        dialog.table.edit(text)
        field = dialog.table.findChild(editor_gui.Phrase)
        self.assertIsNotNone(field)
        self.assertEqual(field.textCursor().selectedText(), "два")
        self.assertEqual([mark.cursor.selectedText() for mark in field.warnings], ["Один", "два"])
        field.insertPlainText("друге")
        self.assertEqual([mark.cursor.selectedText() for mark in field.warnings], ["Один"])
        self.assertEqual(model.index(1, model.TEXT).data(), "Один друге")
        self.assertEqual(model.index(2, model.TEXT).data(), "Три")
        for r in (0, 1):
            self.assertTrue(model.index(r, model.SAVE).flags() & Qt.ItemIsEnabled)
            self.assertFalse(model.index(r, model.CONFIRM).flags() & Qt.ItemIsEnabled)
        self.assertEqual(Project.open(edit.project.path).lines[0].text, "Один два")
        self.assertFalse(dialog.threshold.isEnabled())
        with patch.object(editor_gui, "message", return_value=False) as warning:
            dialog.reject()
            warning.assert_called_once()
        dialog.order.setCurrentIndex(1)
        self.assertEqual(model.index(2, model.WORD).data(), "Один")
        self.assertEqual(model.index(1, model.TEXT).data(), "Один друге")
        self.assertEqual(model.index(2, model.TEXT).data(), "Один друге")
        dialog.clicked(model.index(2, model.SAVE))
        self.assertEqual(Project.open(edit.project.path).lines[0].text, "Один друге")
        self.assertTrue(dialog.threshold.isEnabled())
        self.assertEqual(model.rowCount(), 2)
        dialog.clicked(model.index(1, model.CONFIRM))
        self.assertEqual(len(Project.open(edit.project.path).doubtful_words(70)), 1)
        dialog.threshold.setValue(20)
        self.assertEqual(model.rowCount(), 0)
        self.assertEqual(edit.threshold.value(), 20)
        dialog.reject()

    def test_review_highlights_repeated_words_scrolls_text_and_confirms_one_occurrence(self):
        import editor_gui
        from editor import Project
        from PySide6.QtCore import QPoint, QPointF, Qt
        from PySide6.QtGui import QWheelEvent
        from PySide6.QtTest import QTest

        tokens = [("Так", .1), *[("довга", .9)] * 100, ("Так", .9), ("Так", .3)]
        words = [tr.Word(i / len(tokens), (i + 1) / len(tokens), token if i == 0 else " " + token, 0, score)
                 for i, (token, score) in enumerate(tokens)]
        edit = self.review_editor(words)
        dialog = editor_gui.ReviewDialog(edit)
        table = dialog.table
        model = dialog.model
        dialog.show()
        self.app.processEvents()
        self.assertEqual(model.rowCount(), 3)
        text = model.index(0, model.TEXT)
        viewport = table.viewport()
        rect = table.visualRect(text)
        original = viewport.grab(rect).toImage()
        offset, limit = table.text_scroll[0]
        self.assertEqual(offset, 0)
        self.assertGreater(limit, 0)

        def wheel(steps):
            point = rect.center()
            event = QWheelEvent(QPointF(point), QPointF(viewport.mapToGlobal(point)), QPoint(),
                                QPoint(0, steps * 120), Qt.NoButton, Qt.NoModifier, Qt.ScrollUpdate, False)
            self.app.sendEvent(viewport, event)

        scroll = table.verticalScrollBar().value()
        wheel(-1)
        self.assertGreater(table.text_scroll[0][0], 0)
        self.assertEqual(table.verticalScrollBar().value(), scroll)
        wheel(-100)
        self.assertEqual(table.text_scroll[0][0], limit)
        end = viewport.grab(rect).toImage()
        self.assertNotEqual(original, end)
        color = editor_gui.warning_format().background().color()
        for image in (original, end):
            self.assertTrue(any(image.pixelColor(x, y) == color for x in range(image.width())
                                for y in range(image.height())))
        wheel(100)
        self.assertEqual(table.text_scroll[0][0], 0)

        QTest.mouseClick(viewport, Qt.LeftButton, pos=table.visualRect(model.index(1, model.WORD)).center())
        viewport.grab(rect)
        selected_offset = table.text_scroll[0][0]
        self.assertGreater(selected_offset, 0)
        line = edit.project.lines[0]
        self.assertEqual(edit.selected_ms, line.words[-1].start)
        QTest.mouseClick(viewport, Qt.LeftButton, pos=rect.center())
        viewport.grab(rect)
        self.assertEqual(table.text_scroll[0][0], selected_offset)
        self.assertEqual(edit.selected_ms, line.words[-1].start)
        QTest.mouseDClick(viewport, Qt.LeftButton, pos=rect.center())
        field = table.findChild(editor_gui.Phrase)
        self.assertIsNotNone(field)
        highlights = [(mark.cursor.selectionStart(), mark.cursor.selectedText()) for mark in field.warnings]
        self.assertEqual(highlights, [(line.words[0].first, "Так"), (line.words[-1].first, "Так")])
        self.assertEqual(field.textCursor().selectionStart(), line.words[-1].first)
        QTest.keyClick(field, Qt.Key_Escape)
        dialog.clicked(model.index(1, model.CONFIRM))
        reopened = Project.open(edit.project.path)
        self.assertEqual([w.confirmed for w in reopened.lines[0].words], [False] * (len(tokens) - 1) + [True])
        self.assertEqual(model.rowCount(), 2)
        self.assertEqual(table.rowSpan(0, model.TEXT), 1)
        self.assertEqual(model.warnings(model.index(0, model.TEXT)), [reopened.lines[0].words[0]])
        dialog.reject()

    def test_review_listens_to_whole_line_and_pauses_resumes_and_stops(self):
        import editor_gui
        from PySide6.QtWidgets import QPushButton

        edit = self.review_editor()
        with patch.object(editor_gui, "QMediaPlayer") as player, patch.object(editor_gui, "QAudioOutput"), \
             patch.object(editor_gui, "delete_player"):
            dialog = editor_gui.ReviewDialog(edit)
            model = dialog.model
            dialog.table.setColumnWidth(model.AUDIO, dialog.table.horizontalHeader().minimumSectionSize())
            dialog.show()
            self.app.processEvents()
            instance = player.return_value
            dialog.clicked(model.index(1, model.AUDIO))
            dialog.media_status(player.LoadedMedia)
            instance.setPosition.assert_called_once_with(0)
            instance.play.assert_called_once()
            self.assertEqual(dialog.fragment.end, 1000)
            self.assertEqual(model.index(0, model.AUDIO).data(), "Стоп")

            def controls(r):
                widget = dialog.table.indexWidget(model.index(r, model.AUDIO))
                return widget.findChildren(QPushButton)

            pause0, stop0 = controls(0)
            pause1, _ = controls(1)
            self.assertEqual([p.text() for p in (pause0, pause1)], ["Пауза", "Пауза"])
            dialog.position(650)
            pause1.click()
            instance.pause.assert_called_once()
            self.assertEqual([p.text() for p in (pause0, pause1)], ["Продолжить", "Продолжить"])
            self.app.processEvents()
            for pause in (pause0, pause1):
                self.assertGreaterEqual(pause.width(), pause.sizeHint().width())
            pause0.click()
            self.assertEqual(instance.play.call_count, 2)
            instance.setPosition.assert_called_once_with(0)
            self.assertEqual([p.text() for p in (pause0, pause1)], ["Пауза", "Пауза"])
            pause0.click()
            self.assertEqual(instance.pause.call_count, 2)
            stop0.click()
            instance.stop.assert_called_once()
            self.assertIsNone(dialog.playing)
            self.assertTrue(all(dialog.table.indexWidget(model.index(r, model.AUDIO)) is None for r in (0, 1)))

            instance.reset_mock()
            dialog.clicked(model.index(0, model.AUDIO))
            dialog.media_status(player.LoadedMedia)
            dialog.position(999)
            instance.pause.assert_not_called()
            dialog.position(1000)
            instance.pause.assert_called_once()
            self.assertIsNone(dialog.playing)
            self.assertEqual(model.index(1, model.AUDIO).data(), "Прослушать")

            dialog.clicked(model.index(0, model.AUDIO))
            dialog.table.setCurrentIndex(model.index(1, model.WORD))
            self.assertEqual(dialog.playing, 0)
            dialog.table.setCurrentIndex(model.index(2, model.WORD))
            self.assertIsNone(dialog.playing)
            dialog.clicked(model.index(2, model.AUDIO))
            dialog.media_status(player.LoadedMedia)
            self.assertEqual(dialog.playing, 1)
            self.assertEqual((dialog.fragment.start, dialog.fragment.end), (1000, 2000))
            instance.setPosition.assert_called_with(1000)
            dialog.reject()

    def test_editor_shortcuts(self):
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        window = gui.Window()
        self.addCleanup(self.close_window, window)
        edit = window.editor
        window.tabs.setCurrentWidget(edit)
        edit.workspace.show()
        edit.workspace.setEnabled(True)
        window.show()
        edit.open.setFocus()
        self.app.processEvents()
        with patch.object(edit, "history") as history:
            for key, modifiers in ((Qt.Key_Z, Qt.ControlModifier), (Qt.Key_Y, Qt.ControlModifier),
                                   (Qt.Key_Z, Qt.ControlModifier | Qt.ShiftModifier)):
                QTest.keyClick(edit.open, key, modifiers)
            self.assertEqual(history.call_args_list, [call(False), call(True), call(True)])
        edit.play.setEnabled(True)
        with patch.object(edit, "save_edit", return_value=False):
            clicked = Mock()
            edit.play.clicked.connect(clicked)
            QTest.keyClick(edit.open, Qt.Key_Space)
            clicked.assert_called_once()
            edit.search.setFocus()
            QTest.keyClicks(edit.search, "a b")
            self.assertEqual(edit.search.text(), "a b")
            edit.phrase.setFocus()
            QTest.keyClicks(edit.phrase, "a b")
            self.assertEqual(edit.phrase.toPlainText(), "a b")
            clicked.assert_called_once()

    def test_editor_undo_is_local_to_selected_line(self):
        import editor_gui
        from editor import Project
        from PySide6.QtGui import QTextCursor

        window = gui.Window()
        self.addCleanup(self.close_window, window)
        edit = window.editor
        self.video.touch()
        source = self.root / "identical.txt"
        source.write_text("[00:00:00.000 – 00:00:01.000] A\n"
                          "[00:00:01.000 – 00:00:02.000] AB\n", encoding="utf-8")
        with patch("editor.duration", return_value=2000), patch.object(editor_gui, "QMediaPlayer", None):
            project = Project.create(self.root / "identical.sqlite", self.video, source)
            edit.load(project)
        edit.phrase.moveCursor(QTextCursor.End)
        edit.phrase.insertPlainText("B")
        self.assertTrue(edit.phrase.document().isUndoAvailable())
        edit.choose(1)
        edit.phrase.undo()
        self.assertEqual(edit.phrase.toPlainText(), "AB")
        self.assertFalse(edit.dirty)
        edit.history(False)
        self.assertEqual([line.text for line in Project.open(project.path).lines], ["A", "AB"])

    def test_editor_preserves_manual_selection_drag_and_spaces_during_autosave(self):
        import editor_gui
        from editor import Line, Project, Word
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtGui import QTextCursor
        from PySide6.QtTest import QTest

        window = gui.Window()
        self.addCleanup(self.close_window, window)
        edit = window.editor
        window.tabs.setCurrentWidget(edit)
        self.video.touch()
        source = self.root / "overlap.txt"
        source.write_text("[00:00:00.000 – 00:00:44.000] A\n"
                          "[00:00:00.000 – 00:00:00.300] B\n", encoding="utf-8")
        words = (Word(0, 1, 37000, 39000),)
        lines = [Line(0, 44000, "A", words=words), Line(0, 300, "B")]
        with patch("editor.duration", return_value=90000), \
             patch("editor.cached_lines", return_value=lines):
            project = Project.create(self.root / "overlap.sqlite", self.video, source)
        with patch.object(editor_gui, "QMediaPlayer", None), \
             patch.object(editor_gui.MediaTask, "waveform", return_value=bytearray([0])):
            edit.load(project)
            window.show()
            self.app.processEvents()
        self.assertEqual(edit.index, 1)
        edit.items.setCurrentRow(0)
        self.assertEqual(edit.index, 0)
        self.assertEqual(edit.phrase.toPlainText(), "A")
        edit.position(0)  # Плеєр може повторно повідомити ту саму позицію.
        self.assertEqual(edit.index, 0)
        edit.seek(0)
        self.assertEqual(edit.index, 1)
        self.assertEqual(edit.phrase.toPlainText(), "B")
        edit.pan.setValue(30000)
        self.app.processEvents()
        timeline = edit.timeline
        point = QPoint(round(timeline.x(44000)), timeline.TOP + 12)
        QTest.mousePress(timeline, Qt.LeftButton, pos=point)
        self.assertEqual(timeline.drag, (0, "end", 44000))
        self.assertEqual(edit.index, 0)
        self.assertEqual(timeline.left, 30000)
        QTest.mouseMove(timeline, point - QPoint(5, 0))
        QTest.mouseRelease(timeline, Qt.LeftButton, pos=point - QPoint(5, 0))
        self.assertIsNone(timeline.drag)
        self.assertEqual(timeline.left, 30000)
        self.assertTrue(43000 < project.lines[0].end < 44000)
        self.assertEqual(project.lines[0].words, words)
        self.assertEqual(Project.open(project.path).lines, project.lines)

        edit.phrase.moveCursor(QTextCursor.End)
        QTest.keyClicks(edit.phrase, " hello ")
        QTest.qWait(750)
        self.assertFalse(edit.dirty)
        self.assertEqual(edit.phrase.toPlainText(), "A hello ")
        self.assertEqual(edit.phrase.offsets(), (8, 8))
        self.assertEqual(Project.open(project.path).lines[0].text, "A hello ")
        QTest.keyClicks(edit.phrase, "world")
        QTest.qWait(750)
        self.assertEqual(Project.open(project.path).lines[0].text, "A hello world")
        edit.phrase.setPlainText("  hello world ")
        cursor = edit.phrase.textCursor()
        cursor.setPosition(8)
        cursor.setPosition(13, QTextCursor.KeepAnchor)
        edit.phrase.setTextCursor(cursor)
        with patch.object(editor_gui.QInputDialog, "getItem", return_value=("C", True)):
            edit.assign()
        self.assertEqual([(line.text, line.speaker) for line in project.lines],
                         [("hello", ""), ("B", ""), ("world", "C")])
        self.assertEqual(Project.open(project.path).lines, project.lines)
        starts = [line.start for line in project.lines]
        self.assertEqual(starts, sorted(starts))
        assigned = project.lines.copy()
        edit.undo.click()
        self.assertEqual([line.text for line in project.lines], ["  hello world ", "B"])
        edit.redo.click()
        self.assertEqual(project.lines, assigned)
        self.assertEqual(Project.open(project.path).lines, assigned)

    def test_editor_overlapping_lines_keep_active_earlier_caption(self):
        from editor import Line
        from editor_gui import active_index
        from subtitles import cues

        lines = [Line(100, 1000, "Тривала репліка", "А"), Line(300, 500, "Так", "Б")]
        for items, resumed in ((lines, 0), (cues(lines), 2)):
            with self.subTest(items=items):
                self.assertEqual(active_index(items, 200), 0)
                self.assertEqual(active_index(items, 400), 1)
                self.assertEqual(active_index(items, 500), resumed)
                self.assertEqual(active_index(items, 999), resumed)
                self.assertEqual(active_index(items, 1000), -1)
        # Репліка з кількох титрів може перекривати наступну коротку репліку.
        wrapped = cues([Line(0, 10000, " ".join(["Довга репліка"] * 20)), Line(100, 300, "Так")])
        self.assertGreater(len(wrapped), 2)
        index = active_index(wrapped, 200)
        self.assertGreaterEqual(index, 0)
        self.assertEqual(wrapped[index].text, "Так")
        index = active_index(wrapped, 300)
        self.assertGreaterEqual(index, 0)
        self.assertLessEqual(wrapped[index].start, 300)
        self.assertGreater(wrapped[index].end, 300)
        self.assertNotEqual(wrapped[index].text, "Так")

    def test_preview_samples_latest_frame_with_only_one_conversion_in_flight(self):
        from editor_gui import Screen, preview_image
        from PySide6.QtGui import QImage

        executor = Mock()
        screen = Screen(executor)
        self.addCleanup(screen.close)
        self.addCleanup(screen.timer.stop)
        sink = Mock()
        first, skipped, latest, sought = (Mock(isValid=Mock(return_value=True), startTime=Mock(return_value=pts))
                                         for pts in (0, 1000, 2000, 3000))
        first_job, latest_job = Future(), Future()
        executor.submit.side_effect = [first_job, latest_job]
        screen.preview(sink, 480, 15)
        self.assertEqual(screen.timer.interval(), 67)
        sink.videoFrame.return_value = first
        screen.sample()
        sink.videoFrame.return_value = skipped
        screen.sample()
        sink.videoFrame.assert_called_once_with()
        executor.submit.assert_called_once()

        def convert(frame):
            with patch("editor_gui.preview_image", wraps=preview_image) as preview:
                frame.toImage.return_value = source
                function, = executor.submit.call_args.args
                result = function()
                preview.assert_called_once_with(frame, 480)
                return result

        sink.videoFrame.return_value = latest
        source = QImage(1920, 1080, QImage.Format_RGB32)
        image = convert(first)
        self.assertEqual(image.height(), 480)
        self.assertEqual(preview_image(first, 0).size(), source.size())
        first_job.set_result(image)
        screen.sample()
        self.assertEqual(screen.image.size(), image.size())
        self.assertEqual(screen.frames, 1)
        self.assertEqual(executor.submit.call_count, 2)

        # Після переходу до іншої позиції завершений старий кадр не має з'являтися.
        screen.reset_frame()
        self.assertTrue(screen.image.isNull())
        new_job = Future()
        executor.submit.side_effect = None
        executor.submit.return_value = new_job
        sink.videoFrame.return_value = sought
        latest_job.set_result(convert(latest))
        screen.sample()
        self.assertTrue(screen.image.isNull())
        self.assertEqual(screen.frames, 1)
        self.assertIs(screen.pending, new_job)
        self.assertEqual(executor.submit.call_count, 3)

        # Зупинка звільняє останній кадр навіть під час конвертації.
        screen.preview()
        self.assertIsNone(screen.sink)
        new_job.set_result(convert(sought))
        screen.sample()
        self.assertIsNone(screen.pending)
        self.assertTrue(screen.image.isNull())
        self.assertFalse(screen.timer.isActive())

    def test_editor_preview_modes_seek_stop_and_tab_change(self):
        import editor_gui
        from editor import Project
        from PySide6.QtCore import QUrl

        # Тестуємо поведінку віджетів без звукового пристрою чи декодера.
        media = Mock(return_value=self.mock_player())
        media_patch = patch.object(editor_gui, "QMediaPlayer", media)
        media_patch.start()
        self.addCleanup(media_patch.stop)
        self.video.touch()
        source = self.root / "playback.txt"
        source.write_text("[00:00:00.100 – 00:00:01.000] A\n"
                          "[00:00:01.100 – 00:00:02.000] B\n", encoding="utf-8")
        with patch("editor.duration", return_value=3000):
            project = Project.create(self.root / "playback.sqlite", self.video, source)
        with patch.object(editor_gui, "QVideoSink", create=True) as sink_type, \
             patch.object(editor_gui, "QVideoFrame", create=True) as frame_type, \
             patch.object(editor_gui, "QAudioOutput", create=True) as audio_type, \
             patch.object(editor_gui.MediaTask, "waveform", return_value=bytearray([0])):
            window = gui.Window()
            self.addCleanup(self.close_window, window)
            edit = window.editor
            window.tabs.setCurrentWidget(edit)
            edit.load(project)
            self.assertEqual([edit.quality.itemData(i) for i in range(edit.quality.count())],
                             [(480, 15), (720, 24), (0, 30), (0, 0)])
            self.assertEqual(edit.quality.currentData(), (480, 15))
            self.assertIsNone(edit.player)

            player = media.return_value
            player.videoTracks.return_value = [object()]
            player.activeVideoTrack.return_value = 0
            player.setActiveVideoTrack.side_effect = lambda n: setattr(player.activeVideoTrack, "return_value", n)
            player.hasAudio.return_value = True
            player.playbackState.return_value = media.PausedState
            player.position.return_value = 0
            player.setPosition.side_effect = lambda n: setattr(player.position, "return_value", n)
            player.setSource.side_effect = lambda url: setattr(player.position, "return_value", 0)
            edit.seek(350)
            self.assertTrue(edit.loading)
            player.setSource.assert_called_once_with(QUrl.fromLocalFile(str(self.video)))
            edit.seek(1500)
            edit.player_position(0)
            self.assertEqual(edit.screen.ms, 1500)
            self.assertEqual(edit.index, 1)
            player.setPosition.assert_not_called()
            edit.media_status(media.LoadedMedia)
            player.setPosition.assert_called_once_with(1500)
            audio_type.assert_not_called()
            sink = sink_type.return_value
            self.assertIs(edit.screen.sink, sink)
            self.assertEqual(edit.screen.height_limit, 480)
            self.assertEqual(edit.screen.timer.interval(), 67)

            for mode, height, interval in ((1, 720, 42), (2, 0, 34)):
                edit.quality.setCurrentIndex(mode)
                self.assertIs(edit.screen.sink, sink)
                self.assertEqual(edit.screen.height_limit, height)
                self.assertEqual(edit.screen.timer.interval(), interval)
            # Після закінчення запису перехід повертає плеєр на паузу для показу кадру.
            player.playbackState.return_value = media.StoppedState
            edit.media_status(media.EndOfMedia)
            edit.player_position(3000)
            player.pause.reset_mock()
            edit.seek(1600)
            player.pause.assert_called_once_with()
            player.playbackState.return_value = media.PausedState
            sink.setVideoFrame.assert_called_with(frame_type.return_value)
            player.setPosition.assert_called_with(1600)
            edit.quality.setCurrentIndex(3)
            self.assertIsNone(edit.screen.sink)
            self.assertFalse(edit.screen.timer.isActive())
            player.setVideoSink.assert_called_with(None)
            player.setActiveVideoTrack.assert_called_with(-1)
            sink.deleteLater.assert_called_once_with()

            edit.quality.setCurrentIndex(0)
            self.assertIs(edit.screen.sink, sink)
            player.setActiveVideoTrack.assert_called_with(0)
            player.setPosition.assert_called_with(1600)
            edit.quality.setCurrentIndex(3)
            edit.start_playback()
            audio_type.assert_called_once_with(player)
            player.setAudioOutput.assert_called_with(audio_type.return_value)
            player.play.assert_called_once_with()
            edit.play_state(media.PlayingState)
            self.assertTrue(edit.diagnostics.isActive())
            edit.halt.click()
            player.assert_has_calls([call.blockSignals(True), call.stop(), call.setVideoSink(None),
                                     call.setAudioOutput(None), call.deleteLater()])
            player.setSource.assert_called_once_with(QUrl.fromLocalFile(str(self.video)))
            self.assertEqual(edit.screen.ms, 1600)
            self.assertEqual(edit.index, 1)
            self.assertEqual(edit.seekbar.value(), 1600)
            self.assertIsNone(edit.player)
            self.assertIsNone(edit.audio)
            self.assertFalse(edit.diagnostics.isActive())

            edit.seek(1700)
            media.assert_called_once_with(edit)
            edit.start_playback()
            self.assertTrue(edit.loading)
            self.assertTrue(edit.autoplay)
            self.assertEqual(media.call_count, 2)
            window.tabs.setCurrentWidget(window.dictionary)
            self.assertIsNone(edit.player)
            self.assertFalse(edit.autoplay)
            self.assertFalse(edit.loading)
            self.assertEqual(edit.screen.ms, 1700)
            self.assertEqual(player.stop.call_count, 2)
            window.tabs.setCurrentWidget(edit)
            self.assertIsNone(edit.player)
            self.assertEqual(media.call_count, 2)

            edit.quality.setCurrentIndex(0)
            edit.media_status(media.LoadedMedia)
            edit.seek(1100)
            edit.escape.activated.emit()
            self.assertIsNone(edit.player)
            self.assertEqual(edit.screen.ms, 1100)
            edit.items.itemClicked.emit(edit.items.currentItem())
            self.assertTrue(edit.loading)
            self.assertEqual(media.call_count, 4)
            self.assertEqual(edit.screen.ms, 1100)
            edit.media_status(media.LoadedMedia)

            edit.seek(1750)
            edit.repeat.setChecked(True)
            edit.escape.activated.emit()
            self.assertIsNone(edit.player)
            self.assertIsNone(edit.interval)
            edit.toggle()
            self.assertTrue(edit.autoplay)
            self.assertEqual(edit.screen.ms, 1750)
            self.assertEqual(edit.interval, (1100, 2000))
            player.play.reset_mock()
            player.setPosition.reset_mock()
            player.position.return_value = 0
            edit.media_status(media.LoadedMedia)
            player.setPosition.assert_called_once_with(1750)
            player.play.assert_called_once_with()

    def test_window_shutdown_waits_for_preview_then_players_then_workers(self):
        import editor_gui
        from editor import Fragment, Line
        from PySide6.QtCore import QEvent, QObject, QTimer
        from PySide6.QtGui import QImage
        from PySide6.QtTest import QSignalSpy

        media_patch = patch.object(editor_gui, "QMediaPlayer")
        media = media_patch.start()
        self.addCleanup(media_patch.stop)
        window = gui.Window()
        self.addCleanup(self.close_window, window)
        edit = window.editor
        window.tabs.setCurrentWidget(edit)
        window.show()
        self.app.processEvents()
        main_object, listen_object = QObject(), QObject()
        player, sink, audio = Mock(destroyed=main_object.destroyed), Mock(), Mock()
        fragment = Fragment.select(Line(0, 1000, "А"))
        with patch.object(edit, "project", SimpleNamespace(media=self.video)), \
             patch.object(tr, "cached_model", return_value=(self.hub, 0)):
            edit.recognition = editor_gui.RecognitionDialog(edit, fragment, False)
        listener = edit.recognition.player = Mock(destroyed=listen_object.destroyed)
        player.playbackState.return_value = media.PlayingState
        edit.player, edit.sink, edit.audio = player, sink, audio
        edit.player_available = True
        sink.videoFrame.return_value.startTime.return_value = 0
        edit.screen.preview(sink, 480, 15)
        preview_started, release_preview = Event(), Event()
        search_started, release_search = Event(), Event()

        def convert(frame, height):
            preview_started.set()
            if not release_preview.wait(5):
                raise TimeoutError("Конвертація не звільнена вчасно")
            return QImage()

        def search():
            search_started.set()
            if not release_search.wait(5):
                raise TimeoutError("Пошук не звільнений вчасно")
            return []

        task = Mock()
        edit.jobs["wave"] = (task, edit.executor.submit(bytearray))
        started = QSignalSpy(window.shutdown_started)
        finished = QSignalSpy(window.shutdown_finished)
        try:
            with patch.object(editor_gui, "preview_image", side_effect=convert):
                edit.screen.sample()
                self.assertTrue(preview_started.wait(5))
            pending = edit.screen.pending
            search_job = window.speakers.search.submit(search)
            self.assertTrue(search_started.wait(5))
            edit.poller.start(100)
            edit.save_timer.start(100)
            edit.diagnostics.start(100)
            window.speakers.timer.start(150)
            self.assertTrue(window.close())
            self.assertFalse(window.isVisible())
            self.assertTrue(window.closing)
            self.assertEqual(started.count(), 1)
            task.cancel.assert_called_once_with()
            for timer in (edit.poller, edit.save_timer, edit.diagnostics, edit.screen.timer,
                          window.speakers.timer):
                self.assertFalse(timer.isActive())
            self.assertIsNone(edit.screen.sink)
            self.assertIs(edit.screen.pending, pending)
            self.assertIs(edit.player, player)
            self.assertIs(edit.sink, sink)
            self.assertIs(edit.audio, audio)
            self.assertFalse(edit.player_available)
            self.assertFalse(pending.done())
            self.assertEqual(finished.count(), 0)
            player.assert_has_calls([call.blockSignals(True), call.playbackState(), call.pause()])
            player.pause.assert_called_once_with()
            player.stop.assert_not_called()
            player.deleteLater.assert_not_called()

            # Перевіряємо, що цикл подій працює, хоча конвертація ще заблокована.
            tick = Mock()
            QTimer.singleShot(0, tick)
            self.app.processEvents()
            tick.assert_called_once_with()
            player.stop.assert_not_called()
            release_preview.set()
            pending.result(timeout=5)
            self.wait_until(lambda: player.deleteLater.called)
            listener.deleteLater.assert_called_once_with()
            self.assertEqual(len(edit.pending_players), 2)
            self.assertIsNone(window.waiter.ident)

            # Доставляємо справжні сигнали destroyed окремо, без запуску декодера.
            for count, obj in ((2, main_object), (1, listen_object)):
                obj.deleteLater()
                self.app.sendPostedEvents(obj, QEvent.DeferredDelete)
                self.assertEqual(len(edit.pending_players), count)
                self.assertFalse(edit.release_playback())
                self.assertIsNone(window.waiter.ident)
                self.wait_until(lambda: len(edit.pending_players) == count - 1)
            self.wait_until(lambda: window.shutdown.editor_stopped)
            self.assertTrue(window.shutdown.playback_released)
            self.assertFalse(window.shutdown.search_stopped)
            self.assertFalse(window.shutdown.ready_for_deletion)
            self.assertFalse(search_job.done())
            self.assertEqual(finished.count(), 0)
        finally:
            release_preview.set()
            release_search.set()
        self.wait_until(finished.count)
        search_job.result(timeout=5)
        self.assertTrue(window.shutdown.search_stopped)
        self.assertTrue(window.shutdown.ready_for_deletion)
        self.assertFalse(window.shutdown.complete())
        self.assertEqual(finished.count(), 1)
        self.assertFalse(window.waiter.is_alive())
        self.assertIsNone(edit.screen.pending)
        self.assertFalse(edit.jobs)
        self.assertIsNone(edit.player)
        self.assertIsNone(edit.sink)
        self.assertIsNone(edit.audio)
        player.assert_has_calls([call.stop(), call.setVideoSink(None), call.setAudioOutput(None),
                                 call.deleteLater()])
        player.setSource.assert_not_called()

    def test_disable_automatic_preview_on_project_load(self):
        import editor_gui
        from editor import Project

        self.video.touch()
        source = self.root / "preview.txt"
        source.write_text("[00:00:00.100 – 00:00:01.000] A\n", encoding="utf-8")
        with patch("editor.duration", return_value=2000):
            project = Project.create(self.root / "preview.sqlite", self.video, source)
        media_patch = patch.object(editor_gui, "QMediaPlayer", return_value=self.mock_player())
        media = media_patch.start()
        self.addCleanup(media_patch.stop)
        window = gui.Window()
        self.addCleanup(self.close_window, window)
        edit = window.editor
        window.tabs.setCurrentWidget(edit)
        window.show()
        self.app.processEvents()
        with patch.object(editor_gui.MediaTask, "waveform", return_value=bytearray()), \
             patch.dict(os.environ, {"VIDEO_TRANSCRIBER_NO_PREVIEW": "1"}):
            self.assertTrue(edit.isVisible())
            edit.load(project)
            media.assert_not_called()
            self.assertIsNone(edit.player)
            self.assertTrue(edit.player_available)
            self.assertEqual(edit.screen.ms, 100)
            edit.seek(500)
            media.assert_called_once_with(edit)
            self.assertIs(edit.player, media.return_value)
            with patch.dict(os.environ, {"VIDEO_TRANSCRIBER_NO_PREVIEW": "0"}):
                edit.load(project)
                self.assertEqual(media.call_args_list, [call(edit), call(edit)])
                self.assertIs(edit.player, media.return_value)

    def test_window_reports_real_job_error_and_reenables_controls(self):
        window = gui.Window()
        self.addCleanup(self.close_window, window)
        form = window.transcription
        form.video.edit.setText(str(self.video))
        form.start()
        try:
            self.assertFalse(form.settings.isEnabled())
            self.assertFalse(form.stop.isHidden())
            deadline = time.monotonic() + 10
            while form.job and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(0.01)
            self.assertIsNone(form.job)
            self.assertEqual(form.stage.text(), "Обработка прервана")
            self.assertIn("Файл не найден", form.history.toPlainText())
            self.assertTrue(form.settings.isEnabled())
            self.assertTrue(form.stop.isHidden())
        finally:
            if form.job:
                form.job.cancel()
                form.job.close()
                form.timer.stop()
                form.job = None

    def test_speaker_invalid_destination_and_close_with_unsaved_labels(self):
        window = gui.Window()
        self.addCleanup(self.close_window, window)
        source = self.root / "demo.speakers.txt"
        original = "[00:00:00.000 – 00:00:01.000] Собеседник 1: A\n"
        source.write_text(original, encoding="utf-8")
        speakers = window.speakers
        speakers.load(source)
        speakers.name.setText("Голос А")
        started = Mock()
        window.shutdown_started.connect(started)
        speakers.destination.edit.setText(r"C:\invalid")
        with patch.object(host, "WINDOWS", False), patch.object(tr.shutil, "which", return_value="wslpath"), \
             patch.object(tr.subprocess, "check_output", side_effect=subprocess.CalledProcessError(1, "wslpath")), \
             patch.object(gui, "message") as message, patch.object(gui, "review") as review:
            speakers.save()
            message.assert_called_once()
            self.assertIn("Не удалось определить папку", message.call_args.args[1])
            review.assert_not_called()
        self.assertEqual(speakers.entries, {"1": "Голос А"})
        self.assertEqual(source.read_text(encoding="utf-8"), original)
        window.show()
        with patch.object(gui, "message", return_value=False) as message:
            self.assertFalse(window.close())
            message.assert_called_once()
            self.assertIn("без сохранения подписей", message.call_args.args[1])
            self.assertTrue(window.isVisible())
            self.assertFalse(window.closing)
            started.assert_not_called()
            self.assertIsNone(window.editor.executor.submit(lambda: None).result(timeout=5))
            self.assertIsNone(speakers.search.submit(lambda: None).result(timeout=5))
        speakers.name.clear()
        self.assertEqual(speakers.entries, {})
        with patch.object(gui, "message") as message:
            self.assertTrue(window.close())
            message.assert_not_called()

    def test_modal_dialogs_are_disposed_and_token_cleared(self):
        from PySide6.QtCore import QEvent, QTimer
        from PySide6.QtWidgets import QDialog, QLineEdit, QWidget

        parent = QWidget()
        self.addCleanup(parent.close)

        def dismiss():
            self.app.activeModalWidget().reject()

        for show in (lambda: gui.message(parent, "Test", ask=True),
                     lambda: gui.review(parent, "Test", "Synthetic preview", "Save")):
            QTimer.singleShot(0, dismiss)
            self.assertFalse(show())
            self.app.sendPostedEvents(None, QEvent.DeferredDelete)
            self.assertEqual(parent.findChildren(QDialog), [])

        fields = []

        def enter_token():
            dialog = self.app.activeModalWidget()
            fields.extend(field for field in dialog.findChildren(QLineEdit) if field.echoMode() == QLineEdit.Password)
            if fields:
                fields[0].setText("dummy_fixture_token")
            dialog.accept()

        QTimer.singleShot(0, enter_token)
        self.assertEqual(gui.ask_token(parent), {"token": "dummy_fixture_token", "save": False})
        self.assertEqual(len(fields), 1)
        self.assertEqual(fields[0].text(), "")
        self.app.sendPostedEvents(None, QEvent.DeferredDelete)
        self.assertEqual(parent.findChildren(QDialog), [])

    def test_timeline_elided_ukrainian_labels_keep_distinct_speaker_numbers(self):
        from PySide6.QtGui import QFontMetrics
        from editor_gui import Timeline

        font = self.app.font()
        font.setPixelSize(24)
        metrics = QFontMetrics(font)
        labels = []
        for number in ("1", "2"):
            speaker = f"Співрозмовник {number}"
            label = Timeline.track_label(speaker, metrics)
            self.assertLess(len(label), len(speaker))
            self.assertTrue(label.endswith(number), label)
            labels.append(label)
        self.assertNotEqual(*labels)

    def test_speakers_tab_localizes_imported_labels_and_review(self):
        source = self.root / "demo.speakers.txt"
        source.write_text("[00:00:00.000 – 00:00:01.000] Співрозмовник 1: A\n", encoding="utf-8")
        with patch.object(i18n, "_language", "en"):
            speakers = gui.Speakers()
            self.addCleanup(speakers.close)
            speakers.load(source)
            self.assertIn("Speaker 1", speakers.numbers.item(0).text())
            speakers.name.setText("Alice")
            with patch.object(gui, "review", return_value=False) as review:
                speakers.save()
            self.assertIn("Speaker 1", review.call_args.args[2])
            self.assertIn("Alice", review.call_args.args[2])

    def test_dictionary_and_speaker_editors(self):
        dictionary = gui.Dictionary()
        self.addCleanup(dictionary.close)
        dictionary.reload()
        dictionary.input.setText("Київ, Львів")
        dictionary.add()
        self.assertEqual(dictionary.items.count(), 2)
        dictionary.items.item(0).setSelected(True)
        with patch.object(gui, "message", return_value=True):
            dictionary.remove()
        self.assertEqual(tr.read_terms(), ["Львів"])
        speakers = gui.Speakers()
        self.addCleanup(speakers.close)
        source = self.root / "demo.speakers.txt"
        prefix = "[00:00:00.000 – 00:00:01.000] "
        original = prefix + "Собеседник 1: A\n" + prefix + "Собеседник 2: B\n"
        source.write_text(original, encoding="utf-8")
        speakers.load(source)
        self.assertIn("A", speakers.examples.toPlainText())
        speakers.name.setText("Голос А")
        speakers.numbers.setCurrentRow(1)
        speakers.merge.setCurrentIndex(speakers.merge.findData("=1"))
        with patch.object(gui, "review", return_value=True), patch.object(gui, "preview"):
            speakers.save()
        self.assertEqual(source.read_text(encoding="utf-8"), original)
        self.assertEqual(tr.named_target(source).read_text(encoding="utf-8"),
                         original.replace("Собеседник 1", "Голос А").replace("Собеседник 2", "Голос А"))


if __name__ == "__main__":
    unittest.main()

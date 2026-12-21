"""Обмін подіями з окремою групою процесів обробки."""

import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time

import i18n
from i18n import t
import host


class Job:
    def __init__(self):
        # Батьківський процес прибирає WAV навіть після примусової зупинки моделі.
        self.temp = tempfile.TemporaryDirectory(prefix="video-transcriber-")
        self.buffer = b""
        self.cancelled = False
        self.closed = False
        self.channel = None
        env = dict(os.environ, TMPDIR=self.temp.name)
        env[i18n.WORKER_LANGUAGE] = i18n.current_language()
        try:
            if host.WINDOWS:
                # Запускаємо базовий інтерпретатор напряму. Посередник venv може
                # створити дочірній процес ще до призначення Job Object.
                python = Path(sys._base_executable)
                if python.name.lower() == "pythonw.exe":
                    python = python.with_name("python.exe")
                self.process = subprocess.Popen(
                    [str(python), "-X", "utf8", "-B", str(Path(__file__).with_name("transcribe.py")),
                     "--_gui"],
                    env=dict(env, TEMP=self.temp.name, TMP=self.temp.name),
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0,
                    **host.gui_process_options(),
                )
                self.channel = self.process.stdout
                try:
                    self.tree = host.ProcessTree(self.process.pid)
                except BaseException:
                    self.process.kill()
                    self.process.wait()
                    self.process.stdin.close()
                    raise
                return
            self.channel, child = socket.socketpair()
            with child:
                self.process = subprocess.Popen(
                    [sys.executable, "-X", "utf8", "-B", str(Path(__file__).with_name("transcribe.py")),
                     "--_gui", str(child.fileno())],
                    pass_fds=(child.fileno(),), start_new_session=True,
                    env=env,
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
        except BaseException:
            if self.channel:
                self.channel.close()
            self.temp.cleanup()
            raise

    def transcribe(self, options):
        # Кожна група процесів має власну приватну теку. Читаємо результат
        # лише після успішного завершення, до прибирання теки в close().
        self.result_path = Path(self.temp.name) / "transcription.json"
        self.reply(dict(task="transcribe", options=options, project_result=str(self.result_path)))

    def result_lines(self):
        from editor import Line, Word

        try:
            rows = json.loads(self.result_path.read_text(encoding="utf-8"))
            return [Line(row["start"], row["end"], row["text"], row["speaker"],
                         tuple(Word(**word) for word in row["words"])) for row in rows]
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ValueError(t("worker.read_failed")) from exc

    def reply(self, data):
        packet = (json.dumps(data) + "\n").encode()
        while packet:
            if host.WINDOWS:
                packet = packet[self.process.stdin.write(packet):]
            else:
                packet = packet[os.write(self.channel.fileno(), packet):]

    def events(self):
        while True:
            try:
                chunk = (host.read_pipe(self.channel) if host.WINDOWS
                         else self.channel.recv(65536, socket.MSG_DONTWAIT))
            except BlockingIOError:
                break
            if not chunk:
                break
            self.buffer += chunk
            while b"\n" in self.buffer:
                line, self.buffer = self.buffer.split(b"\n", 1)
                yield json.loads(line)

    def cancel(self):
        if self.process.returncode is None and not self.cancelled:
            self.cancelled = True
            # Зупиняємо і вкладені FFmpeg, pip та процеси моделей, без повтору на CPU.
            if host.WINDOWS:
                self.tree.close()
                return
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    def close(self):
        if self.closed:
            return
        self.channel.close()
        try:
            if self.process.poll() is None:
                self.cancel()
            if host.WINDOWS:
                self.tree.close()
                self.process.stdin.close()
            elif self.cancelled:
                # Координатор може завершитися раніше за вкладені процеси.
                deadline = time.monotonic() + 0.3
                try:
                    while time.monotonic() < deadline:
                        self.process.poll()
                        os.killpg(self.process.pid, 0)
                        time.sleep(0.01)
                    os.killpg(self.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            self.process.wait()
        finally:
            self.temp.cleanup()
        self.closed = True


class VoiceJob(Job):
    """Обмінюємося лише межами фрагментів і векторами, без імен та тексту."""

    def __init__(self, media, groups, search):
        super().__init__()
        self.request = dict(task="voice_profiles", media=str(media), groups=groups, search=search)
        self.vectors = self.examples = self.error = None
        self.status = t("worker.starting")

    def poll(self):
        code = self.process.poll()
        for data in self.events():
            if data["event"] == "ready":
                self.reply(self.request)
            elif data["event"] == "part":
                self.status = t("worker.progress", index=data['index'], total=data['total'])
            elif data["event"] == "error":
                self.error = data["message"]
            elif data["event"] == "voice_vectors":
                self.vectors = data["vectors"]
                self.examples = data.get("examples")
        if code is None:
            return None
        if code or self.error or not self.vectors or len(self.vectors) != len(self.request["groups"]):
            raise ValueError(self.error or t("worker.failed"))
        if not isinstance(self.examples, list) or len(self.examples) != len(self.vectors):
            raise ValueError(t("worker.examples"))
        for group, vector, index in zip(self.request["groups"], self.vectors, self.examples):
            if vector is not None and (type(index) is not int or not 0 <= index < len(group)):
                raise ValueError(t("worker.invalid"))
        return self.vectors

"""Перевірки локальної бібліотеки голосів без завантаження моделей."""

from contextlib import closing
from dataclasses import replace
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
import unittest
from unittest.mock import Mock, patch

import test_gui

import host
import transcribe as tr
import voice_library as voices
from editor import Line, Project, Word, timestamp
from gui_bridge import VoiceJob


def vector(index):
    result = [0.0] * 256
    result[index] = 1.0
    return result


class VoiceTestCase(test_gui.GuiTestCase):
    def project(self, name="first", *, plain=False, extra_sample=False):
        self.video.touch()
        source = self.root / (name + (".txt" if plain else ".speakers.txt"))
        speakers = ["", ""] if plain else ["Собеседник 1", "Ручне ім’я", "Собеседник 2",
                                            "Собеседник 1", ""]
        lines = [Line(i * 3000, i * 3000 + (2000 if i < 3 or (extra_sample and i == 3) else 1000), f"Репліка {i}", speaker,
                      (Word(0, 7, i * 3000, i * 3000 + 1000, .7, True),))
                 for i, speaker in enumerate(speakers)]
        source.write_text("".join(f"[{timestamp(line.start)} – {timestamp(line.end)}] "
                                  f"{line.text if plain else line.speaker + ': ' + line.text}\n"
                                  for line in lines), encoding="utf-8")
        def with_words(media, parsed, duration):
            return [replace(line, words=template.words) for line, template in zip(parsed, lines)]

        with patch("editor.duration", return_value=15000), patch("editor.cached_lines", side_effect=with_words):
            return Project.create(self.root / f"{name}.sqlite", self.video, source)


class LibraryTests(VoiceTestCase):
    def test_shared_library_rename_delete_preserves_project_and_source(self):
        first = self.project()
        second = self.project("second")
        sources = [p.transcript.read_bytes() for p in (first, second)]
        library = voices.Library()
        library.add("  Голос А  ", [x * 2 for x in vector(0)])
        library.add("Голос Б", vector(1))
        self.assertEqual(library.path, self.config / "voices.sqlite")
        reopened = voices.Library()
        profile = next(p for p in reopened.profiles() if p.name == "Голос А")
        self.assertEqual(profile.vector, tuple(vector(0)))
        with self.assertRaises(ValueError):
            reopened.add("гОЛОС а", vector(1))
        second.apply_voice_names(second.revision, {"Собеседник 1": voices.match(vector(0), reopened.profiles())})
        first_lines, second_lines = first.lines.copy(), second.lines.copy()
        reopened.rename(profile, "Голос В")
        self.assertEqual(voices.match(vector(0), library.profiles()), "Голос В")
        with self.assertRaises(ValueError):
            library.delete(profile)
        renamed = next(p for p in library.profiles() if p.name == "Голос В")
        with self.assertRaises(ValueError):
            library.rename(renamed, "голос б")
        library.delete(renamed)
        self.assertIsNone(voices.match(vector(0), reopened.profiles()))
        self.assertEqual(Project.open(first.path).lines, first_lines)
        self.assertEqual(Project.open(second.path).lines, second_lines)
        self.assertEqual([p.transcript.read_bytes() for p in (first, second)], sources)
        with closing(sqlite3.connect(library.path)) as db:
            self.assertEqual([c[1] for c in db.execute("PRAGMA table_info(profiles)")],
                             ["id", "name", "name_key", "model", "vector"])
            self.assertEqual(db.execute("SELECT name, model, length(vector) FROM profiles").fetchall(),
                             [("Голос Б", voices.MODEL, 1024)])
        if not host.WINDOWS:
            self.assertEqual(library.path.stat().st_mode & 0o777, 0o600)

    def test_foreign_project_database_is_not_modified(self):
        project = self.project()
        library = voices.Library()
        library.path.parent.mkdir(parents=True)
        project.path.rename(library.path)
        before = library.path.read_bytes()
        with self.assertRaises(ValueError):
            library.profiles()
        self.assertEqual(library.path.read_bytes(), before)
        with self.assertRaises(ValueError):
            library.add("Голос А", vector(0))
        self.assertEqual(library.path.read_bytes(), before)
        self.assertEqual(Project.open(library.path).lines, project.lines)

    def test_weak_ambiguous_and_incompatible_profiles(self):
        library = voices.Library()
        library.add("А", vector(0))
        library.add("Б", vector(1))
        self.assertEqual(voices.match(vector(0), library.profiles()), "А")
        self.assertIsNone(voices.match(vector(2), library.profiles()))
        ambiguous = [a + b for a, b in zip(vector(0), vector(1))]
        self.assertIsNone(voices.match(ambiguous, library.profiles()))
        near_tie = [a + .95 * b for a, b in zip(vector(0), vector(1))]
        self.assertIsNone(voices.match(near_tie, library.profiles()))
        library.add("Застарілий", vector(2))
        library.add("Пошкоджений", vector(3))
        with library.connect() as db:
            db.execute("UPDATE profiles SET model='obsolete' WHERE name='Застарілий'")
            db.execute("UPDATE profiles SET vector=? WHERE name='Пошкоджений'", (b"invalid",))
        profiles = library.profiles()
        unavailable = [p for p in profiles if p.vector is None]
        self.assertEqual({p.name for p in unavailable}, {"Застарілий", "Пошкоджений"})
        self.assertIsNone(voices.match(vector(2), profiles))
        self.assertIsNone(voices.match(vector(3), profiles))
        for profile in unavailable:
            library.delete(profile)
        for name in (" ", "Ім’я: текст", "А\nБ", "Собеседник 123", "А" * 101):
            with self.subTest(name=name), self.assertRaises(ValueError):
                library.add(name, vector(2))
        for invalid in ([], [0] * 256, [math.nan] * 256, [math.inf] * 256):
            with self.subTest(invalid=invalid[:2]), self.assertRaises(ValueError):
                library.add("Новий", invalid)
        self.assertEqual(len(library.profiles()), 2)

    def test_localized_labels_are_searchable_and_reserved(self):
        for code, label in (("en", "Speaker 1"), ("uk", "Співрозмовник 1")):
            with self.subTest(code=code), patch.object(tr.i18n, "_language", code):
                project = self.project(code)
                groups = voices.samples(project.lines, 15000, search=True)
                self.assertEqual(groups[label], [project.lines[0]])
                self.assertNotIn("Ручне ім’я", groups)
                with self.assertRaises(ValueError):
                    voices.profile_name(label)
                project.apply_voice_names(project.revision, {label: "Анна"})
                self.assertEqual([line.speaker for line in project.lines[:2]], ["Анна", "Ручне ім’я"])

    def test_sample_selection_excludes_overlap_short_outside_and_manual_names_from_search(self):
        label = "Собеседник 1"
        overlap = [Line(0, 10000, "Довга", label), Line(1000, 3000, "Вкладена", label),
                   Line(5000, 7500, "Перетин", label)]
        short = Line(10000, 11499, "Коротка", label)
        candidates = [Line(12000 + i * 15000, 13500 + i * 16000, f"Чиста {i}", label)
                      for i in range(7)]
        manual = Line(120000, 125000, "Ім’я", "Голос А")
        plain = Line(125000, 130000, "Без підпису")
        outside = Line(135000, 150000, "Поза записом", label)
        lines = [*overlap, short, *candidates, manual, plain, outside]
        self.assertEqual(voices.samples(lines, 140000), {label: candidates, "Голос А": [manual], "": [plain]})
        self.assertEqual(voices.samples(lines, 140000, search=True), {label: candidates[:1:-1]})
        long = Line(1000, 21000, "Довга репліка", label)
        self.assertEqual(voices.interval(long), (6000, 16000))
        self.assertEqual(voices.interval(candidates[0]), (12000, 13500))

    def test_apply_names_single_undo_redo_and_stale_revision(self):
        project = self.project()
        before = project.lines.copy()
        revision = project.revision
        names = {"Собеседник 1": "Голос А", "Собеседник 2": "Голос Б"}
        expected = [replace(line, speaker=names[line.speaker]) if line.speaker in names else line
                    for line in before]
        with self.assertRaises(ValueError):
            project.apply_voice_names(revision, {"Ручне ім’я": "Голос А"})
        with self.assertRaises(ValueError):
            project.apply_voice_names(revision, {"Собеседник 1": "Собеседник 2"})
        self.assertIsNone(project.apply_voice_names(revision, {}))
        self.assertEqual(project.apply_voice_names(revision, names), 0)
        self.assertEqual(project.revision, revision + 1)
        self.assertEqual(Project.open(project.path).lines, expected)
        self.assertEqual(len(project.history), 1)
        project.undo()
        self.assertEqual(Project.open(project.path).lines, before)
        project.redo()
        self.assertEqual(Project.open(project.path).lines, expected)
        with self.assertRaises(ValueError):
            project.apply_voice_names(revision, names)
        self.assertEqual(Project.open(project.path).lines, expected)


class VoiceWorkerTests(VoiceTestCase):
    def test_analyze_voices_requires_local_runtime_ffmpeg_model_and_runs_offline_cpu(self):
        request = dict(media=str(self.video), groups=[[(0, 2000)]], search=True)
        with patch.object(tr, "PYTHON", self.root / "missing-python"), \
             patch.object(host, "executable", return_value=True) as ffmpeg, \
             patch.object(tr, "cached_model", return_value=(None, 1)) as cache, \
             patch.object(tr, "run_worker") as worker:
            with self.assertRaisesRegex(SystemExit, "среду распознавания"):
                tr.analyze_voices(request)
            with patch.object(tr, "PYTHON", Path(sys.executable)):
                ffmpeg.return_value = False
                with self.assertRaisesRegex(SystemExit, "FFmpeg"):
                    tr.analyze_voices(request)
                ffmpeg.return_value = True
                with self.assertRaisesRegex(SystemExit, "WeSpeaker"):
                    tr.analyze_voices(request)
                worker.assert_not_called()
                cache.return_value = self.hub, 0
                with patch.object(tr, "THREADS", 8):
                    tr.analyze_voices(request)
                worker.assert_called_once_with("voice_profiles",
                                               dict(**request, model=self.hub, device="cpu", threads=2), 2)
        with patch.object(tr.subprocess, "run") as run:
            tr.run_worker("voice_profiles", dict(device="cpu"), 2)
            self.assertEqual(run.call_args.kwargs["env"]["HF_HUB_OFFLINE"], "1")
            self.assertEqual(run.call_args.kwargs["env"]["OMP_NUM_THREADS"], "2")

    def test_worker_rejects_silence_inconsistent_samples_and_missing_audio(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("Для обчислення голосових векторів потрібен numpy")
        speech = np.tile(np.array([-500, 500], dtype="<i2"), 16000).tobytes()
        silence = bytes(len(speech))
        groups = [[(0, 2000), (3000, 5000)], [(6000, 8000), (9000, 11000)], [(12000, 14000)]]
        request = dict(media=str(self.video), groups=groups, search=True)
        for search, expected in ((True, [vector(0), None, None]), (False, [None, None, None])):
            with self.subTest(search=search), patch.object(tr, "speaker_session"), \
                 patch.object(tr.subprocess, "check_output", side_effect=[silence, speech, speech, speech, silence]) as decode, \
                 patch.object(tr, "embedding", side_effect=[np.array(vector(0)), np.array(vector(0)), np.array(vector(1))]), \
                 patch.object(tr, "notify") as notify:
                tr.voice_profiles(dict(request, search=search))
                notify.assert_called_with("voice_vectors", vectors=expected,
                                          examples=[1, None, None] if search else [None, None, None])
                self.assertEqual(decode.call_count, 5)
                command = decode.call_args_list[0].args[0]
                self.assertEqual(command[command.index("-protocol_whitelist") + 1], "file")
                self.assertEqual(command[command.index("-ar") + 1], "16000")
                self.assertEqual(command[-1], "-")
        # Два узгоджені фрагменти дають один нормалізований профіль.
        with patch.object(tr, "speaker_session"), patch.object(tr.subprocess, "check_output", return_value=speech), \
             patch.object(tr, "embedding", return_value=np.array(vector(0))), patch.object(tr, "notify") as notify:
            tr.voice_profiles(dict(request, groups=[groups[0]], search=False))
            notify.assert_called_with("voice_vectors", vectors=[vector(0)], examples=[0])
        with patch.object(tr, "speaker_session"), \
             patch.object(tr.subprocess, "check_output", side_effect=subprocess.CalledProcessError(1, "ffmpeg")):
            with self.assertRaisesRegex(SystemExit, "прочитать звук"):
                tr.voice_profiles(dict(request, groups=[groups[0]]))
            with self.assertRaisesRegex(SystemExit, "границы"):
                tr.voice_profiles(dict(request, groups=[[(0, 1499)]]))

    def test_voice_job_protocol_requires_complete_response(self):
        job = VoiceJob.__new__(VoiceJob)
        job.request = dict(task="voice_profiles", media=str(self.video), groups=[[(0, 2000), (3000, 5000)]],
                           search=True)
        job.process = Mock()
        job.vectors = job.examples = job.error = None
        job.reply = Mock()
        job.process.poll.return_value = None
        job.events = Mock(return_value=iter([dict(event="ready"), dict(event="part", index=1, total=1),
                                            dict(event="voice_vectors", vectors=[vector(0)], examples=[1])]))
        self.assertIsNone(job.poll())
        job.reply.assert_called_once_with(job.request)
        self.assertIn("1 из 1", job.status)
        job.process.poll.return_value = 0
        job.events.return_value = iter(())
        self.assertEqual(job.poll(), [vector(0)])
        self.assertEqual(job.examples, [1])
        for examples in (None, [], [-1], [2], [True], [None]):
            with self.subTest(examples=examples):
                event = dict(event="voice_vectors", vectors=[vector(0)])
                if examples is not None:
                    event["examples"] = examples
                job.events.return_value = iter([event])
                with self.assertRaises(ValueError):
                    job.poll()
        job.events.return_value = iter([dict(event="voice_vectors", vectors=[None], examples=[None])])
        self.assertEqual(job.poll(), [None])
        self.assertEqual(job.examples, [None])
        job.events.return_value = iter(())
        job.vectors = []
        with self.assertRaises(ValueError):
            job.poll()
        job.events.return_value = iter([dict(event="error", message="WeSpeaker відсутній")])
        job.process.poll.return_value = 1
        with self.assertRaisesRegex(ValueError, "WeSpeaker відсутній"):
            job.poll()

    @unittest.skipIf(host.WINDOWS, "Тестовий Python — POSIX-скрипт")
    def test_voice_job_cancels_running_worker_and_cleans_temp(self):
        python = host.python_in(self.venv)
        python.parent.mkdir(parents=True)
        python.write_text(f"#!{sys.executable}\n"
                          "import os, tempfile, time\n"
                          "from pathlib import Path\n"
                          "Path(tempfile.gettempdir(), 'started').touch()\n"
                          "while True:\n    time.sleep(.1)\n", encoding="utf-8")
        python.chmod(0o700)
        cache = self.hub / ("models--" + tr.SPEAKER.replace("/", "--")) / "snapshots" / "fixture"
        cache.mkdir(parents=True)
        (cache / tr.ONNX).write_bytes(b"fixture")
        if not host.executable("ffmpeg"):
            self.skipTest("Потрібен FFmpeg")
        job = VoiceJob(self.video, [[(0, 2000)]], False)
        self.addCleanup(job.close)
        temp = Path(job.temp.name)
        deadline = time.monotonic() + 10
        while not (temp / "started").exists() and time.monotonic() < deadline:
            self.assertIsNone(job.poll())
            time.sleep(.01)
        self.assertTrue((temp / "started").exists())
        job.close()
        self.assertTrue(job.cancelled)
        self.assertIsNotNone(job.process.returncode)
        self.assertFalse(temp.exists())
        self.assertFalse(voices.Library().path.exists())


@unittest.skipUnless(test_gui.HAS_QT, "PySide6 не встановлено")
class VoiceDialogTests(VoiceTestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication

        cls.env = patch.dict(os.environ, {"QT_QPA_PLATFORM": "offscreen"})
        cls.env.start()
        cls.addClassCleanup(cls.env.stop)
        cls.app = QApplication.instance() or QApplication([])

    def editor(self, project=None):
        import editor_gui

        player = patch.object(editor_gui, "QMediaPlayer", None)
        player.start()
        self.addCleanup(player.stop)
        waveform = patch.object(editor_gui.MediaTask, "waveform", return_value=bytearray())
        waveform.start()
        self.addCleanup(waveform.stop)
        editor = editor_gui.Editor()
        self.addCleanup(editor.deleteLater)
        self.addCleanup(editor.poller.stop)
        self.addCleanup(editor.executor.shutdown)
        if project:
            editor.load(project)
        return editor

    def dialog(self, editor):
        from editor_gui import VoiceDialog

        dialog = VoiceDialog(editor)
        self.addCleanup(dialog.deleteLater)
        self.addCleanup(dialog.reject)
        return dialog

    def test_enroll_from_old_plain_txt_and_manage_profiles_without_project(self):
        import editor_gui
        from PySide6.QtCore import Qt

        project = self.project(plain=True)
        before = project.lines.copy()
        source = project.transcript.read_bytes()
        editor = self.editor(project)
        dialog = self.dialog(editor)
        self.assertEqual(dialog.speakers.currentText(), "Без подписи")
        self.assertEqual(dialog.samples.count(), 2)
        self.assertEqual(dialog.samples.item(0).checkState(), Qt.Checked)
        dialog.samples.item(1).setCheckState(Qt.Checked)
        with patch.object(editor_gui.QInputDialog, "getText", return_value=("Голос А", False)), \
             patch.object(editor_gui, "VoiceJob") as worker:
            dialog.add_btn.click()
            worker.assert_not_called()
        with patch.object(editor_gui.QInputDialog, "getText", return_value=("Голос А", True)), \
             patch.object(editor_gui, "VoiceJob") as worker:
            worker.return_value.status = "Запуск WeSpeaker…"
            worker.return_value.poll.return_value = [vector(0)]
            worker.return_value.examples = [0]
            dialog.add_btn.click()
            worker.assert_called_once_with(project.media, [[(0, 2000), (3000, 5000)]], False)
            dialog.poll()
            worker.return_value.close.assert_called_once()
        self.assertEqual(Project.open(project.path).lines, before)
        self.assertEqual(project.transcript.read_bytes(), source)
        self.assertEqual([p.name for p in voices.Library().profiles()], ["Голос А"])
        dialog.find_btn.click()
        self.assertIn("Нет подходящих реплик", dialog.status.text())
        dialog.reject()
        editor.project = None
        manager = self.dialog(editor)
        with patch.object(editor_gui.QInputDialog, "getText", return_value=("Голос В", True)):
            manager.rename_btn.click()
        self.assertEqual([p.name for p in voices.Library().profiles()], ["Голос В"])
        with patch.object(editor_gui, "message", return_value=False):
            manager.delete_btn.click()
        self.assertEqual([p.name for p in voices.Library().profiles()], ["Голос В"])
        with patch.object(editor_gui, "message", return_value=True):
            manager.delete_btn.click()
        self.assertEqual(voices.Library().profiles(), [])
        self.assertEqual(Project.open(project.path).lines, before)

    def test_search_reject_review_then_confirm_only_checked_and_undo(self):
        import editor_gui
        from PySide6.QtCore import Qt

        project = self.project(extra_sample=True)
        before = project.lines.copy()
        library = voices.Library()
        library.add("Голос А", vector(0))
        library.add("Голос Б", vector(1))
        editor = self.editor(project)
        for confirm in (False, True):
            dialog = self.dialog(editor)
            with patch.object(editor_gui, "VoiceJob") as worker:
                worker.return_value.status = "Запуск WeSpeaker…"
                worker.return_value.poll.return_value = [vector(0), vector(1)]
                worker.return_value.examples = [1, 0]
                dialog.find_btn.click()
                worker.assert_called_once_with(project.media, [[(0, 2000), (9000, 11000)], [(6000, 8000)]], True)
                dialog.poll()
            self.assertEqual(dialog.samples.count(), 2)
            self.assertEqual(dialog.checked(), [])
            # Перший фрагмент був непридатний. Прослуховується другий.
            self.assertEqual(dialog.fragment.line, before[3])
            self.assertIn(before[3].text, dialog.samples.item(0).text())
            player = Mock()
            with patch.object(editor_gui, "QMediaPlayer", return_value=player) as media, \
                 patch.object(editor_gui, "QAudioOutput"), patch.object(editor_gui, "delete_player"):
                player.playbackState.return_value = media.PausedState
                player.mediaStatus.return_value = media.LoadedMedia
                dialog.select_sample(0)
                self.assertTrue(dialog.listen.isEnabled())
                dialog.listen.click()
                dialog.media_status(media.LoadedMedia)
                player.setPosition.assert_called_once_with(before[3].start)
                player.play.assert_called_once()
                dialog.stop_listener()
            self.assertEqual(Project.open(project.path).lines, before)
            dialog.samples.item(0).setCheckState(Qt.Checked)
            if confirm:
                dialog.apply_btn.click()
            else:
                dialog.reject()
                self.assertEqual(Project.open(project.path).lines, before)
                self.assertFalse(project.history)
        expected = [replace(line, speaker="Голос А") if line.speaker == "Собеседник 1" else line
                    for line in before]
        self.assertEqual(Project.open(project.path).lines, expected)
        self.assertEqual(len(project.history), 1)
        editor.undo.click()
        self.assertEqual(Project.open(project.path).lines, before)

    def test_missing_media_model_and_cancel_leave_profiles_and_project_unchanged(self):
        import editor_gui

        project = self.project()
        before = project.lines.copy()
        library = voices.Library()
        library.add("Голос А", vector(0))
        editor = self.editor(project)
        dialog = self.dialog(editor)
        with patch.object(editor_gui, "VoiceJob") as worker:
            worker.return_value.status = "Запуск WeSpeaker…"
            worker.return_value.poll.side_effect = ValueError("Установите WeSpeaker")
            dialog.find_btn.click()
            dialog.poll()
            self.assertIn("WeSpeaker", dialog.status.text())
            self.assertTrue(dialog.controls.isEnabled())
            worker.return_value.close.assert_called_once()
            worker.reset_mock()
            worker.return_value.poll.side_effect = None
            worker.return_value.poll.return_value = None
            dialog.find_btn.click()
            self.assertTrue(dialog.timer.isActive())
            self.assertFalse(dialog.controls.isEnabled())
            dialog.close_btn.click()
            self.assertFalse(dialog.timer.isActive())
            worker.return_value.close.assert_called_once()
        self.video.unlink()
        dialog = self.dialog(editor)
        self.assertFalse(dialog.add_btn.isEnabled())
        self.assertFalse(dialog.find_btn.isEnabled())
        self.assertFalse(dialog.listen.isEnabled())
        self.assertTrue(dialog.delete_btn.isEnabled())
        self.assertEqual(Project.open(project.path).lines, before)
        self.assertEqual([p.name for p in library.profiles()], ["Голос А"])

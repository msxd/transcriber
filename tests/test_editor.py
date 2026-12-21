"""Локальні перевірки проєкту, міток часу та експорту редактора."""

from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, replace
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from threading import Event
import unittest
from unittest.mock import patch
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import transcribe as tr
import host
import separation
from editor import Fragment, Line, Project, Style, Word, cached_lines, milliseconds, read_txt, timestamp
from project_files import MediaImport
from subtitles import Cancelled, MediaTask, VoiceComparison, cues, render

HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


class EditorTestCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        env = patch.dict(os.environ, {"VIDEO_TRANSCRIBER_CACHE_DIR": str(self.root / "cache")})
        env.start()
        self.addCleanup(env.stop)
        terms = patch.object(tr, "TERMS", self.root / "terms.txt")
        terms.start()
        self.addCleanup(terms.stop)
        self.media = self.root / "Тестовий запис.wav"
        self.source = self.root / "Текст.named.speakers.txt"
        self.database = self.root / "Проєкт.sqlite"

    def wave_file(self, seconds):
        with wave.open(str(self.media), "wb") as output:
            output.setparams((1, 2, 1000, 0, "NONE", "not compressed"))
            output.writeframes(b"\x00\x00" * 1000 * seconds)

    def cache(self, parts, *, model="small", language="uk", hotwords=None):
        folder = tr.cache_dir(self.media, language, model, hotwords)
        folder.mkdir(parents=True, exist_ok=True)
        paths = []
        for start, words in parts.items():
            path = folder / f"{start:06}.json"
            path.write_text(json.dumps([asdict(tr.Word(*word)) for word in words]), encoding="utf-8")
            paths.append((start, path))
        return paths

    def project(self):
        self.media.touch()
        self.source.write_text("[00:00:00.100 – 00:00:01.200] А: Один два три\n"
                               "[00:00:01.500 – 00:00:02.000] Б: Відповідь\n", encoding="utf-8")
        self.cache({0: [(0.1, 0.4, "Один", 0), (0.5, 0.8, " два", 0), (0.9, 1.2, " три", 0),
                        (1.5, 2.0, "Відповідь", 1)]})
        with patch("editor.duration", return_value=3000):
            return Project.create(self.database, self.media, self.source)


class ProjectTests(EditorTestCase):
    def test_numbered_speaker_survives_language_change_and_rename(self):
        self.media.touch()
        original = ("[00:00:00.100 – 00:00:01.200] Speaker 1: Speaker 1: текст\n"
                    "[00:00:01.500 – 00:00:02.000] Speaker 1A: Відповідь\n")
        self.source.write_text(original, encoding="utf-8")
        with patch.object(tr.i18n, "_language", "en"), patch("editor.duration", return_value=3000):
            project = Project.create(self.database, self.media, self.source)
            self.assertEqual([line.speaker for line in project.lines], ["Speaker 1", "Speaker 1A"])
            with closing(sqlite3.connect(self.database)) as db:
                self.assertEqual(db.execute("SELECT speaker FROM lines ORDER BY id").fetchall(),
                                 [("Собеседник 1",), ("Speaker 1A",)])
            for code, label in (("ru", "Собеседник 1"), ("uk", "Співрозмовник 1")):
                tr.i18n.activate(code)
                expected = original.replace("Speaker 1:", label + ":", 1)
                self.assertEqual(render(project.lines, project.style, "txt"), expected)
                project = Project.open(self.database)
                self.assertEqual([line.speaker for line in project.lines], [label, "Speaker 1A"])
            project.rename_speakers({"Speaker 1": "Олена"})
            tr.i18n.activate("en")
            self.assertEqual([line.speaker for line in Project.open(self.database).lines], ["Олена", "Speaker 1A"])
            self.assertEqual(self.source.read_text(encoding="utf-8"), original)

    def test_whisper_probability_cache_confirmation_and_edit_history(self):
        from types import SimpleNamespace

        self.media.touch()
        self.source.write_text("[00:00:00.000 – 00:00:02.000] А: Один два три чотири\n", encoding="utf-8")
        words = [SimpleNamespace(start=i/2, end=(i+1)/2, word=token, probability=p)
                 for i, (token, p) in enumerate(zip(("Один", " два", " три", " чотири"), (0, .69, .7, None)))]
        del words[-1].probability
        rows = [asdict(w) for w in tr.segment_words([SimpleNamespace(words=words)], 0)]
        self.assertIsNone(rows[-1].pop("probability"))
        folder = tr.cache_dir(self.media, "uk")
        folder.mkdir(parents=True)
        (folder / "000000.json").write_text(json.dumps(rows), encoding="utf-8")
        with patch("editor.duration", return_value=2000):
            project = Project.create(self.database, self.media, self.source)
        project = Project.open(self.database)
        first, second, third, unknown = project.lines[0].words
        self.assertEqual([w.probability for w in project.lines[0].words], [0, .69, .7, None])
        self.assertEqual(project.doubtful_words(0), [])
        self.assertEqual(project.doubtful_words(70), [(0, first), (0, second)])
        self.assertEqual(project.doubtful_words(71)[-1], (0, third))
        with self.assertRaises(ValueError):
            project.confirm_word(0, unknown)
        project.confirm_word(0, second)
        self.assertEqual(Project.open(self.database).doubtful_words(70), [(0, first)])
        project.edit(0, text="Перше два три чотири")
        self.assertEqual(project.doubtful_words(70), [])
        self.assertEqual(project.lines[0].words[0], replace(second, first=6, last=9, confirmed=True))
        with self.assertRaises(ValueError):
            project.confirm_word(0, first)
        project.undo()
        project.undo()
        self.assertEqual(Project.open(self.database).doubtful_words(70), [(0, first), (0, second)])

    def test_legacy_project_and_invalid_probabilities_are_unscored(self):
        project = self.project()
        with sqlite3.connect(self.database) as db:
            for key, raw in db.execute("SELECT id, words FROM lines").fetchall():
                words = json.loads(raw)
                for word in words:
                    del word["probability"], word["confirmed"]
                db.execute("UPDATE lines SET words=? WHERE id=?", (json.dumps(words), key))
        db.close()
        reopened = Project.open(self.database)
        self.assertEqual(reopened.lines, project.lines)
        self.assertEqual(reopened.doubtful_words(100), [])
        for value in (-1, 1.1, False, "0", float("nan")):
            self.assertIsNone(Word(0, 1, 0, 1, value).probability)

    def test_cached_words_match_old_and_new_question_endings(self):
        self.media.touch()
        self.cache({0: [(0, 0.4, "Где", 0), (0.5, 1, " дом", 0)]}, language="ru")
        for mark in (".", "?"):
            line = Line(0, 1000, "Где дом" + mark)
            self.assertEqual(cached_lines(self.media, [line], 1000)[0].words,
                             (Word(0, 3, 0, 400), Word(4, 7, 500, 1000)))

    def test_fragment_selection_undo_and_stale_proposal(self):
        project = self.project()
        original = project.lines.copy()
        line = original[0]
        fragment = Fragment.select(line, 6, 7)
        self.assertEqual(fragment, Fragment(line, 5, 8, 500, 800))
        partial = replace(line, words=line.words[:1])
        self.assertEqual(Fragment.select(partial, 0, 8), Fragment.select(partial))
        proposal = fragment.proposal([tr.Word(.1, .4, "Один", 0), tr.Word(.45, .85, " десять", 0),
                                      tr.Word(.9, 1.2, " три", 0)], "uk")
        self.assertEqual(proposal, Line(100, 1200, "Один десять три", "А",
                                        (line.words[0], Word(5, 11, 500, 800), Word(12, 15, 900, 1200))))
        revision = project.revision
        project.apply_fragment(0, revision, fragment, proposal)
        self.assertEqual(Project.open(self.database).lines, [proposal, original[1]])
        project.undo()
        self.assertEqual(Project.open(self.database).lines, original)
        with self.assertRaises(ValueError):
            project.apply_fragment(0, revision, fragment, proposal)
        other = Project.open(self.database)
        other.edit(1, text="Зміна")
        with self.assertRaises(ValueError):
            project.apply_fragment(0, project.revision, fragment, proposal)
        self.assertEqual(project.lines, original)
        self.assertEqual(Project.open(self.database).lines, other.lines)

    def test_partial_recognition_preserves_context_and_overlapping_segments_atomically(self):
        project = self.project()
        original = project.lines.copy()
        fragment = Fragment.select(original[0], 5, 8)
        _, parts = fragment.recognition([tr.Word(.1, .4, "Один", 0),
                                         tr.Word(.51, .72, " Так", 1),
                                         tr.Word(.63, .79, " Ні", 2),
                                         tr.Word(.9, 1.2, " три", 3)], "uk")
        a = Line(510, 720, "Так", "А", (Word(0, 3, 510, 720),))
        b = Line(630, 790, "Ні", "Б", (Word(0, 2, 630, 790),))
        self.assertEqual(parts, (a, replace(b, speaker="А")))
        for invalid in ((), parts, (replace(a, start=499),)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                project.apply_fragment(0, 0, fragment, invalid)
        self.assertEqual(project.apply_fragment(0, 0, fragment, (b, a)), 1)
        expected = [Line(100, 500, "Один", "А", (original[0].words[0],)), a, b,
                    Line(800, 1200, "три", "А", (Word(0, 3, 900, 1200),)), original[1]]
        self.assertEqual(Project.open(self.database).lines, expected)
        project.undo()
        self.assertEqual(Project.open(self.database).lines, original)
        project.redo()
        self.assertEqual(Project.open(self.database).lines, expected)

    def test_last_word_replacement_uses_question_prefix(self):
        line = Line(0, 1000, "Где дом?", words=(Word(0, 3, 0, 400), Word(4, 7, 500, 1000)))
        fragment = Fragment.select(line, 4, 7)
        proposal = fragment.proposal([tr.Word(.5, 1, "ключ", 0)], "ru")
        self.assertEqual(proposal.text, "Где ключ?")
        self.assertEqual(proposal.words, (line.words[0], Word(4, 8, 500, 1000)))

    def test_fragment_keeps_first_word_after_silence(self):
        fragment = Fragment.select(Line(1500, 2400, "Текст"))
        proposal = fragment.proposal([tr.Word(1, 1.7, "Так", 0), tr.Word(2.4, 2.8, " ні", 1)], "uk")
        self.assertEqual(proposal, Line(1500, 2400, "Так", words=(Word(0, 3, 1500, 1700),)))
        with self.assertRaises(ValueError):
            fragment.proposal([tr.Word(1, 1.3, "Контекст", 0)], "uk")

    def test_manual_range_inserts_in_pauses_and_at_recording_edges(self):
        project = self.project()
        original = project.lines.copy()
        for start, end, index in ((0, 100, 0), (1200, 1500, 1), (2000, 3000, 2)):
            with self.subTest(start=start, end=end):
                fragment = project.time_range(start, end)
                self.assertEqual(fragment.targets, ())
                self.assertEqual((fragment.audio_start, fragment.audio_end), (start, end))
                _, parts = fragment.recognition([tr.Word(start / 1000, end / 1000, "Так", 0)], "uk")
                part = replace(parts[0], speaker="Новий")
                expected = original[:index] + [part] + original[index:]
                self.assertEqual(project.apply_range(fragment, (part,), set()), index)
                self.assertEqual(Project.open(self.database).lines, expected)
                self.assertEqual(len(project.history), 1)
                project.undo()
                self.assertEqual(Project.open(self.database).lines, original)
                project.redo()
                self.assertEqual(Project.open(self.database).lines, expected)
                project.undo()
                self.assertEqual(project.lines, original)
        for start, end in ((None, 1), (0, None), (-1, 100), (100, 100), (200, 100), (0, 3001)):
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                project.time_range(start, end)

    def test_manual_range_replaces_whole_crossing_words_and_preserves_metadata(self):
        project = self.project()
        left = Line(100, 1200, "Один, два три!", "А", (
            Word(0, 4, 100, 400, .25, True), Word(6, 9, 500, 800, .4),
            Word(10, 13, 900, 1200, .8)))
        right = Line(1500, 2600, "Так, ні", "Б", (
            Word(0, 3, 1500, 1900, .6), Word(5, 7, 2000, 2600, .15, True)))
        project.add_version([left, right], "Точні мітки")
        original = project.lines.copy()
        fragment = project.time_range(550, 1600)
        self.assertEqual([target.removed for target in fragment.targets], ["два три!", "Так,"])
        self.assertFalse(any(target.needs_confirmation for target in fragment.targets))
        _, parts = fragment.recognition([tr.Word(.55, .8, "Новий", 0, .6),
                                         tr.Word(1, 1.6, " текст", 1, .7)], "uk")
        a, b = (replace(part, speaker=speaker) for part, speaker in zip(parts, ("А", "Б")))
        expected = [
            Line(100, 550, "Один,", "А", (left.words[0],)),
            a, b, Line(1600, 2600, "ні", "Б", (replace(right.words[1], first=0, last=2),))]
        self.assertEqual(project.apply_range(fragment, (b, a), {0, 1}), 1)
        self.assertEqual(Project.open(self.database).lines, expected)
        self.assertEqual(len(project.history), 1)
        project.undo()
        self.assertEqual(Project.open(self.database).lines, original)
        project.redo()
        self.assertEqual(Project.open(self.database).lines, expected)

    def test_manual_range_inserts_between_timed_words_inside_a_line(self):
        project = self.project()
        original = project.lines.copy()
        fragment = project.time_range(400, 500)
        target, = fragment.targets
        self.assertEqual(target.removed, "")
        self.assertFalse(target.needs_confirmation)
        part = Line(400, 500, "і", "А")
        project.apply_range(fragment, (part,), {0})
        expected = [
            Line(100, 400, "Один", "А", original[0].words[:1]), part,
            Line(500, 1200, "два три", "А", (Word(0, 3, 500, 800), Word(4, 7, 900, 1200))),
            original[1]]
        self.assertEqual(Project.open(self.database).lines, expected)
        project.undo()
        self.assertEqual(Project.open(self.database).lines, original)

    def test_manual_range_keeps_unselected_overlaps_and_nested_lines(self):
        project = self.project()
        long_line = Line(100, 2800, "перший другий третій", "А", (
            Word(0, 6, 100, 400), Word(7, 13, 1100, 1700), Word(14, 20, 2200, 2800)))
        outside = Line(450, 700, "До", "В")
        other = Line(1000, 1800, "Інший голос", "Б")
        after = Line(2100, 2500, "Після", "Б")
        project.add_version([long_line, outside, other, after], "Перекриття")
        original = project.lines.copy()
        fragment = project.time_range(1000, 2000)
        self.assertEqual([t.index for t in fragment.targets], [0, 2])
        part = Line(1100, 1700, "Заміна", "А")
        for selected, indices in (((), {0}), ((part,), set()), ((part,), {1}),
                                  ((replace(part, speaker="Б"),), {0}),
                                  ((part, replace(part, text="Дубль")), {0}),
                                  ((replace(part, start=999),), {0})):
            with self.subTest(selected=selected, indices=indices), self.assertRaises(ValueError):
                project.apply_range(fragment, selected, indices)
            self.assertEqual(Project.open(self.database).lines, original)
            self.assertFalse(project.history)
        self.assertEqual(project.apply_range(fragment, (part,), {0}), 3)
        expected = [Line(100, 1000, "перший", "А", long_line.words[:1]),
                    outside, other, part,
                    Line(2000, 2800, "третій", "А", (Word(0, 6, 2200, 2800),)), after]
        self.assertEqual(Project.open(self.database).lines, expected)
        project.undo()
        self.assertEqual(Project.open(self.database).lines, original)

    def test_manual_range_preserves_order_of_equal_starts(self):
        project = self.project()
        a, b, c = Line(0, 900, "A", "A"), Line(0, 400, "B", "B"), Line(0, 900, "C", "C")
        project.add_version([a, b, c], "Перекриття")
        part = Line(500, 700, "X", "A")
        project.apply_range(project.time_range(500, 700), (part,), {0}, confirmed=True)
        self.assertEqual(Project.open(self.database).lines, [b, c, part])

    def test_manual_range_confirms_whole_lines_with_unreliable_words(self):
        project = self.project()
        original = project.lines[0]
        unreliable = ((), original.words[:1],
                      (*original.words[:1], replace(original.words[1], start=300), original.words[2]))
        part = Line(500, 700, "Заміна", "А")
        for words in unreliable:
            with self.subTest(words=words):
                line = replace(original, words=words)
                project.add_version([line, project.lines[-1]], "Неточні мітки")
                before = project.lines.copy()
                fragment = project.time_range(450, 750)
                self.assertTrue(fragment.targets[0].needs_confirmation)
                self.assertFalse(project.time_range(100, 1200).targets[0].needs_confirmation)
                with self.assertRaises(ValueError):
                    project.apply_range(fragment, (part,), {0})
                self.assertEqual(Project.open(self.database).lines, before)
                self.assertFalse(project.history)
                project.apply_range(fragment, (part,), {0}, confirmed=True)
                self.assertEqual(Project.open(self.database).lines, [part, before[1]])
                project.undo()
                self.assertEqual(Project.open(self.database).lines, before)

    def test_manual_range_rejects_stale_revision_version_and_external_save(self):
        project = self.project()
        fragment = project.time_range(2000, 2500)
        part = Line(2100, 2400, "Вставка")
        original = project.lines.copy()
        project.add_version(original, "Друга версія")
        with self.assertRaises(ValueError):
            project.apply_range(fragment, (part,), set())
        self.assertEqual(Project.open(self.database).lines, original)
        project.switch_version(1)
        fragment = project.time_range(2000, 2500)
        project.edit(0, speaker="Ім'я")
        with self.assertRaises(ValueError):
            project.apply_range(fragment, (part,), set())
        fragment = project.time_range(2000, 2500)
        external = Project.open(self.database)
        external.edit(1, text="Інша правка")
        before = project.lines.copy()
        with self.assertRaises(ValueError):
            project.apply_range(fragment, (part,), set())
        self.assertEqual(project.lines, before)
        self.assertEqual(Project.open(self.database).lines, external.lines)

    @unittest.skipUnless(HAS_FFMPEG, "Потрібен FFmpeg")
    def test_manual_range_worker_extracts_exact_audio_without_context(self):
        project = self.project()
        self.wave_file(3)
        original = project.lines.copy()
        for fragment, expected_left, expected_frames in (
                (project.time_range(2100, 3000), 2.1, 14400),
                (Fragment.select(original[0], 5, 8), 0, 20800)):
            with self.subTest(fragment=fragment):
                task = MediaTask()
                run = task._run
                jobs = []

                def worker(command, env, **kwargs):
                    if kwargs.get("job") is None:
                        return run(command, env, **kwargs)
                    job = kwargs["job"]
                    jobs.append(job)
                    self.assertEqual(env["HF_HUB_OFFLINE"], "1")
                    self.assertEqual(job["left"], expected_left)
                    with wave.open(job["wav"], "rb") as audio:
                        self.assertEqual(audio.getframerate(), 16000)
                        self.assertEqual(audio.getnframes(), expected_frames)
                    return json.dumps([asdict(tr.Word(fragment.start / 1000, fragment.end / 1000,
                                                      "Тест", 0))])

                with patch.object(tr, "PYTHON", Path(sys.executable)), \
                        patch.object(tr, "cached_model", return_value=(self.root, {})), \
                        patch.object(task, "_run", side_effect=worker):
                    self.assertIn("Тест", task.recognize(self.media, fragment, "small", "uk").text)
                self.assertFalse(Path(jobs[0]["wav"]).exists())
                self.assertEqual(Project.open(self.database).lines, original)

    def test_manual_range_worker_error_empty_and_cancellation_preserve_project(self):
        project = self.project()
        original = project.lines.copy()
        fragment = project.time_range(2000, 3000)
        for response in (ValueError("fixture failure"), "[]", "cancel"):
            with self.subTest(response=response):
                task = MediaTask()
                jobs = []

                def worker(command, env, *, job):
                    jobs.append(job)
                    if isinstance(response, Exception):
                        raise response
                    if response == "cancel":
                        task.cancel()
                        task.check()
                    return response

                with patch.object(tr, "PYTHON", Path(sys.executable)), \
                        patch.object(tr, "cached_model", return_value=(self.root, {})), \
                        patch.object(task, "run"), patch.object(task, "_run", side_effect=worker), \
                        self.assertRaises(Cancelled if response == "cancel" else ValueError):
                    task.recognize(self.media, fragment, "small", "uk")
                self.assertFalse(Path(jobs[0]["wav"]).parent.exists())
                self.assertEqual(Project.open(self.database).lines, original)
                self.assertEqual(project.revision, fragment.revision)
                self.assertFalse(project.history)

    def test_fragment_worker_offline_missing_model_and_cancellation(self):
        fragment = Fragment.select(Line(1500, 2400, "Текст"))
        task = MediaTask()
        args = self.media, fragment, "small", "uk"
        with patch.object(tr, "PYTHON", Path(sys.executable)), patch.object(tr, "cached_model") as cache, \
                patch.object(task, "run") as decode, patch.object(task, "_run") as worker:
            cache.return_value = None, 123
            with self.assertRaises(ValueError):
                task.recognize(*args)
            decode.assert_not_called()
            cache.return_value = self.root, 0
            worker.return_value = json.dumps([asdict(tr.Word(1.6, 2, "Так", 0))])
            self.assertEqual(task.recognize(*args).text, "Так")
            self.assertEqual(worker.call_args.args[1]["HF_HUB_OFFLINE"], "1")
            job = worker.call_args.kwargs["job"]
            self.assertEqual(job["left"], 1)
            self.assertFalse(Path(job["wav"]).parent.exists())
            task.cancel()
            with self.assertRaises(Cancelled):
                task.recognize(*args)
            decode.assert_called_once()
            worker.assert_called_once()

    def test_fragment_device_retry_only_after_cuda_failure(self):
        fragment = Fragment.select(Line(1500, 2400, "Текст"))
        for requested, first_marker, fail, cancel, expected, retries in (
                ("auto", "cpu", False, False, "CPU", 1),
                ("cuda", "cuda", False, False, "CUDA", 1),
                ("auto", "cuda", True, False, "повтор на CPU", 2),
                ("cuda", "cuda", True, True, Cancelled, 1),
                ("cuda", None, True, False, ValueError, 1),
                ("cpu", "cpu", True, False, ValueError, 1)):
            with self.subTest(requested=requested, marker=first_marker, fail=fail, cancel=cancel):
                task = MediaTask()
                jobs = []
                output = json.dumps([asdict(tr.Word(1.6, 2, "Так", 0))])

                def worker(command, env, *, job):
                    self.assertEqual(env["HF_HUB_OFFLINE"], "1")
                    self.assertEqual(job["model"], "large-v3")
                    jobs.append(job)
                    marker = Path(job["wav"]).with_suffix(".device")
                    if len(jobs) == 1:
                        if first_marker:
                            marker.write_text(first_marker, encoding="ascii")
                        if cancel:
                            task.cancel()
                        if fail:
                            raise ValueError("fixture failure")
                    else:
                        marker.write_text("cpu", encoding="ascii")
                    return output

                with patch.object(tr, "PYTHON", Path(sys.executable)), \
                     patch.object(tr, "cached_model", return_value=(self.root, {})), \
                     patch.object(task, "run") as decode, patch.object(task, "_run", side_effect=worker):
                    if isinstance(expected, str):
                        result = task.recognize(self.media, fragment, "large-v3", "uk", device=requested)
                        self.assertEqual(result.text, "Так")
                        self.assertIn(expected, task.device_info)
                    else:
                        with self.assertRaises(expected):
                            task.recognize(self.media, fragment, "large-v3", "uk", device=requested)
                decode.assert_called_once()
                self.assertEqual([job["device"] for job in jobs], [requested] + ["cpu"] * (retries - 1))
                self.assertFalse(Path(jobs[0]["wav"]).parent.exists())

    def test_fragment_separation_proposals_are_offline_and_cleanup_on_cancel(self):
        project = self.project()
        original = project.lines.copy()
        initial_revision = project.revision
        fragment = Fragment.select(original[0], 5, 8)
        task = MediaTask()
        args = self.media, fragment, "small", "uk"
        temporary_dirs = []
        audio = (b"original", b"first voice", b"second voice")
        words = [[asdict(tr.Word(.5, .8, word, 0)),
                  asdict(tr.Word(.9, 1.2, "Контекст", 0))]
                 for word in ("Разом", "десять")] + [[]]

        def recognize_worker(command, env, *, job):
            self.assertEqual(env["HF_HUB_OFFLINE"], "1")
            self.assertEqual(job["left"], 0)
            self.assertEqual(job["separator"], str(separation.model_path(tr.HUB).resolve()))
            wav = Path(job["wav"])
            temporary_dirs.append(wav.parent)
            for path, data in zip(separation.tracks(wav), audio):
                path.write_bytes(data)
            return json.dumps(dict(tracks=words, uncertain=True))

        with patch.object(tr, "PYTHON", Path(sys.executable)), \
             patch.object(tr, "cached_model", return_value=(self.root, {})), \
             patch.object(separation, "available", return_value=False) as ready, \
             patch.object(task, "run") as decode, \
             patch.object(task, "_run", side_effect=recognize_worker) as worker:
            with self.assertRaisesRegex(ValueError, "MossFormer2"):
                task.recognize(*args, separate=True)
            decode.assert_not_called()
            worker.assert_not_called()
            ready.return_value = True
            comparison = task.recognize(*args, separate=True)
            self.assertIsInstance(comparison, VoiceComparison)
            self.assertEqual(comparison.audio, audio)
            self.assertTrue(comparison.uncertain)
            self.assertEqual([line.text if line else None for line in comparison.proposals],
                             ["Один Разом три", "Один десять три", None])
            self.assertEqual(Project.open(self.database).lines, original)
            self.assertEqual(project.revision, initial_revision)
            self.assertFalse(temporary_dirs[0].exists())

            def cancel_worker(*args, **kwargs):
                recognize_worker(*args, **kwargs)
                task.cancel()
                return json.dumps(dict(tracks=words, uncertain=False))

            worker.side_effect = cancel_worker
            with self.assertRaises(Cancelled):
                task.recognize(*args, separate=True)
            self.assertFalse(temporary_dirs[-1].exists())
            self.assertEqual(Project.open(self.database).lines, original)

        proposal = comparison.proposals[1]
        project.apply_fragment(0, initial_revision, fragment, proposal)
        self.assertEqual(Project.open(self.database).lines, [proposal, original[1]])
        self.assertEqual(proposal.speaker, original[0].speaker)
        project.undo()
        self.assertEqual(Project.open(self.database).lines, original)

    def test_import_legacy_txt_and_protect_existing_projects(self):
        self.media.touch()
        source = self.root / "old.txt"
        raw = "\ufeff[00:10:00.123 – 00:10:01.456] Слово: текст\r\n\r\n"
        source.write_bytes(raw.encode("utf-8"))
        with patch("editor.duration", return_value=602000):
            project = Project.create(self.database, self.media, source)
        self.assertEqual(project.lines, [Line(600123, 601456, "Слово: текст")])
        self.assertEqual(project.media, self.media)
        self.assertEqual(project.transcript, source)
        if not host.WINDOWS:
            self.assertEqual(project.path.stat().st_mode & 0o777, 0o600)
        before = self.database.read_bytes()
        for path in (self.database, source):
            with self.subTest(path=path), self.assertRaises(FileExistsError):
                Project.create(path, self.media, source)
        self.assertEqual(source.read_bytes(), raw.encode("utf-8"))
        self.assertEqual(self.database.read_bytes(), before)
        source.unlink()
        self.assertEqual(Project.open(self.database).lines, project.lines)
        self.assertEqual(milliseconds("12:34:56.789"), 45296789)
        for invalid in ("0:10:00.123", "00:60:00.000", "00:00:00.00", "-00:00:00.100"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                milliseconds(invalid)

    def test_import_rejects_malformed_or_unsorted_txt_without_creating_project(self):
        self.media.touch()
        for text in ("", "Рядок без часу", "[00:00:00.100 – 00:00:00.000] А: Зворотний час",
                     "[00:00:00.000 – 00:00:00.100] Без голосу",
                     "[00:00:01.000 – 00:00:02.000] А: Пізніше\n"
                     "[00:00:00.000 – 00:00:01.000] Б: Раніше"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.source.write_text(text, encoding="utf-8")
                Project.create(self.database, self.media, self.source)
            self.assertFalse(self.database.exists())

    def test_autosave_reopen_history_and_word_metadata(self):
        project = self.project()
        original = project.lines.copy()
        original_source = self.source.read_bytes()
        self.assertEqual(original[0].words, (Word(0, 4, 100, 400), Word(5, 8, 500, 800), Word(9, 12, 900, 1200)))
        project.assign(0, 5, 8, "В")
        self.assertEqual(project.lines, [Line(100, 500, "Один", "А", (Word(0, 4, 100, 400),)),
                                         Line(500, 900, "два", "В", (Word(0, 3, 500, 800),)),
                                         Line(900, 1200, "три", "А", (Word(0, 3, 900, 1200),)), original[1]])
        assigned = project.lines.copy()
        self.assertEqual(Project.open(self.database).lines, assigned)
        project.undo()
        self.assertEqual(project.lines, original)
        project.redo()
        self.assertEqual(project.lines, assigned)
        project.merge(0)
        self.assertEqual(project.lines[0].words, original[0].words[:2])
        project.split(0, 4)
        self.assertEqual(project.lines[0].text, "Один")
        self.assertEqual(project.lines[1].words, (Word(0, 3, 500, 800),))
        project.edit(1, speaker="Новий голос")
        self.assertEqual(project.lines[1].words, (Word(0, 3, 500, 800),))
        project.edit(1, start=550)
        self.assertEqual(project.lines[1].words, ())
        project.edit(0, text="Виправлено")
        style = Style(size=48, color="#123456", background=True, position=8, highlight=False)
        project.set_style(style)
        reopened = Project.open(self.database)
        self.assertEqual(reopened.lines, project.lines)
        self.assertEqual(reopened.style, style)
        self.assertEqual(reopened.revision, project.revision)
        self.assertEqual(reopened.history, [])
        self.assertEqual(self.source.read_bytes(), original_source)
        project.undo()
        self.assertEqual(Project.open(self.database).style, Style())
        project.edit(0, text="Інше виправлення")
        self.assertIsNone(project.redo())
        self.assertEqual(Project.open(self.database).lines[0].text, "Інше виправлення")

    def test_invalid_edit_and_stale_revision_preserve_persistent_data(self):
        project = self.project()
        original = project.lines.copy()
        for changes in ({"text": " "}, {"speaker": "A:B"}, {"start": 1200}, {"end": 1600, "speaker": "Б"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                project.edit(0, **changes)
        with self.assertRaises(ValueError):
            project.edit(1, end=3001)
        self.assertEqual(project.lines, original)
        self.assertEqual(Project.open(self.database).lines, original)
        self.assertEqual(project.revision, 0)
        stale = Project.open(self.database)
        project.edit(0, text="Нова редакція")
        with self.assertRaisesRegex(ValueError, "другом окне"):
            stale.edit(1, speaker="Інша редакція")
        self.assertEqual(stale.lines, original)
        self.assertFalse(stale.history)
        self.assertEqual(Project.open(self.database).lines, project.lines)
        # Помилка SQL після оновлення revision має скасувати всю транзакцію.
        with patch.object(Project, "_write", side_effect=sqlite3.OperationalError("fixture")):
            with self.assertRaises(sqlite3.OperationalError):
                project.edit(0, text="Незавершена правка")
        reopened = Project.open(self.database)
        self.assertEqual(reopened.lines, project.lines)
        self.assertEqual(reopened.revision, project.revision)
        self.assertEqual(project.revision, 1)

    def test_missing_incomplete_corrupt_or_ambiguous_cache_gives_line_navigation(self):
        project = self.project()
        plain = read_txt(self.source)
        self.assertEqual(cached_lines(self.media, plain, 601000), plain)
        self.assertEqual(cached_lines(self.media, [replace(plain[0], text="Зміна"), plain[1]], 3000)[0].words, ())
        ambiguous = {0: [(0.10, 0.35, "Один", 0), (0.45, 0.75, " два", 0),
                         (0.95, 1.20, " три", 0), (1.50, 2.00, "Відповідь", 1)]}
        paths = self.cache(ambiguous, model="large-v3-turbo")
        self.assertEqual(cached_lines(self.media, plain, 3000), plain)
        paths[0][1].write_text("broken", encoding="utf-8")
        self.assertEqual(cached_lines(self.media, plain, 3000), project.lines)
        self.cache({0: [(0.1, 1.2, "Один два три", 0), (1.5, 2.0, "Відповідь", 1)]})
        fallback = cached_lines(self.media, plain, 3000)
        self.assertEqual(fallback[0].words, ())
        self.assertEqual(fallback[1].words, (Word(0, 9, 1500, 2000),))

    @unittest.skipUnless(HAS_FFMPEG, "Потрібен ffprobe")
    def test_long_recording_cache_stitches_absolute_word_times(self):
        self.wave_file(7202)
        parts = {}
        for start in range(0, 7201, 600):
            words = []
            if start:
                words.append((start - 0.15, start + 0.15, f"Межа{start}", 0))
            words.append((start + 0.5, start + 1.0, f"Репліка{start}", 1))
            if start < 7200:
                words.append((start + 599.8, start + 600.1, f"Межа{start+600}", 2))
            parts[start] = words
        self.assertTrue(tr.save_terms([], ["Тест"]))
        paths = self.cache(parts, model="large-v3-turbo", language="uk", hotwords="Тест")
        words = tr.load_words(paths)
        self.source.write_text(tr.render(words, [1] * len(words), language="uk"), encoding="utf-8")
        expected = [(round(w.start*1000), round(w.end*1000), w.text.strip()) for w in words]
        self.assertEqual(len(expected), 25)
        project = Project.create(self.database, self.media, self.source)
        self.assertEqual(project.duration_ms, 7202000)
        word_times = [(w.start, w.end, line.text[w.first:w.last]) for line in project.lines for w in line.words]
        self.assertEqual(word_times, expected)
        for boundary in range(600, 7201, 600):
            self.assertEqual([item for item in word_times if item[2] == f"Межа{boundary}"],
                             [(boundary*1000-200, boundary*1000+100, f"Межа{boundary}")])
        self.assertEqual(word_times[0], (500, 1000, "Репліка0"))
        self.assertEqual(word_times[-1], (7200500, 7201000, "Репліка7200"))
        self.assertEqual(Project.open(self.database).lines, project.lines)


class PortableProjectTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.projects = self.root / "Проєкти"
        self.source = self.root / "Запис [1].wav"
        self.source.write_bytes(b"audio")
        self.db = self.root / "project.sqlite"
        probe = patch("editor.duration", return_value=5000)
        probe.start()
        self.addCleanup(probe.stop)

    def test_copy_reopen_collisions_and_move(self):
        folder = self.projects / self.source.stem
        folder.mkdir(parents=True)
        occupied = folder / "project.sqlite"
        occupied.write_bytes(b"other")
        project = MediaImport(self.source, self.projects).run()
        expected = self.projects / "Запис [1] (2)"
        self.assertEqual(project.path, expected / "project.sqlite")
        self.assertEqual(project.media, expected / "media" / self.source.name)
        self.assertTrue(project.exports.is_dir())
        self.assertEqual(MediaImport(self.source, self.projects).run().path, project.path)
        self.source.write_bytes(b"changed")
        other = MediaImport(self.source, self.projects).run()
        self.assertEqual(other.path.parent.name, "Запис [1] (3)")
        self.assertEqual(occupied.read_bytes(), b"other")
        self.source.unlink()
        moved = expected.rename(self.root / "Перенесено")
        reopened = Project.open(moved / "project.sqlite")
        self.assertEqual(reopened.media.read_bytes(), b"audio")
        self.assertEqual(MediaImport(reopened.media, self.projects).run().path, reopened.path)

    def test_link_and_space_check(self):
        with patch("project_files.shutil.disk_usage") as usage:
            usage.return_value.free = 1024 * 1024
            with self.assertRaisesRegex(ValueError, "места"):
                MediaImport(self.source, self.projects).run()
            self.assertFalse(list(self.projects.iterdir()))
            project = MediaImport(self.source, self.projects, copy=False).run()
        self.assertFalse((project.path.parent / "media").exists())
        moved = project.path.parent.rename(self.root / "Moved")
        self.assertEqual(Project.open(moved / "project.sqlite").media, self.source)

    def test_cancel_in_progress_and_create_failure_clean_up(self):
        task = MediaImport(self.source, self.projects)
        check = task.check

        def stop_after_write():
            if task.done:
                task.cancel()
            check()

        with patch.object(task, "check", stop_after_write), self.assertRaises(CancelledError):
            task.run()
        self.assertFalse(list(self.projects.iterdir()))
        with patch.object(Project, "create", side_effect=OSError), self.assertRaises(OSError):
            MediaImport(self.source, self.projects).run()
        self.assertFalse(list(self.projects.iterdir()))
        self.assertEqual(self.source.read_bytes(), b"audio")

    def test_switch_preserves_edits_and_resets_undo(self):
        Project.create(self.db, self.source, transcript=None)
        project = Project.open(self.db)
        self.assertEqual((project.active, project.versions, project.lines), (0, {}, []))
        word = Word(0, 3, 0, 300, 0.4)
        project.add_version([Line(0, 500, "Так", "Собеседник 1", (word,)), Line(600, 900, "А")], "A")
        project.rename_speakers({"Собеседник 1": "Голос Е"})
        project.confirm_word(0, word)
        project.edit(1, text="Б", end=1000)
        project.set_style(Style(size=48))
        first = project.lines.copy()
        self.assertTrue(first[0].words[0].confirmed)
        self.assertEqual(first[0].speaker, "Голос Е")
        second = [Line(0, 500, "Так", "Собеседник 1", (word,))]
        project.add_version(second, "B")
        self.assertFalse(project.history)
        project.edit(0, speaker="Голос Г")
        project.switch_version(1)
        self.assertFalse(project.history)
        reopened = Project.open(self.db)
        self.assertEqual(reopened.versions, {1: "A", 2: "B"})
        self.assertEqual((reopened.active, reopened.lines), (1, first))
        reopened.switch_version(2)
        self.assertEqual(reopened.lines, [Line(0, 500, "Так", "Голос Г", (word,))])
        self.assertEqual(reopened.style.size, 48)

    def test_import_txt_and_failed_run_preserve_first_version(self):
        project = MediaImport(self.source, self.projects).run()
        source = self.root / "Перша.txt"
        source.write_text("[00:00:00.100 – 00:00:01.000] A\n", encoding="utf-8")
        with patch("editor.cached_lines", side_effect=lambda media, lines, duration: lines):
            loaded = project.import_txt(source)
        source.unlink()
        loaded.edit(0, text="Правка")
        revision = loaded.revision
        with self.assertRaises(ValueError):
            loaded.add_version([], "Empty")
        with patch.object(loaded, "_write", side_effect=sqlite3.OperationalError), \
             self.assertRaises(sqlite3.OperationalError):
            loaded.add_version([Line(0, 700, "Б")], "Failed")
        for current in (loaded, Project.open(project.path)):
            self.assertEqual(current.versions, {1: source.name})
            self.assertEqual((current.active, current.revision), (1, revision))
            self.assertEqual(current.lines, [Line(100, 1000, "Правка")])

    def test_legacy_migration_rolls_back_and_retries(self):
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("CREATE TABLE project(id INTEGER PRIMARY KEY, version, revision, media, "
                       "transcript, duration_ms, style)")
            db.execute("INSERT INTO project VALUES(1,1,4,?,'old.txt',5000,'{}')", (str(self.source),))
            db.execute("CREATE TABLE lines(id INTEGER PRIMARY KEY, start, end, text, speaker, words)")
            db.execute("INSERT INTO lines VALUES(0,100,900,'Текст','Голос Ж','[]')")
        project = Project.open(self.db)
        original = [Line(100, 900, "Текст", "Голос Ж")]
        self.assertEqual(project.lines, original)
        with patch.object(project, "_write", side_effect=sqlite3.OperationalError), \
             self.assertRaises(sqlite3.OperationalError):
            project.add_version([Line(100, 500, "Новий")], "New")
        self.assertTrue(Project.open(self.db).legacy)
        self.assertEqual((project.active, project.revision, project.lines), (1, 4, original))
        project.add_version([Line(100, 500, "Новий")], "New")
        reopened = Project.open(self.db)
        self.assertFalse(reopened.legacy)
        self.assertEqual(reopened.versions, {1: "old.txt", 2: "New"})
        reopened.switch_version(1)
        self.assertEqual(reopened.lines, original)
        with self.assertRaises(ValueError):
            project.add_version(original, "Stale")
        self.assertEqual(Project.open(self.db).active, 1)


class SubtitleTests(EditorTestCase):
    def test_waveform_keeps_peak_amplitudes_across_chunk_boundaries(self):
        task = MediaTask()
        # 200 рівних блоків по 50 мс, один повний і один неповний блок зі звуком.
        data = bytes([128]) * 80000 + bytes([128]) * 399 + bytes([0, 255, 128])

        def run_waveform(media, args, *, input_args, consume):
            self.assertIn("-vn", input_args)
            self.assertEqual(args[args.index("-ar") + 1], "8000")
            self.assertEqual(args[args.index("-f") + 1], "u8")
            return consume(BytesIO(data))

        with patch.object(task, "run", side_effect=run_waveform):
            self.assertEqual(task.waveform(self.media), bytearray([0] * 200 + [128, 127]))

    def test_render_formats_share_cues_and_styles(self):
        line = Line(599800, 601250, "Вітаю <друже> & {світ}\\", "Голос А",
                    (Word(0, 5, 599800, 600100),))
        style = Style(color="#123456", accent="#abcdef", size=48, position=8, background=True)
        captions = cues([line], style)
        self.assertEqual(len(captions), 1)
        cue = captions[0]
        self.assertEqual(cue.active(600099), line.words[0])
        self.assertIsNone(cue.active(600100))
        self.assertEqual(render([line], style, "txt"),
                         "[00:09:59.800 – 00:10:01.250] Голос А: " + line.text + "\n")
        srt = render([line], style, "srt")
        self.assertEqual(srt, "1\n00:09:59,800 --> 00:10:01,250\nВітаю &lt;друже&gt; &amp; {світ}\\\n\n")
        vtt = render([line], style, "vtt")
        self.assertEqual(vtt, "WEBVTT\n\n00:09:59.800 --> 00:10:01.250\nВітаю &lt;друже&gt; &amp; {світ}\\\n\n")
        ass = render([line], style, "ass")
        self.assertIn("Style: Default,DejaVu Sans,48,&H563412", ass)
        self.assertIn("Dialogue: 0,0:09:59.80,0:10:01.25,Box", ass)
        self.assertIn(r"Dialogue: 1,0:09:59.80,0:10:00.10,Default,,0,0,0,,{\c&Hefcdab&}Вітаю{\r}", ass)
        self.assertIn("Dialogue: 1,0:10:00.10,0:10:01.25,Default", ass)
        self.assertNotIn(r"{\c", render([line], replace(style, highlight=False), "ass"))
        for kind in ("srt", "vtt", "ass"):
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                render([Line(100, 100, "Так")], style, kind)

    def test_ass_rounding_only_skips_collapsed_overlap(self):
        lines = [Line(0, 1000, "Привіт", "А"), Line(999, 2000, "Вітаю", "Б")]
        ass = render(lines, Style(background=True), "ass")
        self.assertIn("Привіт", ass)
        self.assertIn("Вітаю", ass)
        self.assertNotIn("0:00:01.00,0:00:01.00", ass)
        with self.assertRaises(ValueError):
            render([Line(999, 1000, "Так")], Style(), "ass")

    def test_overlapping_cues_resume_and_clip_words_without_modifying_lines(self):
        sample = Line(0, 1000, "Я & <вы>", "Перший", (Word(0, 1, 0, 900),))
        lines = [sample, Line(300, 500, "B", "Другий")]
        original = lines.copy()
        captions = cues(lines)
        self.assertEqual([(c.start, c.end, c.text) for c in captions],
                         [(0, 300, sample.text), (300, 500, sample.text + "\nB"), (500, 1000, sample.text)])
        self.assertEqual([c.words for c in captions],
                         [(Word(0, 1, 0, 300),), (Word(0, 1, 300, 500),), (Word(0, 1, 500, 900),)])
        self.assertEqual(captions[2].active(500), Word(0, 1, 500, 900))
        self.assertIsNone(captions[2].active(900))
        style = Style(background=True)
        text = render(lines, style, "txt")
        self.assertEqual(text, "[00:00:00.000 – 00:00:01.000] Перший: Я & <вы>\n"
                               "[00:00:00.300 – 00:00:00.500] Другий: B\n")
        for kind, span in (("srt", "00:00:00,500 --> 00:00:01,000"),
                           ("vtt", "00:00:00.500 --> 00:00:01.000")):
            with self.subTest(kind=kind):
                exported = render(lines, style, kind)
                self.assertIn("Я &amp; &lt;вы&gt;\nB", exported)
                self.assertIn(span, exported)
        ass = render(lines, style, "ass")
        self.assertIn("Dialogue: 0,0:00:00.50,0:00:01.00,Box", ass)
        self.assertIn(r"Dialogue: 0,0:00:00.30,0:00:00.50,Box,,0,0,0,,Я & <вы>\NB", ass)
        self.assertIn(r"Dialogue: 1,0:00:00.50,0:00:00.90,Default,,0,0,0,,{\c&Hc9e379&}Я", ass)
        self.assertEqual(lines, original)

    @unittest.skipUnless(HAS_FFMPEG, "Потрібні FFmpeg та ffprobe")
    def test_mp4_preserves_special_characters_and_overlapping_caption_timing(self):
        self.media = self.root / "sample.mp4"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                        "color=c=black:s=160x90:r=10:d=2", "-c:v", "libx264", "-threads", "1", str(self.media)],
                       check=True, timeout=30)
        source = "[00:00:00.000 – 00:00:01.000] Перший: Я & <вы>\n" \
                 "[00:00:00.300 – 00:00:00.500] Другий: B\n"
        self.source.write_text(source, encoding="utf-8")
        project = Project.create(self.database, self.media, self.source)
        before = self.media.read_bytes()
        target = self.root / "subtitles.mp4"
        MediaTask().export(project, target)
        extracted = subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", "-i", str(target),
                                             "-map", "0:s:0", "-f", "srt", "-"], timeout=15).decode()
        self.assertEqual(extracted.replace("\r\n", "\n").strip(), "1\n00:00:00,000 --> 00:00:00,300\nЯ & <вы>\n\n"
                                            "2\n00:00:00,300 --> 00:00:00,500\nЯ & <вы>\nB\n\n"
                                            "3\n00:00:00,500 --> 00:00:01,000\nЯ & <вы>")
        self.assertEqual(self.media.read_bytes(), before)
        self.assertEqual(self.source.read_text(encoding="utf-8"), source)
        self.assertEqual(Project.open(project.path).lines, project.lines)

    def test_long_text_wrap_preserves_words_and_time_boundaries(self):
        tokens = [f"Слово{i}" for i in range(1, 24)]
        text = " ".join(tokens)
        words = []
        offset = 0
        for i, token in enumerate(tokens):
            words.append(Word(offset, offset+len(token), 3600000+i*400, 3600000+(i+1)*400))
            offset += len(token)+1
        line = Line(3600000, words[-1].end, text, words=tuple(words))
        captions = cues([line], Style(size=60))
        self.assertGreater(len(captions), 1)
        self.assertEqual(captions[0].start, line.start)
        self.assertEqual(captions[-1].end, line.end)
        self.assertEqual(" ".join(cue.text.replace("\n", " ") for cue in captions), text)
        for left, right in zip(captions, captions[1:]):
            self.assertEqual(left.end, right.start)
        for cue in captions:
            self.assertLessEqual(len(cue.text.splitlines()), 2)
            self.assertTrue(all(len(row) <= 1600//60 for row in cue.text.splitlines()))
            self.assertTrue(all(cue.start <= w.start < w.end <= cue.end for w in cue.words))
        self.assertEqual([(cue.text[w.first:w.last], w.start, w.end) for cue in captions for w in cue.words],
                         [(text[w.first:w.last], w.start, w.end) for w in words])

    def test_text_export_protects_inputs_and_is_cancel_safe(self):
        project = self.project()
        project.edit(0, text="Виправлена репліка")
        before = {path: path.read_bytes() for path in (self.source, self.database, self.media)}
        for kind in ("txt", "srt", "vtt", "ass"):
            path = self.root / ("export." + kind)
            self.assertEqual(MediaTask().export(project, path), path)
            self.assertEqual(path.read_text(encoding="utf-8"), render(project.lines, project.style, kind))
            if not host.WINDOWS:
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            before[path] = path.read_bytes()
        paths = list(before)
        if not host.WINDOWS:
            alias = self.root / "alias.srt"
            alias.symlink_to(self.source)
            paths.append(alias)
        for path in paths:
            with self.subTest(path=path), self.assertRaises(ValueError):
                MediaTask().export(project, path)
        task = MediaTask()
        task.cancel()
        destination = self.root / "cancelled.srt"
        contents = set(self.root.iterdir())
        with self.assertRaises(Cancelled):
            task.export(project, destination)
        self.assertEqual(set(self.root.iterdir()), contents)
        for path, data in before.items():
            self.assertEqual(path.read_bytes(), data)

    @unittest.skipUnless(HAS_FFMPEG, "Потрібні FFmpeg та ffprobe")
    def test_video_exports_streams_burned_frames_and_waveform(self):
        self.media = self.root / "Синтетичне відео.mp4"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=160x90:r=10:d=3",
                        "-f", "lavfi", "-i", "sine=frequency=440:duration=3", "-c:v", "libx264", "-c:a", "aac",
                        "-shortest", "-threads", "1", str(self.media)], check=True, timeout=30)
        self.source.write_text("[00:00:00.500 – 00:00:02.500] А: Тест титрів\n", encoding="utf-8")
        project = Project.create(self.database, self.media, self.source)
        original = self.media.read_bytes()

        def streams(path):
            data = subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)], timeout=15)
            return [(s["codec_type"], s["codec_name"]) for s in json.loads(data)["streams"]]

        def frame(path):
            return subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", "-ss", "1", "-i", str(path),
                                            "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], timeout=15)

        peaks = MediaTask().waveform(self.media)
        self.assertGreaterEqual(len(peaks), 60)
        self.assertLessEqual(len(peaks), 62)
        self.assertGreater(max(peaks), 0)
        base_streams = streams(self.media)
        base_frame = frame(self.media)
        for kind, codec in (("mp4", "mov_text"), ("mkv", "ass")):
            for burn in (False, True):
                with self.subTest(kind=kind, burn=burn):
                    path = self.root / f"copy-{burn}.{kind}"
                    MediaTask().export(project, path, burn=burn)
                    self.assertEqual(streams(path), base_streams + ([] if burn else [("subtitle", codec)]))
                    if burn:
                        self.assertNotEqual(frame(path), base_frame)
                    else:
                        self.assertEqual(frame(path), base_frame)
                        caption = subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
                                                           "-map", "0:s:0", "-f", "srt", "-"], timeout=15).decode()
                        # Перевіряємо час титру щодо відповідних кадрів відео: muxer MKV
                        # може пересунути PTS через початковий від’ємний PTS AAC.
                        pts = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                                       "-show_entries", "packet=pts_time", "-of", "json",
                                                       str(path)], timeout=15)
                        times = sorted(round(float(p["pts_time"])*1000) for p in json.loads(pts)["packets"])
                        span = f"{timestamp(times[5])} --> {timestamp(times[25])}".replace(".", ",")
                        self.assertIn(span, caption)
                        self.assertIn("Тест титрів", caption)
        self.assertEqual(self.media.read_bytes(), original)
        self.assertEqual(self.source.read_text(encoding="utf-8"), "[00:00:00.500 – 00:00:02.500] А: Тест титрів\n")

    @unittest.skipUnless(HAS_FFMPEG, "Потрібен FFmpeg")
    def test_cancel_kills_running_ffmpeg_and_cleans_partial_export(self):
        self.wave_file(3)
        task = MediaTask()
        started, released = Event(), Event()

        def consume(stream):
            started.set()
            released.wait(timeout=10)
            return stream.read()

        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(task.run, self.media, ["-f", "s16le", "-ar", "48000", "-"], consume=consume)
            try:
                self.assertTrue(started.wait(timeout=10))
                self.assertIsNotNone(task.process)
                process = task.process
                task.cancel()
            finally:
                released.set()
            with self.assertRaises(Cancelled):
                future.result(timeout=10)
        self.assertIsNotNone(process.poll())
        self.assertIsNone(task.process)
        project = self.project()
        task = MediaTask()
        target = self.root / "cancelled.mp4"
        existing = set(self.root.iterdir())

        def cancel_after_write(media, args, cwd):
            (Path(cwd) / args[-1]).write_bytes(b"partial")
            task.cancel()

        with patch.object(task, "run", side_effect=cancel_after_write), self.assertRaises(Cancelled):
            task.export(project, target)
        self.assertEqual(set(self.root.iterdir()), existing)


if __name__ == "__main__":
    unittest.main()

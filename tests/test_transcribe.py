"""Перевірки локальної транскрипції без мережі та завантаження моделей."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, call, patch
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import transcribe as tr
import host
import model_cache
import transfer
import separation
import windows_setup


class TranscribeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.video = self.root / "meeting with spaces.wav"
        self.video.touch()
        self.home = self.root / "home"
        self.home.mkdir()
        local = self.home / "AppData/Local"
        self.data = local / "video-transcriber" if host.WINDOWS else self.home / ".local/share/video-transcriber"
        config = self.data / "config" if host.WINDOWS else self.home / ".config/video-transcriber"
        self.terms = config / "terms.txt"
        home = patch.dict(os.environ, {"HOME": str(self.home), "USERPROFILE": str(self.home),
                                      "LOCALAPPDATA": str(local)})
        terms = patch.object(tr, "TERMS", self.terms)
        home.start()
        self.addCleanup(home.stop)
        for key in ("VIDEO_TRANSCRIBER_VENV", "VIDEO_TRANSCRIBER_CONFIG_DIR", "VIDEO_TRANSCRIBER_CACHE_DIR"):
            os.environ.pop(key, None)
        terms.start()
        self.addCleanup(terms.stop)
        for change in (patch.object(host, "DATA", self.data), patch.object(tr, "HUB", self.root / "hub"),
                       patch.object(tr, "VENV", self.data / "venv"),
                       patch.object(tr, "PYTHON", host.python_in(self.data / "venv"))):
            change.start()
            self.addCleanup(change.stop)
        previous = Path.cwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, previous)

    def args(self, **kwargs):
        values = dict(video=self.video, duration=30, output_dir=str(self.root),
                      result=self.root / "meeting.txt", labeled=self.root / "meeting.speakers.txt",
                      language="auto", model="small", device="cpu", threads=1, speakers=None,
                      offline=False, debug=False, yes=False, overwrite=False)
        values.update(kwargs)
        return argparse.Namespace(**values)

    def parse(self, *argv, answers=(), gpu=False):
        with patch.object(sys, "argv", ["transcribe.py", *argv]), \
             patch.object(tr, "probe", return_value=30), \
             patch.object(tr, "gpu_available", return_value=gpu), \
             patch("builtins.input", side_effect=answers), \
             redirect_stdout(io.StringIO()):
            return tr.options()

    def test_data_directories_in_fresh_process(self):
        keys = ("VIDEO_TRANSCRIBER_VENV", "VIDEO_TRANSCRIBER_CONFIG_DIR", "VIDEO_TRANSCRIBER_CACHE_DIR")
        defaults = (self.data / "venv", self.terms.parent,
                    self.data / "cache" if host.WINDOWS else self.root / ".video-transcriber-cache")
        custom = tuple(self.home / name for name in ("custom venv", "custom config", "custom cache"))
        cache_key = tr.cache_dir(self.video, "auto").name
        script = """
import json
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
import transcribe as tr
print(json.dumps([str(path) for path in (tr.VENV, tr.PYTHON, tr.CONFIG, tr.TOKEN,
                                       tr.TERMS, tr.cache_dir(Path(sys.argv[2]), "auto"))]))
"""
        cases = (({}, defaults),
                 (dict.fromkeys(keys, ""), defaults),
                 (dict(zip(keys, map(str, custom))), custom),
                 (dict(zip(keys, (f"~/{path.name}" for path in custom))), custom))
        for overrides, (venv, config, cache) in cases:
            with self.subTest(overrides=overrides):
                output = subprocess.check_output(
                    [sys.executable, "-B", "-c", script, str(Path(tr.__file__).parent), str(self.video)],
                    text=True, env=dict(os.environ, **overrides))
                expected = (venv, host.python_in(venv), config, config / ("hf_token.dpapi" if host.WINDOWS else "hf_token"),
                            config / "terms.txt", cache / cache_key)
                self.assertEqual(json.loads(output), list(map(str, expected)))

    def test_select_transcript_by_number(self):
        folder = self.root / "nested"
        folder.mkdir()
        source = folder / "demo.speakers.txt"
        source.touch()
        (folder / "demo.txt").touch()
        (folder / ".hidden.speakers.txt").touch()
        if not host.WINDOWS:
            (folder / "alias.speakers.txt").symlink_to(source)
        with patch.object(sys, "argv", ["transcribe.py", "--name-speakers"]), \
             patch("builtins.input", side_effect=["9", "1"]), redirect_stdout(io.StringIO()) as out, \
             patch.object(tr, "name_speakers") as name:
            tr.execute()
        name.assert_called_once_with(source, output_dir=None, overwrite=False, wizard=True)
        self.assertIn(f"1. {Path('nested/demo.speakers.txt')}", out.getvalue())
        self.assertNotIn("2. ", out.getvalue())

    def test_transcript_directory_and_cancel(self):
        with tempfile.TemporaryDirectory() as other:
            source = Path(other) / "other.speakers.txt"
            source.touch()
            with patch("builtins.input", side_effect=[other, "1"]), redirect_stdout(io.StringIO()):
                self.assertEqual(tr.select_transcript(), source)
        with patch("builtins.input", return_value="0"), redirect_stdout(io.StringIO()), \
             self.assertRaises(SystemExit) as stop:
            tr.select_transcript()
        self.assertEqual(stop.exception.code, 0)

    def test_name_wizard_declines_existing_copy(self):
        source = self.root / "demo.speakers.txt"
        source.touch()
        target = self.root / "demo.named.speakers.txt"
        target.write_bytes(b"original")
        with patch.object(sys, "argv", ["transcribe.py", "--name-speakers"]), \
             patch("builtins.input", side_effect=[str(source), "n"]) as ask, redirect_stdout(io.StringIO()):
            tr.execute()
        self.assertEqual(ask.call_count, 2)
        self.assertEqual(target.read_bytes(), b"original")

    def test_terms_editor_reloads_concurrent_changes(self):
        def answers():
            yield "+"
            self.terms.parent.mkdir(parents=True, exist_ok=True)
            self.terms.write_bytes(b"Other\n")
            self.terms.chmod(0o600)
            yield "New"
            yield "+"
            yield "New"
            yield ""

        with patch("builtins.input", side_effect=answers()), redirect_stdout(io.StringIO()):
            tr.edit_terms()
        self.assertEqual(tr.read_terms(), ["Other", "New"])

    def write_words(self, path, *words):
        path.write_text(json.dumps([
            dict(start=start, end=end, text=text, segment=segment)
            for start, end, text, segment in words
        ], ensure_ascii=False), encoding="utf-8")

    def write_terms(self, text):
        self.terms.parent.mkdir(parents=True, exist_ok=True)
        self.terms.write_text(text, encoding="utf-8")
        self.terms.chmod(0o600)

    @unittest.skipIf(host.WINDOWS, "Перевірка POSIX-обгортки та локалі")
    def test_terms_utf8_inline_and_damaged_input(self):
        script = Path(tr.__file__).with_name("transcribe.sh")
        self.write_terms("API\n")
        data = ("+ Мова, Нова назва\n+Текст\n- 2\n-1\n".encode()
                + b"+\nBad, broken\xd0\n+bad\xd0\n" + "+ Слово\n\n".encode())
        result = subprocess.run([str(script), "--terms"], input=data, capture_output=True,
                                check=True, env=dict(os.environ, LC_ALL="C", PYTHONUTF8="0"))
        self.assertEqual(result.stdout.decode().count("Словарь не изменён"), 2)
        self.assertEqual(tr.read_terms(), ["Нова назва", "Текст", "Слово"])

    @unittest.skipIf(host.WINDOWS, "Перевірка POSIX-обгортки")
    def test_terms_menu_persists_order_and_edits_privately(self):
        script = Path(tr.__file__).with_name("transcribe.sh")
        command = [str(script), "--terms", "--debug"]

        def edit(answers):
            return subprocess.run(command, input="\n".join(answers) + "\n",
                                  check=True, capture_output=True, text=True,
                                  env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))

        edit([""])
        self.assertFalse(self.terms.exists())
        edit(["?", "+", "  Приватний   термін, API, api, , JSON ", "+", "ПрИватний термін, OAuth", ""])
        self.assertEqual(tr.read_terms(), ["Приватний термін", "API", "JSON", "OAuth"])
        self.assertEqual(self.terms.stat().st_mode & 0o777, 0o600)
        self.assertEqual(self.terms.parent.stat().st_mode & 0o777, 0o700)
        menu = edit(["-", "2, 99", "-", "2, 4", ""])
        self.assertIn("Укажите номера из списка", menu.stdout)
        self.assertEqual(self.terms.read_text(encoding="utf-8"), "Приватний термін\nJSON\n")
        edit(["-", "1, 2", ""])
        self.assertEqual(tr.read_terms(), [])
        for log in (self.root / "logs").glob("transcribe-*.jsonl"):
            raw = log.read_text(encoding="utf-8")
            for secret in ("Приватний термін", "JSON", "OAuth", str(self.home)):
                self.assertNotIn(secret, raw)

    def test_terms_permissions_and_invalid_modes(self):
        self.write_terms("JSON\n")
        if not host.WINDOWS:
            self.terms.chmod(0o644)
            with self.assertRaisesRegex(SystemExit, "0600"):
                tr.read_terms()
            self.terms.chmod(0o600)
            real = self.terms.with_name("other.txt")
            self.terms.rename(real)
            self.terms.symlink_to(real)
            with self.assertRaisesRegex(SystemExit, "0600"):
                tr.read_terms()
            self.assertEqual(real.read_text(encoding="utf-8"), "JSON\n")
        for flags in (("--terms", str(self.video)), ("--terms", "--name-speakers")):
            with self.subTest(flags=flags), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.parse(*flags)

    def test_terms_cache_keys_include_order_preserve_empty_cache(self):
        previous = tr.cache_dir(self.video, "uk", "small")
        self.assertEqual(previous, tr.cache_dir(self.video, "uk", "small", None))
        self.assertEqual(previous, tr.cache_dir(self.video, "uk", "small", ""))
        keys = {tr.cache_dir(self.video, "uk", "small", words)
                for words in ("API", "JSON", "API, JSON", "JSON, API")}
        self.assertEqual(len(keys), 4)
        self.assertNotIn(previous, keys)
        self.assertEqual(tr.cache_dir(self.video, "uk", "small", "API"),
                         tr.cache_dir(self.video, "uk", "small", "API"))

    def test_separation_aligns_swapped_windows_and_preserves_sample_count(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("Для розділення потрібен numpy")

        for size in (1, separation.WINDOW - 1, separation.WINDOW,
                     separation.WINDOW + 1, 2 * separation.WINDOW + 17):
            with self.subTest(size=size):
                samples = np.resize(np.array([.2, -.1, .1, -.3], dtype=np.float32), size)
                session = Mock()

                def infer(outputs, inputs):
                    self.assertEqual(outputs, ["sources"])
                    mix = inputs["mix"]
                    self.assertEqual(mix.shape, (1, separation.WINDOW))
                    self.assertEqual(mix.dtype, np.float32)
                    voices = np.stack((np.maximum(mix[0], 0), np.minimum(mix[0], 0)))
                    return [voices[::-1] if session.run.call_count % 2 == 0 else voices]

                session.run.side_effect = infer
                output, uncertain = separation.separate(samples, session)
                self.assertEqual(output.shape, (2, size))
                np.testing.assert_allclose(output[0], np.maximum(samples, 0), atol=1e-7)
                np.testing.assert_allclose(output[1], np.minimum(samples, 0), atol=1e-7)
                self.assertFalse(uncertain)

    def test_separation_warns_after_silent_overlap_and_rejects_invalid_output(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("Для розділення потрібен numpy")

        samples = np.zeros(separation.WINDOW + 1, dtype=np.float32)
        session = Mock()
        session.run.return_value = [np.zeros((2, separation.WINDOW), dtype=np.float32)]
        voices, uncertain = separation.separate(samples, session)
        self.assertTrue(uncertain)
        self.assertFalse(voices.any())
        for invalid in (np.zeros((1, separation.WINDOW)), np.full((2, separation.WINDOW), np.nan)):
            session.run.return_value = [invalid]
            with self.assertRaisesRegex(ValueError, "MossFormer2"):
                separation.separate(samples, session)
        with self.assertRaises(ValueError):
            separation.separate(samples[:0], session)

    def test_separation_model_import_validates_size_digest_and_offline_download(self):
        payload = b"fixture model"
        source = self.root / "fixture.onnx"
        source.write_bytes(payload)
        destination = self.root / "partial"
        with patch.object(separation, "SIZE", len(payload)), \
             patch.object(separation, "DIGEST", hashlib.sha256(payload).hexdigest()), \
             patch.object(separation, "urlopen") as fetch, \
             patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}), redirect_stdout(io.StringIO()):
            separation.copy_model(destination, str(source))
            self.assertEqual(destination.read_bytes(), payload)
            with self.assertRaisesRegex(ValueError, "Автономный режим"):
                separation.copy_model(destination)
            fetch.assert_not_called()
            for invalid in (payload[:-1], payload + b"!", b"x" * len(payload)):
                source.write_bytes(invalid)
                with self.assertRaises(ValueError):
                    separation.copy_model(destination, str(source))
            fetch.assert_not_called()

    def test_separation_wav_tracks_keep_sample_count_and_do_not_modify_original(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("Для розділення потрібен numpy")

        wav = self.root / "fragment.wav"
        model = self.root / "fixture.onnx"
        samples = np.resize(np.array([1000, -2000, 3000, -4000], dtype="<i2"),
                            separation.WINDOW + 1)
        with wave.open(str(wav), "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", ""))
            stream.writeframes(samples.tobytes())
        original = wav.read_bytes()

        def infer(outputs, inputs):
            mix = inputs["mix"][0]
            return [np.stack((np.maximum(mix, 0), np.minimum(mix, 0)))]

        session = Mock()
        session.run.side_effect = infer
        with patch.object(separation, "session_for", return_value=session) as create:
            uncertain = separation.split_wav(wav, model, 2)
        create.assert_called_once_with(model, 2)
        self.assertFalse(uncertain)
        self.assertEqual(wav.read_bytes(), original)
        for path, expected in zip(separation.tracks(wav)[1:],
                                  (np.maximum(samples, 0), np.minimum(samples, 0))):
            with wave.open(str(path), "rb") as stream:
                self.assertEqual((stream.getnchannels(), stream.getsampwidth(), stream.getframerate()),
                                 (1, 2, 16000))
                self.assertEqual(stream.getnframes(), samples.size)
                actual = np.frombuffer(stream.readframes(samples.size), dtype="<i2")
            np.testing.assert_allclose(actual, expected, atol=1)

    def test_separation_model_session_verifies_digest_and_uses_cpu(self):
        source = self.root / "fixture.onnx"
        payload = b"fixture weights"
        source.write_bytes(payload)
        ort = SimpleNamespace(SessionOptions=Mock(return_value=SimpleNamespace()), InferenceSession=Mock())
        with patch.dict(sys.modules, {"onnxruntime": ort}), \
             patch.object(separation, "DIGEST", hashlib.sha256(payload).hexdigest()):
            session = separation.session_for(source, 2)
            options = ort.SessionOptions.return_value
            self.assertEqual((options.intra_op_num_threads, options.inter_op_num_threads), (2, 1))
            self.assertIs(session, ort.InferenceSession.return_value)
            ort.InferenceSession.assert_called_once_with(
                str(source), sess_options=options, providers=["CPUExecutionProvider"])
            source.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "повреждён"):
                separation.session_for(source, 2)
            ort.InferenceSession.assert_called_once()

    def test_fragment_worker_separation_uses_one_local_whisper_and_three_tracks(self):
        wav = self.root / "fragment.wav"
        separator = self.root / "fixture.onnx"
        job = dict(wav=str(wav), left=1.0, threads=2, model="small",
                   language="uk", separator=str(separator))
        segments = [
            [SimpleNamespace(words=[SimpleNamespace(start=.6, end=.8, word=word, probability=.3)])]
            for word in ("Разом", "Перший", "Другий")
        ]
        transcribe = Mock(side_effect=[(iter(items), None) for items in segments])
        module = SimpleNamespace(WhisperModel=Mock(return_value=SimpleNamespace(transcribe=transcribe)))
        with patch.dict(sys.modules, {"faster_whisper": module}), \
             patch.object(tr, "cached_model", return_value=(self.root, {})), \
             patch.object(tr, "read_terms", return_value=["Термін"]), \
             patch.object(separation, "split_wav", return_value=True) as split, \
             redirect_stdout(io.StringIO()) as out:
            tr.recognize_fragment(job)
        split.assert_called_once_with(wav, separator, 2)
        module.WhisperModel.assert_called_once_with(str(self.root.resolve()), device="cpu",
                                                  cpu_threads=2, compute_type="int8", local_files_only=True)
        self.assertEqual([c.args[0] for c in transcribe.call_args_list],
                         list(map(str, separation.tracks(wav))))
        for invocation in transcribe.call_args_list:
            self.assertEqual(invocation.kwargs["hotwords"], "Термін")
            self.assertEqual(invocation.kwargs["language"], "uk")
            self.assertTrue(invocation.kwargs["word_timestamps"])
            self.assertFalse(invocation.kwargs["condition_on_previous_text"])
        self.assertEqual(json.loads(out.getvalue()),
                         dict(tracks=[[dict(start=1.6, end=1.8, text=word, segment=0, probability=.3)]
                                      for word in ("Разом", "Перший", "Другий")], uncertain=True))

    def test_terms_passed_to_each_fragment_with_overflow_warning(self):
        hotwords = "Private API, OAuth"
        parts = [(0, self.root / "first.json"), (600, self.root / "second.json")]
        job = dict(device="cpu", model=str(self.root), threads=1, language="auto",
                   video=str(self.video), parts=parts, hotwords=hotwords)

        def extract(video, start, wav):
            wav.write_bytes(b"audio" * 30)
            return start

        encode = Mock(return_value=SimpleNamespace(ids=list(range(224))))
        transcribe = Mock(side_effect=[(iter([]), None), (iter([]), None)])
        model = SimpleNamespace(max_length=448, hf_tokenizer=SimpleNamespace(encode=encode),
                                transcribe=transcribe)
        module = SimpleNamespace(WhisperModel=Mock(return_value=model))
        with patch.dict(sys.modules, {"faster_whisper": module}), \
             patch.object(tr, "extract", side_effect=extract), redirect_stdout(io.StringIO()) as out:
            tr.recognize(job)
        encode.assert_called_once_with(" " + hotwords, add_special_tokens=False)
        self.assertEqual(transcribe.call_count, 2)
        for call in transcribe.call_args_list:
            self.assertEqual(call.kwargs["hotwords"], hotwords)
            self.assertEqual(call.kwargs["initial_prompt"], tr.PROMPT)
        self.assertIn("224 токенов", out.getvalue())
        self.assertIn("223", out.getvalue())
        self.assertNotIn(hotwords, out.getvalue())

    def test_terms_main_uses_separate_cache_and_private_worker_input(self):
        secret = "PRIVATE_TEST_TERM"
        hotwords = f"{secret}, API"
        self.write_terms(f"{secret}\nAPI\n")
        old = tr.cache_dir(self.video, "auto")
        old.mkdir(parents=True)
        self.write_words(old / "000000.json", (0, 1, "Old", 0))
        original = (old / "000000.json").read_bytes()
        expected = tr.cache_dir(self.video, "auto", hotwords=hotwords)

        def worker(command, **kwargs):
            self.assertEqual(command[-1], "recognize")
            self.assertNotIn(secret, str(command))
            data = json.loads(kwargs["input"])
            self.assertEqual(data["hotwords"], hotwords)
            self.assertEqual(Path(data["parts"][0][1]).parent, expected)
            self.write_words(Path(data["parts"][0][1]), (0, 1, "Fresh", 0))

        with patch.object(sys, "argv", ["transcribe.py", str(self.video), "--debug", "--offline"]), \
             patch.object(tr, "probe", return_value=30), patch.object(tr, "gpu_available", return_value=False), \
             patch.object(tr, "prepare", return_value={tr.WHISPER: self.root}) as prepare, \
             patch.object(tr.subprocess, "run", side_effect=worker) as run, redirect_stdout(io.StringIO()):
            tr.execute()
        self.assertTrue(prepare.call_args.args[2])
        run.assert_called_once()
        self.assertEqual((old / "000000.json").read_bytes(), original)
        self.assertIn("Fresh", (self.root / (self.video.stem + ".txt")).read_text(encoding="utf-8"))
        log, = (self.root / "logs").glob("transcribe-*.jsonl")
        self.assertNotIn(secret, log.read_text(encoding="utf-8"))
        self.assertNotIn("Fresh", log.read_text(encoding="utf-8"))

    def test_name_speakers_cli_preserves_partial_labels_and_resolves_links(self):
        source = self.root / "meeting.named.speakers.txt"
        output = self.root / "named copy"
        stamp = "[00:00:00.000 – 00:00:01.000]"
        content = (f"\ufeff{stamp}\tСобеседник 1:  Mention Собеседник 2: in text  \r\n"
                   f"{stamp} Already named:   Hello!\r\n"
                   f"{stamp} Собеседник 2: Two\r\n\r\n"
                   f"{stamp} Собеседник 3: Three\r\n"
                   f"{stamp} Собеседник 4: Four")
        source.write_bytes(content.encode("utf-8"))
        answers = ["=2", "=3", "=1", "=3", "=99", "bad:name", "PRIVATE_NAME", "", "yes"]
        with patch.object(sys, "argv", ["transcribe.py", "--name-speakers", str(source),
                                       "--output-dir", str(output), "--debug"]), \
             patch("builtins.input", side_effect=answers) as prompt, \
             patch.object(tr, "probe") as probe, patch.object(tr, "gpu_available") as gpu, \
             patch.object(tr, "prepare") as prepare, patch.object(tr, "run_worker") as worker, \
             redirect_stdout(io.StringIO()) as out:
            tr.execute()
        self.assertEqual(prompt.call_count, len(answers))
        for unused in (probe, gpu, prepare, worker):
            unused.assert_not_called()
        self.assertEqual(source.read_bytes(), content.encode("utf-8"))
        expected = content.replace("\tСобеседник 1:", "\tPRIVATE_NAME:")
        for n in (2, 3):
            expected = expected.replace(f"{stamp} Собеседник {n}:", f"{stamp} PRIVATE_NAME:")
        target = output / "meeting.named.named.speakers.txt"
        self.assertEqual(target.read_bytes(), expected.encode("utf-8"))
        if not host.WINDOWS:
            self.assertEqual(target.stat().st_mode & 0o777, 0o600)
        self.assertEqual(out.getvalue().count("без ссылки на себя или цикла"), 3)
        self.assertIn("Собеседник 1 → PRIVATE_NAME", out.getvalue())
        self.assertIn("Собеседник 2 → PRIVATE_NAME", out.getvalue())
        self.assertIn("Собеседник 4 → Собеседник 4", out.getvalue())
        log, = (self.root / "logs").glob("transcribe-*.jsonl")
        raw = log.read_text(encoding="utf-8")
        for private in ("PRIVATE_NAME", "Mention", "Already named", str(source), str(target)):
            self.assertNotIn(private, raw)

    def test_speaker_preview_shows_three_to_five_utterances(self):
        groups = {}
        expected = {}
        for number, size, length, shown in [("1", 6, 34, 3), ("2", 6, 26, 4),
                                            ("3", 6, 8, 5), ("4", 2, 8, 2)]:
            samples = [f"{number}-{i}".ljust(length, "x") for i in range(size)]
            lines = "\n".join(f"[{tr.ts(i)} – {tr.ts(i + 1)}] Собеседник {number}: {sample}"
                              for i, sample in enumerate(samples))
            groups[number] = list(tr.SPEAKER_LINE.finditer(lines))
            expected[number] = (samples, shown)
        with patch("builtins.input", return_value="") as prompt, redirect_stdout(io.StringIO()) as out:
            names = tr.speaker_names(groups)
        self.assertEqual(names, {number: f"Собеседник {number}" for number in groups})
        self.assertEqual(prompt.call_count, 4)
        for number, (samples, shown) in expected.items():
            self.assertIn(f"Собеседник {number} • реплик: {len(samples)}", out.getvalue())
            for i, sample in enumerate(samples):
                with self.subTest(number=number, sample=sample):
                    self.assertEqual(sample in out.getvalue(), i < shown)

    def test_name_speakers_refusal_and_existing_copy(self):
        source = self.root / "meeting.speakers.txt"
        content = "[00:00:00.000 – 00:00:01.000] Собеседник 1: Hello\n"
        source.write_text(content, encoding="utf-8")
        target = self.root / "meeting.named.speakers.txt"
        command = ["transcribe.py", "--name-speakers", str(source), "--yes"]
        with patch.object(sys, "argv", command), patch("builtins.input", side_effect=["Host", ""]), \
             redirect_stdout(io.StringIO()):
            tr.execute()
        self.assertFalse(target.exists())
        target.write_text("existing", encoding="utf-8")
        with patch.object(sys, "argv", command), patch("builtins.input") as prompt, \
             self.assertRaisesRegex(SystemExit, "Файл уже существует"), redirect_stdout(io.StringIO()):
            tr.execute()
        prompt.assert_not_called()
        with patch.object(sys, "argv", [*command, "--overwrite"]), \
             patch("builtins.input", side_effect=["Host", "no"]), redirect_stdout(io.StringIO()):
            tr.execute()
        self.assertEqual(target.read_text(encoding="utf-8"), "existing")
        with patch.object(sys, "argv", [*command, "--overwrite"]), \
             patch("builtins.input", side_effect=["Host", "yes"]), redirect_stdout(io.StringIO()):
            tr.execute()
        self.assertEqual(target.read_text(encoding="utf-8"), content.replace("Собеседник 1", "Host"))
        self.assertEqual(source.read_text(encoding="utf-8"), content)

    def test_name_speakers_wizard_conflict_uses_separate_confirmation(self):
        source = self.root / "meeting.speakers.txt"
        content = "[00:00:00.000 – 00:00:01.000] Собеседник 1: Hello\n"
        source.write_text(content, encoding="utf-8")
        target = self.root / "meeting.named.speakers.txt"
        target.write_text("existing", encoding="utf-8")
        for answers in (["no"], ["yes", "Host", "no"], ["yes", "Host", "yes"]):
            with self.subTest(answers=answers), patch("builtins.input", side_effect=answers), \
                 redirect_stdout(io.StringIO()):
                tr.name_speakers(source, wizard=True)
            expected = content.replace("Собеседник 1", "Host") if answers[-1] == "yes" else "existing"
            self.assertEqual(target.read_text(encoding="utf-8"), expected)
        self.assertEqual(source.read_text(encoding="utf-8"), content)

    def test_name_speakers_protects_concurrently_created_copy(self):
        source = self.root / "meeting.speakers.txt"
        content = "[00:00:00.000 – 00:00:01.000] Собеседник 1: Hello\n"
        source.write_text(content, encoding="utf-8")
        target = self.root / "meeting.named.speakers.txt"

        def confirm(prompt):
            target.write_text("concurrently created", encoding="utf-8")
            return True

        with patch("builtins.input", return_value="Host"), patch.object(tr, "confirm", side_effect=confirm), \
             redirect_stdout(io.StringIO()), self.assertRaisesRegex(SystemExit, "Файл уже существует"):
            tr.name_speakers(source)
        self.assertEqual(target.read_text(encoding="utf-8"), "concurrently created")
        self.assertEqual(source.read_text(encoding="utf-8"), content)

    def test_name_speakers_rejects_invalid_source_and_aliasing_target(self):
        source = self.root / "meeting.speakers.txt"
        source.write_text("[00:00:00.000 – 00:00:01.000] Host: Hello\n", encoding="utf-8")
        target = self.root / "meeting.named.speakers.txt"
        with patch("builtins.input") as prompt, self.assertRaisesRegex(SystemExit, "нет реплик"):
            tr.name_speakers(source)
        prompt.assert_not_called()
        self.assertFalse(target.exists())
        if not host.WINDOWS:
            target.symlink_to(source)
            with self.assertRaisesRegex(SystemExit, "другую папку"):
                tr.name_speakers(source, overwrite=True)
            self.assertTrue(target.is_symlink())
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.parse("--name-speakers", str(self.root / "unlabeled.txt"))
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.parse("--name-speakers", str(self.root / "missing.speakers.txt"))

    def test_name_speakers_after_transcription_wizard_or_flag(self):
        folder = tr.cache_dir(self.video, "auto")
        folder.mkdir(parents=True)
        self.write_words(folder / "000000.json", (0, 1, "Hello", 0))
        result = self.root / (self.video.stem + ".txt")
        labeled = self.root / (self.video.stem + ".speakers.txt")
        named = self.root / (self.video.stem + ".named.speakers.txt")
        scenarios = [
            ([], [str(self.video), "", "cpu", "1", "yes", "1", "", "", "no"], False),
            ([], [str(self.video), "", "cpu", "1", "yes", "1", "", "", "yes", "Host", "yes"], True),
            ([str(self.video), "--speakers", "1", "--name-speakers"], ["Host", "yes"], True),
        ]
        for argv, answers, save in scenarios:
            with self.subTest(argv=argv, save=save), patch.object(sys, "argv", ["transcribe.py", *argv]), \
                 patch.object(tr, "probe", return_value=1), patch.object(tr, "gpu_available", return_value=False), \
                 patch.object(tr, "prepare", return_value={}), patch.object(tr, "run_worker") as worker, \
                 patch("builtins.input", side_effect=answers) as prompt, redirect_stdout(io.StringIO()):
                tr.execute()
            self.assertEqual(prompt.call_count, len(answers))
            worker.assert_not_called()
            self.assertEqual(result.read_text(encoding="utf-8"), "[00:00:00.000 – 00:00:01.000] Hello\n")
            self.assertIn("Собеседник 1: Hello", labeled.read_text(encoding="utf-8"))
            self.assertEqual(named.exists(), save)
            if save:
                self.assertEqual(named.read_bytes(), labeled.read_bytes().replace("Собеседник 1".encode(), b"Host"))
            for path in (result, labeled, named):
                path.unlink(missing_ok=True)
        args, _ = self.parse(str(self.video), "--name-speakers")
        self.assertEqual(args.speakers, 0)

    def test_wizard_creates_output_and_selects_options(self):
        target = self.root / "new results"
        args, wizard = self.parse(
            answers=[str(self.video), str(target), "д", "bad", "cuda",
                     "0", "1", "да", "0", "2", "large-v3-turbo", "uk"]
        )
        self.assertEqual(args.model, "large-v3-turbo")
        self.assertTrue(wizard)
        self.assertTrue(target.is_dir())
        self.assertEqual((args.device, args.threads, args.speakers, args.language),
                         ("cpu", 1, 2, "uk"))
        self.assertEqual(args.result, target / "meeting with spaces.txt")
        self.assertEqual(args.labeled, target / "meeting with spaces.speakers.txt")

    def test_turbo_download_and_cache(self):
        args, wizard = self.parse(str(self.video), "--model", "large-v3-turbo", "--yes")
        self.assertNotEqual(tr.cache_dir(self.video, "auto", args.model), tr.cache_dir(self.video, "auto"))
        self.assertIn("preprocessor_config.json", tr.MODELS[tr.TURBO])
        with patch.object(tr, "packages_needed", return_value=({}, {})), \
             patch.object(tr, "cached_model", side_effect=[(None, tr.MODELS[tr.TURBO]), (self.root, {})]), \
             patch.object(tr, "token_for_download", return_value=False), \
             patch.object(tr, "run_worker") as worker, redirect_stdout(io.StringIO()):
            self.assertEqual(tr.prepare(args, wizard, True), {tr.TURBO: self.root})
        self.assertEqual(worker.call_args.args[1]["models"], {tr.TURBO: (None, tr.MODELS[tr.TURBO])})

    def test_large_v3_cli_uses_its_own_cache_and_required_files(self):
        args, wizard = self.parse(str(self.video), "--model", "large-v3", "--yes")
        self.assertEqual(args.model, "large-v3")
        self.assertEqual(tr.WHISPER_MODELS[args.model], tr.LARGE)
        self.assertGreater(tr.MODELS[tr.LARGE]["model.bin"], 3_000_000_000)
        self.assertNotEqual(tr.cache_dir(self.video, "auto", args.model),
                            tr.cache_dir(self.video, "auto", "large-v3-turbo"))
        with patch.object(tr, "packages_needed", return_value=({}, {})), \
             patch.object(tr, "cached_model", side_effect=[(None, tr.MODELS[tr.LARGE]), (self.root, {})]), \
             patch.object(tr, "token_for_download", return_value=False), \
             patch.object(tr, "run_worker") as worker, redirect_stdout(io.StringIO()):
            self.assertEqual(tr.prepare(args, wizard, True), {tr.LARGE: self.root})
        self.assertEqual(worker.call_args.args[1]["models"], {tr.LARGE: (None, tr.MODELS[tr.LARGE])})

    def test_model_cache_partial_download_pins_revision_and_obeys_limit_and_offline(self):
        repo = tr.LARGE
        snapshot = tr.HUB / ("models--" + repo.replace("/", "--")) / "snapshots" / ("a" * 40)
        snapshot.mkdir(parents=True)
        (snapshot / "config.json").write_bytes(b"existing")
        missing = {name: size for name, size in tr.MODELS[repo].items() if name != "config.json"}
        before = model_cache.inspect(repo)
        self.assertEqual(before, model_cache.Model(snapshot, sum(tr.MODELS[repo].values()),
                                                  sum(missing.values()), True))

        def download_file(repo_id, filename, cache_dir, revision, token, **kwargs):
            self.assertEqual(repo_id, repo)
            self.assertEqual(cache_dir, tr.HUB)
            self.assertEqual(revision, snapshot.name)
            self.assertEqual(token, "fixture_token")
            target = snapshot / filename
            target.write_bytes(b"fixture")
            return str(target)

        downloader = Mock(side_effect=download_file)
        module = SimpleNamespace(hf_hub_download=downloader)
        # Сам тест не залежить від установлених пакетів розпізнавання.
        progress_module = SimpleNamespace(tqdm=type("FixtureProgress", (), {}))
        with patch.dict(sys.modules, {"huggingface_hub": module, "tqdm": SimpleNamespace(auto=progress_module),
                                      "tqdm.auto": progress_module}), \
             patch.dict(os.environ, {"HF_HUB_OFFLINE": "0"}), \
             patch.object(tr, "token_for_download", return_value="fixture_token") as token, \
             redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit):
                model_cache.download(repo, before.missing - 1)
            with patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}), self.assertRaises(SystemExit):
                model_cache.download(repo, before.missing)
            downloader.assert_not_called()
            token.assert_not_called()
            model_cache.download(repo, before.missing)
        self.assertEqual([invocation.kwargs["filename"] for invocation in downloader.call_args_list],
                         list(missing))
        self.assertEqual((snapshot / "config.json").read_bytes(), b"existing")
        self.assertEqual(model_cache.inspect(repo).missing, 0)

    def test_model_cache_removal_conflict_and_active_guard(self):
        repo = tr.LARGE
        snapshot = tr.HUB / ("models--" + repo.replace("/", "--")) / "snapshots/revision"
        snapshot.mkdir(parents=True)
        weights = snapshot / "model.bin"
        weights.write_bytes(b"fixture")
        unknown = snapshot / "notes.txt"
        unknown.write_bytes(b"unrelated")
        other = tr.HUB / ("models--" + tr.TURBO.replace("/", "--")) / "snapshots/revision/model.bin"
        other.parent.mkdir(parents=True)
        other.write_bytes(b"another model")
        plan = model_cache.removal_plan(repo, snapshot)
        with host.model_guard(tr.HUB):
            with self.assertRaises(ValueError):
                model_cache.remove(repo, snapshot, plan)
        self.assertTrue(weights.exists())
        weights.write_bytes(b"updated after confirmation")
        with self.assertRaisesRegex(ValueError, "Файлы изменились"):
            model_cache.remove(repo, snapshot, plan)
        self.assertEqual(weights.read_bytes(), b"updated after confirmation")
        model_cache.remove(repo, snapshot, model_cache.removal_plan(repo, snapshot))
        self.assertFalse(weights.exists())
        self.assertEqual(unknown.read_bytes(), b"unrelated")
        self.assertEqual(other.read_bytes(), b"another model")
        self.assertEqual(tr.cached_model(repo), (None, tr.MODELS[repo]))

    def test_model_cache_removal_preserves_shared_blobs_and_rejects_external_links(self):
        if host.WINDOWS:
            self.skipTest("Фікстура символьних посилань")
        repo = tr.LARGE
        root = tr.HUB / ("models--" + repo.replace("/", "--"))
        snapshot = root / "snapshots/first"
        sibling = root / "snapshots/second"
        snapshot.mkdir(parents=True)
        sibling.mkdir()
        blobs = root / "blobs"
        blobs.mkdir()
        shared = blobs / ("a" * 40)
        exclusive = blobs / ("b" * 64)
        shared.write_bytes(b"shared")
        exclusive.write_bytes(b"exclusive")
        (snapshot / "config.json").symlink_to(Path("../../blobs") / shared.name)
        (sibling / "config.json").symlink_to(Path("../../blobs") / shared.name)
        (snapshot / "model.bin").symlink_to(Path("../../blobs") / exclusive.name)
        outside = self.root / "private.bin"
        outside.write_bytes(b"outside cache")
        suspicious = snapshot / "tokenizer.json"
        suspicious.symlink_to(outside)
        with self.assertRaises(ValueError):
            model_cache.removal_plan(repo, snapshot)
        self.assertEqual(outside.read_bytes(), b"outside cache")
        self.assertTrue(exclusive.exists())
        suspicious.unlink()
        model_cache.remove(repo, snapshot, model_cache.removal_plan(repo, snapshot))
        self.assertFalse(os.path.lexists(snapshot / "model.bin"))
        self.assertFalse(os.path.lexists(snapshot / "config.json"))
        self.assertFalse(exclusive.exists())
        self.assertEqual(shared.read_bytes(), b"shared")
        self.assertEqual((sibling / "config.json").read_bytes(), b"shared")
        self.assertEqual(outside.read_bytes(), b"outside cache")

    def test_fragment_worker_actual_device_and_precision(self):
        wav = self.root / "fragment.wav"
        for requested, devices, actual in (
                ("cuda", 0, "cuda"), ("cpu", 1, "cpu"),
                ("auto", 1, "cuda"), ("auto", 0, "cpu"),
                ("auto", RuntimeError("driver unavailable"), "cpu")):
            with self.subTest(requested=requested, devices=devices):
                transcribe = Mock(return_value=([], None))
                whisper = Mock(return_value=SimpleNamespace(transcribe=transcribe))
                count = Mock(side_effect=devices) if isinstance(devices, Exception) else Mock(return_value=devices)
                with patch.dict(sys.modules, {"faster_whisper": SimpleNamespace(WhisperModel=whisper),
                                              "ctranslate2": SimpleNamespace(get_cuda_device_count=count)}), \
                     patch.object(tr, "cached_model", return_value=(self.root, {})) as cached, \
                     patch.object(tr, "read_terms", return_value=[]), redirect_stdout(io.StringIO()) as out:
                    tr.recognize_fragment(dict(wav=str(wav), left=0, threads=2, model="large-v3",
                                               language="uk", device=requested))
                cached.assert_called_once_with(tr.LARGE)
                whisper.assert_called_once_with(str(self.root.resolve()), device=actual, cpu_threads=2,
                                                compute_type="float16" if actual == "cuda" else "int8",
                                                local_files_only=True)
                self.assertEqual(wav.with_suffix(".device").read_text(encoding="ascii"), actual)
                self.assertEqual(json.loads(out.getvalue()), [])
                if requested == "auto":
                    count.assert_called_once()
                else:
                    count.assert_not_called()

    def test_confirmation_aliases(self):
        for expected, answers in [(True, ("Д", "да", "Y", "yes", "+", "1")),
                                  (False, ("Н", "нет", "N", "no", "-", "0", ""))]:
            for answer in answers:
                with self.subTest(answer=answer), patch("builtins.input", side_effect=["?", answer]):
                    self.assertIs(tr.confirm("Продолжить?"), expected)

    def test_progress_updates_estimates(self):
        with patch.object(tr.time, "monotonic", side_effect=[210, 310, 3910]), redirect_stdout(io.StringIO()) as out:
            tr.progress(1, 19, 10)
            tr.progress(2, 19, 10)
            tr.progress(19, 19, 10)
        first, second, last = out.getvalue().splitlines()
        self.assertIn("прошло 00:03:20 • осталось ~01:00:00 • весь этап ~01:03:20", first)
        self.assertIn("осталось ~00:42:30 • весь этап ~00:47:30", second)
        self.assertIn("осталось ~00:00:00", last)

    def test_paths_and_windows_dialog(self):
        tokens = {"HF_TOKEN": "dummy_test_token", "HUGGING_FACE_HUB_TOKEN": "legacy_test_token"}
        with patch.object(host, "WINDOWS", False), patch.dict(os.environ, tokens), \
             patch.object(tr.shutil, "which", return_value="/usr/bin/wslpath"), \
             patch.object(tr.subprocess, "check_output", return_value=str(self.video) + "\r\n") as command:
            windows = r"C:\Meeting Folder\file.wav"
            self.assertEqual(tr.local_path('"' + windows + '"'), self.video)
            command.assert_called_once_with(["wslpath", "-u", windows], text=True, env=tr.clean_env())
            self.assertTrue(tokens.keys().isdisjoint(command.call_args.kwargs["env"]))
        self.assertEqual(tr.local_path("'" + str(self.video) + "'"), self.video)
        with patch.dict(os.environ, tokens), patch("builtins.input", return_value=""), \
             patch.object(tr.shutil, "which", return_value="/usr/bin/powershell.exe"), \
             patch.object(tr.subprocess, "check_output", return_value=str(self.video)) as command:
            self.assertEqual(tr.select_video(), str(self.video))
            self.assertIn("-STA", command.call_args.args[0])
            self.assertTrue(tokens.keys().isdisjoint(command.call_args.kwargs["env"]))
            command.return_value = ""
            with self.assertRaises(SystemExit) as error:
                tr.select_video()
            self.assertEqual(error.exception.code, 0)

    def test_windows_media_and_cuda_paths(self):
        media_tools = self.root / "Media Tools"
        media_tools.mkdir()
        executable = media_tools / "ffmpeg.exe"
        executable.touch()
        venv = self.root / "Recognition"
        cuda = venv / "Lib/site-packages/nvidia/cublas/bin"
        cuda.mkdir(parents=True)
        with patch.object(host, "WINDOWS", True), patch.object(tr, "VENV", venv), \
             patch.dict(os.environ, {"VIDEO_TRANSCRIBER_FFMPEG_DIR": str(media_tools), "PATH": "original"}), \
             patch.object(tr.shutil, "which") as which, patch.object(tr.subprocess, "check_output") as output:
            self.assertEqual(host.python_in(venv), venv / "Scripts/python.exe")
            self.assertEqual(host.media_tool("ffmpeg"), str(executable))
            self.assertIsNone(host.executable("ffprobe"))
            self.assertEqual(tr.runtime_env()["PATH"], os.pathsep.join([str(cuda), "original"]))
            self.assertEqual(tr.local_path('"' + str(self.video) + '"'), self.video)
            which.assert_not_called()
            output.assert_not_called()
        with patch.object(host, "WINDOWS", True), patch.object(os.path, "relpath", side_effect=ValueError):
            self.assertEqual(host.display_path(r"D:\Video\clip.wav", r"C:\Output"), r"D:\Video\clip.wav")

    def test_windows_media_tool_pair_discovery(self):
        program_files = self.root / "Program Files"
        krita = program_files / "Krita (x64)" / "bin"
        streamer = program_files / "Virtual Desktop Streamer"
        path_dir = self.root / "PATH"
        override = self.root / "Media Tools"
        names = ("ffmpeg", "ffprobe")

        def pair(directory):
            return tuple(str(directory / (name + ".exe")) for name in names)

        for directory in (krita, streamer, path_dir, override):
            directory.mkdir(parents=True)
            for filename in pair(directory):
                Path(filename).touch()
        path_tools = dict(zip((name + ".exe" for name in names), pair(path_dir)))
        with patch.object(host, "WINDOWS", True), \
             patch.dict(os.environ, {"ProgramFiles": str(program_files), "VIDEO_TRANSCRIBER_FFMPEG_DIR": ""}), \
             patch.object(host.shutil, "which", side_effect=path_tools.get):
            self.assertEqual(tuple(host.executable(name) for name in names), pair(path_dir))
            with patch.dict(os.environ, {"VIDEO_TRANSCRIBER_FFMPEG_DIR": str(override)}):
                self.assertEqual(tuple(host.executable(name) for name in names), pair(override))
            path_tools["ffprobe.exe"] = None
            self.assertEqual(tuple(host.executable(name) for name in names), pair(krita))
            (krita / "ffprobe.exe").unlink()
            self.assertEqual(tuple(host.executable(name) for name in names), pair(streamer))
            (streamer / "ffmpeg.exe").unlink()
            self.assertEqual(tuple(host.executable(name) for name in names), (pair(path_dir)[0], None))
            path_tools["ffmpeg.exe"] = None
            self.assertEqual(tuple(host.executable(name) for name in names), (None, None))

    def test_options_protect_existing_result_and_validate_speakers(self):
        output = self.root / "meeting with spaces.txt"
        output.write_text("existing", encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "Файл уже существует"):
            self.parse(str(self.video), "--yes")
        self.assertEqual(output.read_text(encoding="utf-8"), "existing")
        args, wizard = self.parse(str(self.video), "--overwrite", "--speakers", "--device", "cuda", gpu=True)
        self.assertFalse(wizard)
        self.assertEqual(args.speakers, 0)
        self.assertEqual(args.device, "cuda")
        for invalid in ("0", "-1", "other"):
            with self.subTest(value=invalid), self.assertRaises(argparse.ArgumentTypeError):
                tr.speakers_count(invalid)

    def test_probe_rejects_absent_audio_and_invalid_duration(self):
        for info in (
            {"streams": [{"codec_type": "video"}], "format": {"duration": "2"}},
            {"streams": [{"codec_type": "audio"}], "format": {"duration": "nan"}},
            {"streams": [{"codec_type": "audio"}], "format": {}},
        ):
            with self.subTest(info=info), \
                 patch.object(tr.subprocess, "check_output", return_value=json.dumps(info)), \
                 self.assertRaises(SystemExit):
                tr.probe(self.video)
        with self.assertRaisesRegex(SystemExit, "Файл не найден"):
            tr.probe(self.root / "nonexistent.wav")

    def test_external_media_and_gpu_commands_exclude_tokens(self):
        tokens = {"HF_TOKEN": "dummy_test_token", "HUGGING_FACE_HUB_TOKEN": "legacy_test_token"}
        media = {"streams": [{"codec_type": "audio"}], "format": {"duration": "2"}}
        with patch.dict(os.environ, tokens), \
             patch.object(tr.subprocess, "check_output", side_effect=[json.dumps(media), "GPU, 1000"]) as output, \
             patch.object(tr.subprocess, "run") as run, \
             patch.object(tr, "local_check", return_value="1"), redirect_stdout(io.StringIO()):
            self.assertEqual(tr.probe(self.video), 2)
            self.assertTrue(tr.gpu_available())
            tr.extract(self.video, 0, self.root / "audio.wav")
        for call in [*output.call_args_list, *run.call_args_list]:
            self.assertTrue(tokens.keys().isdisjoint(call.kwargs["env"]))

    def test_traffic_estimate_precedes_installation_and_refusal(self):
        args = self.args(device="cuda", speakers=2)
        missing = {tr.WHISPER: (None, tr.MODELS[tr.WHISPER]),
                   tr.SPEAKER: (None, tr.MODELS[tr.SPEAKER])}
        log = io.StringIO()
        with patch.object(tr, "packages_needed", return_value=({"python-package": 100}, {"cuda": 500})), \
             patch.object(tr, "cached_model", side_effect=missing.__getitem__), \
             patch.object(tr, "confirm", return_value=False) as confirm, \
             patch.object(tr, "install") as install, \
             patch.object(tr, "run_worker") as worker, \
             patch.object(tr, "token_for_download") as token, redirect_stdout(log):
            with self.assertRaises(SystemExit) as error:
                tr.prepare(args, True, True)
        self.assertEqual(error.exception.code, 0)
        confirm.assert_called_once_with("Продолжить?")
        install.assert_not_called()
        worker.assert_not_called()
        token.assert_not_called()
        expected = 600 + sum(sum(files.values()) for _, files in missing.values()) / 1e6
        self.assertIn(f"Итого ориентировочно {expected:.3f} МБ", log.getvalue())
        self.assertIn("неизвестные зависимости", log.getvalue())

    def test_pip_lines_reads_cr_without_waiting_for_lf_and_preserves_partial_utf8(self):
        stream = Mock(spec=io.BytesIO)
        bar = "━━ 1.2/4.0 MB".encode()
        stream.read1.side_effect = [
            b"Downloading wheel-1.0.whl (4.0 MB)\r",
            b"\n" + bar[:2],
            bar[2:] + b"\rProgress 1200000 of 4000000\n\nUsing cache",
            b"d other.whl", b"",
        ]
        lines = tr.pip_lines(stream)
        self.assertEqual(next(lines), "Downloading wheel-1.0.whl (4.0 MB)")
        stream.read1.assert_called_once_with(8192)
        self.assertEqual(list(lines), [
            "━━ 1.2/4.0 MB", "Progress 1200000 of 4000000", "Using cached other.whl",
        ])

    def test_pip_raw_progress_resets_on_package_change_and_handles_unknown_total(self):
        lines = [
            "Collecting nvidia-cublas-cu12>=12",
            "Downloading nvidia_cublas_cu12-12.1-py3-none-win_amd64.whl (590.0 MB)",
            "Progress 100000000 of 590000000",
            "Progress 100000000 of 590000000",
            "Progress 590000000 of 590000000",
            "Using cached another_package-1.0-py3-none-any.whl (3.5 MB)",
            "Progress 123 of 456",
            "Downloading next_package-2.0.whl",
            "Progress 12000 of 0",
            "Progress 20000 of 0",
            "Installing collected packages: another-package, next-package, nvidia-cublas-cu12",
            "Progress 10000 of 20000",
        ]
        with patch.object(tr.time, "monotonic", side_effect=[10, 12, 15, 20, 21, 22]):
            events = list(tr.pip_events(lines))
        self.assertEqual(events, [
            dict(action="collect", package="nvidia-cublas-cu12", total=None),
            dict(action="download", package="nvidia_cublas_cu12", total=590000000),
            dict(action="download", package="nvidia_cublas_cu12", done=100000000,
                 total=590000000, elapsed=2, speed=50000000),
            dict(action="download", package="nvidia_cublas_cu12", done=590000000,
                 total=590000000, elapsed=5, speed=118000000),
            dict(action="cache", package="another_package", total=3500000),
            dict(action="download", package="next_package", total=None),
            dict(action="download", package="next_package", done=12000,
                 total=None, elapsed=1, speed=12000),
            dict(action="download", package="next_package", done=20000,
                 total=None, elapsed=2, speed=10000),
            dict(action="install", package="another-package, next-package …"),
        ])

    def test_pip_rich_progress_and_installation_without_arbitrary_text(self):
        stream = io.BytesIO((
            "Collecting package[extra]==1.0\r\n"
            "Downloading package-1.0.whl (2.0 GB)\n"
            "\x1b[?25l\x1b[32m━━━\x1b[0m 512.0 kB/2.0 GB 4.0 MB/s eta 0:00:01\r"
            "━━━ 1.2/2.0 GB 5.0 MB/s eta 0:00:02\r"
            "Downloading unnamed-1.0.whl\n"
            "━━━ 120 kB 60 kB/s\r"
            "Downloading https://fixture:private@example.invalid/wheel.whl?secret=1\n"
            "ERROR: fixture private output\n"
            "Installing collected packages: package, unnamed\n"
            "━━━ 1/2 [package]\r━━━ 1/2 [package]\r━━━ 2/2 [unnamed]\n"
            "Successfully installed package-1.0 unnamed-1.0"
        ).encode())
        with patch.object(tr.time, "monotonic", side_effect=[1, 2, 3, 4, 6, 7]):
            events = list(tr.pip_events(tr.pip_lines(stream)))
        self.assertEqual(events, [
            dict(action="collect", package="package", total=None),
            dict(action="download", package="package", total=2000000000),
            dict(action="download", package="package", done=512000,
                 total=2000000000, speed=4000000, elapsed=1),
            dict(action="download", package="package", done=1200000000,
                 total=2000000000, speed=5000000, elapsed=2),
            dict(action="download", package="unnamed", total=None),
            dict(action="download", package="unnamed", done=120000,
                 total=None, speed=60000, elapsed=2),
            dict(action="download", package="", total=None),
            dict(action="install", package="package, unnamed"),
            dict(action="install", package="package"),
            dict(action="install", package="unnamed"),
        ])

    def test_pip_direct_url_uses_collected_name_only_for_next_file(self):
        events = list(tr.pip_events([
            "Collecting demo==1",
            "Downloading http://localhost/private/demo-1-py3-none-any.whl.metadata?secret=1",
            "Collecting second==1",
            "Downloading http://localhost/private/second-1-py3-none-any.whl.metadata",
            "Downloading http://localhost/private/demo-1-py3-none-any.whl (4.0 MB)",
            "Progress 1000 of 4000000",
            "Downloading https://localhost/private/other.whl",
        ]))
        self.assertEqual([event["package"] for event in events],
                         ["demo", "demo", "second", "second", "demo", "demo", ""])
        self.assertNotIn("private", str(events))

    def test_cli_pip_keeps_normal_terminal_output(self):
        tr.PYTHON.parent.mkdir(parents=True)
        tr.PYTHON.touch()
        (tr.PYTHON.parent / ("pip.exe" if host.WINDOWS else "pip")).touch()
        packages = {"fixture-package>=1": 10}
        options = ["--only-binary=:all:"] if host.WINDOWS else []
        command = [str(tr.PYTHON), "-m", "pip", "--disable-pip-version-check", "install",
                   *options, *packages]
        with patch.object(tr, "CHANNEL", None), patch.object(tr.subprocess, "run") as run, \
             patch.object(tr.subprocess, "Popen") as popen:
            tr.install(packages)
        run.assert_called_once_with(command, check=True, env=tr.runtime_env())
        popen.assert_not_called()

    def test_gui_pip_probes_progress_mode_and_preserves_install_failure(self):
        packages = {"fixture-package>=1": 10}
        for windows, probe_code, mode, result_code in ((False, 0, "raw", 0), (True, 2, "on", 3)):
            with self.subTest(windows=windows, mode=mode), patch.object(host, "WINDOWS", windows):
                python = host.python_in(tr.VENV)
                python.parent.mkdir(parents=True)
                python.touch()
                (python.parent / ("pip.exe" if windows else "pip")).touch()
                options = ["--only-binary=:all:"] if windows else []
                base = [str(python), "-m", "pip", "--disable-pip-version-check", "install"]
                process = MagicMock()
                process.__enter__.return_value = process
                process.wait.return_value = process.returncode = result_code
                process.args = [*base, "--progress-bar", mode, *options, *packages]
                process.stdout = io.BytesIO(b"Using cached fixture_package-1.0.whl (10.0 MB)\r\n")
                channel = io.BytesIO()
                with patch.object(tr, "PYTHON", python), patch.object(tr, "CHANNEL", channel), \
                     patch.object(tr.subprocess, "run", return_value=SimpleNamespace(returncode=probe_code)) as run, \
                     patch.object(tr.subprocess, "Popen", return_value=process) as popen:
                    if result_code:
                        with self.assertRaises(subprocess.CalledProcessError) as error:
                            tr.install(packages)
                        self.assertEqual(error.exception.returncode, result_code)
                    else:
                        tr.install(packages)
                self.assertEqual(run.call_count, 1)
                self.assertEqual(run.call_args.args[0], [*base, "--progress-bar", "raw", "--help"])
                self.assertEqual(run.call_args.kwargs["stdout"], subprocess.DEVNULL)
                self.assertEqual(run.call_args.kwargs["stderr"], subprocess.DEVNULL)
                popen.assert_called_once()
                self.assertEqual(popen.call_args.args[0], process.args)
                self.assertEqual(popen.call_args.kwargs["stdout"], subprocess.PIPE)
                self.assertEqual(popen.call_args.kwargs["stderr"], subprocess.STDOUT)
                env = popen.call_args.kwargs["env"]
                self.assertEqual(env["PYTHONUNBUFFERED"], "1")
                self.assertEqual(env["PYTHONIOENCODING"], "utf-8")
                if mode == "on":
                    self.assertEqual(env["FORCE_COLOR"], "1")
                self.assertEqual(json.loads(channel.getvalue()),
                                 dict(event="pip", action="cache", package="fixture_package", total=10000000))

    def test_cached_model_selects_snapshot_with_least_missing_bytes(self):
        with patch.object(tr, "HUB", self.root):
            snapshots = self.root / ("models--" + tr.WHISPER.replace("/", "--")) / "snapshots"
            old = snapshots / "old"
            best = snapshots / "best"
            old.mkdir(parents=True)
            best.mkdir()
            (old / "config.json").write_bytes(b"config")
            (best / "model.bin").write_bytes(b"weights")
            (best / "tokenizer.json").touch()
            path, missing = tr.cached_model(tr.WHISPER)
            self.assertEqual(path, best)
            self.assertEqual(set(missing), set(tr.MODELS[tr.WHISPER]) - {"model.bin"})
            for name in missing:
                (best / name).write_bytes(b"cached")
            self.assertEqual(tr.cached_model(tr.WHISPER), (best, {}))

    def test_offline_missing_dependencies_stops_before_install(self):
        args = self.args(offline=True, yes=True)
        for packages, model in [({}, (None, tr.MODELS[tr.WHISPER])),
                                ({"python-package": 100}, (self.root, {}))]:
            with self.subTest(packages=packages), \
                 patch.object(tr, "packages_needed", return_value=(packages, {})), \
                 patch.object(tr, "cached_model", return_value=model), \
                 patch.object(tr, "install") as install, patch.object(tr, "run_worker") as worker, \
                 patch.object(tr, "token_for_download") as token, \
                 redirect_stdout(io.StringIO()), self.assertRaisesRegex(SystemExit, "Автономный режим"):
                tr.prepare(args, False, True)
            install.assert_not_called()
            worker.assert_not_called()
            token.assert_not_called()

    def test_prepare_downloads_only_missing_models_after_consent(self):
        args = self.args(speakers=2)
        missing = {tr.ONNX: tr.MODELS[tr.SPEAKER][tr.ONNX]}
        with patch.object(tr, "packages_needed", return_value=({"speaker-package": 1}, {})), \
             patch.object(tr, "cached_model", side_effect=[
                 (self.root, {}), (None, missing), (self.root, {}), (self.root, {})
             ]), patch.object(tr, "confirm", return_value=True), \
             patch.object(tr, "token_for_download", return_value="dummy_test_token"), \
             patch.object(tr, "install") as install, patch.object(tr, "run_worker") as worker, \
             redirect_stdout(io.StringIO()):
            self.assertEqual(tr.prepare(args, True, True),
                             {tr.WHISPER: self.root, tr.SPEAKER: self.root})
        install.assert_called_once_with({"speaker-package": 1})
        worker.assert_called_once_with("download", {
            "models": {tr.SPEAKER: (None, missing)}, "token": "dummy_test_token"
        })

    def test_offline_cuda_library_fallback(self):
        args = self.args(device="cuda", offline=True, yes=True)
        with patch.object(tr, "packages_needed", return_value=({}, {"cuda-lib": 500})), \
             patch.object(tr, "cached_model", return_value=(self.root, {})), \
             patch.object(tr, "install") as install, patch.object(tr, "run_worker") as worker, \
             redirect_stdout(io.StringIO()):
            self.assertEqual(tr.prepare(args, False, True), {tr.WHISPER: self.root})
        self.assertEqual(args.device, "cpu")
        install.assert_not_called()
        worker.assert_not_called()

    def test_cuda_install_failure_still_uses_cpu(self):
        args = self.args(device="cuda", yes=True)
        with patch.object(tr, "packages_needed", return_value=({}, {"cuda-lib": 500})), \
             patch.object(tr, "cached_model", return_value=(self.root, {})), \
             patch.object(tr, "install", side_effect=subprocess.CalledProcessError(1, "pip")), \
             redirect_stdout(io.StringIO()):
            tr.prepare(args, False, True)
        self.assertEqual(args.device, "cpu")

    @unittest.skipIf(host.WINDOWS, "Перевірка POSIX-дозволів токена")
    def test_token_priority_permissions_and_saved_mode(self):
        token_path = self.root / "config" / "hf_token"
        with patch.object(tr, "TOKEN", token_path), patch.dict(os.environ, {}, clear=True), \
             redirect_stdout(io.StringIO()):
            self.assertFalse(tr.token_for_download(False))
            with patch.object(tr, "confirm", side_effect=[True, True]), \
                 patch.object(tr.getpass, "getpass", return_value="dummy_test_token"):
                self.assertEqual(tr.token_for_download(True), "dummy_test_token")
            self.assertEqual(token_path.stat().st_mode & 0o777, 0o600)
            self.assertEqual(tr.token_for_download(False), "dummy_test_token")
            token_path.chmod(0o644)
            self.assertFalse(tr.token_for_download(False))
            with patch.dict(os.environ, {"HF_TOKEN": "dummy_environment", "HUGGING_FACE_HUB_TOKEN": "other"}):
                self.assertEqual(tr.token_for_download(False), "dummy_environment")
                env = tr.runtime_env(2)
                self.assertNotIn("HF_TOKEN", env)
                self.assertNotIn("HUGGING_FACE_HUB_TOKEN", env)
                self.assertEqual(env["HF_HUB_DISABLE_IMPLICIT_TOKEN"], "1")

    def test_windows_token_encrypted_on_consent_and_decrypted_on_read(self):
        token_path = self.root / "config/hf_token.dpapi"
        token = "dummy_dpapi_token"
        protected = "SYNTHETIC_PROTECTED_VALUE"
        with patch.object(tr, "TOKEN", token_path), patch.object(host, "WINDOWS", True), \
             patch.dict(os.environ, {}, clear=True), patch.object(host, "protect_token") as protect, \
             patch.object(tr.getpass, "getpass", return_value=token), redirect_stdout(io.StringIO()) as out:
            with patch.object(tr, "confirm", side_effect=[True, False]):
                self.assertEqual(tr.token_for_download(True), token)
            protect.assert_not_called()
            self.assertFalse(token_path.exists())
            protect.return_value = protected
            with patch.object(tr, "confirm", side_effect=[True, True]):
                self.assertEqual(tr.token_for_download(True), token)
            self.assertEqual(token_path.read_text(encoding="ascii"), protected)
            protect.return_value = token
            self.assertEqual(tr.token_for_download(False), token)
            self.assertEqual(protect.call_args_list, [call(token), call(protected, decrypt=True)])
            protect.side_effect = OSError("fixture decryption failure")
            self.assertFalse(tr.token_for_download(False))
        self.assertNotIn(token, out.getvalue())

    def test_worker_download_token_is_passed_via_stdin(self):
        data = {"token": "dummy_test_token", "models": {}}
        tokens = {"HF_TOKEN": "dummy_test_token", "HUGGING_FACE_HUB_TOKEN": "legacy_test_token"}
        with patch.dict(os.environ, tokens, clear=True), \
             patch.object(tr.subprocess, "run") as run:
            tr.run_worker("download", data)
            self.assertNotIn(data["token"], run.call_args.args[0])
            self.assertTrue(tokens.keys().isdisjoint(run.call_args.kwargs["env"]))
            self.assertEqual(json.loads(run.call_args.kwargs["input"]), data)
            tr.run_worker("recognize", {})
            self.assertEqual(run.call_args.kwargs["env"]["HF_HUB_OFFLINE"], "1")
            self.assertTrue(tokens.keys().isdisjoint(run.call_args.kwargs["env"]))

    def test_windows_worker_receives_pipe_and_log_without_inherited_descriptors(self):
        token = "dummy_worker_token"
        channel = Mock()
        log_path = self.root / "worker-log.jsonl"
        with log_path.open("a", encoding="utf-8") as log, patch.object(tr, "LOG", log), \
             patch.object(tr, "CHANNEL", channel), patch.object(host, "WINDOWS", True), \
             patch.dict(os.environ, {"HF_TOKEN": token}), patch.object(subprocess, "run") as run:
            tr.run_worker("download", {"token": token, "models": {}})
        self.assertEqual(json.loads(run.call_args.kwargs["input"]), {
            "token": token, "models": {}, "log_path": str(log_path), "pipe_events": True,
        })
        self.assertNotIn("pass_fds", run.call_args.kwargs)
        self.assertIs(run.call_args.kwargs["stdout"], channel.output)
        self.assertNotIn(token, " ".join(run.call_args.args[0]))
        self.assertNotIn("HF_TOKEN", run.call_args.kwargs["env"])
        self.assertNotIn(token, log_path.read_text(encoding="utf-8"))
        self.assertNotIn(token, str(channel.write.call_args_list))

    @unittest.skipIf(host.WINDOWS, "Перевірка успадкування POSIX-дескрипторів")
    def test_debug_worker_inherits_log_descriptor_without_logging_job(self):
        data = {"token": "dummy_debug_worker_token", "video": str(self.video), "models": {}}
        with patch.dict(os.environ, {"HF_TOKEN": data["token"]}), redirect_stdout(io.StringIO()):
            tr.start_log()
            try:
                with patch.object(tr.subprocess, "run") as run:
                    tr.run_worker("download", data)
                call = run.call_args
                descriptor = tr.LOG.fileno()
                self.assertEqual(call.kwargs["pass_fds"], (descriptor,))
                self.assertEqual(json.loads(call.kwargs["input"]), dict(data, log_fd=descriptor))
                self.assertNotIn("HF_TOKEN", call.kwargs["env"])
                raw = Path(tr.LOG.name).read_text(encoding="utf-8")
                self.assertNotIn(data["token"], raw)
                self.assertNotIn(data["video"], raw)
                self.assertEqual([json.loads(line)["event"] for line in raw.splitlines()],
                                 ["start", "worker_start", "worker_end"])
            finally:
                tr.LOG.close()
                tr.LOG = None

    def test_recognize_skips_existing_fragments(self):
        folder = tr.cache_dir(self.video, "auto")
        folder.mkdir(parents=True)
        first = folder / "000000.json"
        second = folder / "000600.json"
        self.write_words(first, (0, 1, "existing", 0))
        previous = first.read_bytes()
        job = dict(device="cpu", model=str(self.root), threads=1, language="auto",
                   video=str(self.video), parts=[(0, str(first)), (600, str(second))])

        def extract(video, start, wav):
            self.assertEqual(start, 600)
            wav.write_bytes(b"audio" * 30)
            return 595

        def transcribe(*args, **kwargs):
            self.assertTrue(kwargs["word_timestamps"])
            self.assertEqual(kwargs["initial_prompt"], tr.PROMPT)
            self.assertTrue(kwargs["multilingual"])
            return iter([
                SimpleNamespace(start=0, end=1, text="Overlap", words=[
                    SimpleNamespace(start=0, end=1, word="Overlap")]),
                SimpleNamespace(start=6, end=7, text=" Valid ", words=[
                    SimpleNamespace(start=6, end=7, word=" Valid ", probability=0)]),
                SimpleNamespace(start=8, end=9, text="Fallback", words=[]),
            ]), None

        def model(*args, **kwargs):
            self.assertTrue(kwargs["local_files_only"])
            return SimpleNamespace(transcribe=transcribe)

        module = SimpleNamespace(WhisperModel=model)
        with patch.dict(sys.modules, {"faster_whisper": module}), \
             patch.object(tr, "extract", side_effect=extract) as mocked_extract, \
             redirect_stdout(io.StringIO()):
            tr.recognize(job)
        mocked_extract.assert_called_once()
        self.assertEqual(first.read_bytes(), previous)
        self.assertEqual(json.loads(second.read_text(encoding="utf-8")), [
            dict(start=595, end=596, text="Overlap", segment=0, probability=None),
            dict(start=601, end=602, text=" Valid ", segment=1, probability=0),
            dict(start=603, end=604, text="Fallback", segment=2, probability=None),
        ])

    def test_cache_keys_and_recognition_restart(self):
        folder = tr.cache_dir(self.video, "auto")
        self.assertNotEqual(folder, tr.cache_dir(self.video, "uk"))
        self.assertEqual(tr.CACHE_VERSION, "words-v2")
        self.video.write_bytes(b"new audio")
        self.assertNotEqual(folder, tr.cache_dir(self.video, "auto"))
        args = self.args(duration=601, speakers=1, device="cuda")
        folder = tr.cache_dir(self.video, "auto")
        with patch.object(tr, "CACHE_VERSION", "legacy"):
            old = tr.cache_dir(self.video, "auto")
        self.assertNotEqual(folder, old)
        old.mkdir(parents=True)
        old_file = old / "000000.txt"
        old_file.write_text("legacy transcript", encoding="utf-8")
        folder.mkdir(parents=True)
        first = folder / "000000.json"
        self.write_words(first, (0, 0.5, "Перша", 0), (0.5, 1, " фраза", 0))
        previous = first.read_bytes()
        devices = []

        def recognize(task, job, threads):
            self.assertEqual(task, "recognize")
            devices.append(job["device"])
            if job["device"] == "cuda":
                raise subprocess.CalledProcessError(1, "recognize")
            self.assertEqual(first.read_bytes(), previous)
            self.write_words(job["parts"][1][1], (600, 601, "Друга фраза", 0))

        with patch.object(tr, "options", return_value=(args, False)), \
             patch.object(tr, "prepare", return_value={tr.WHISPER: self.root}) as prepare, \
             patch.object(tr, "run_worker", side_effect=recognize), redirect_stdout(io.StringIO()):
            tr.main()
        prepare.assert_called_once_with(args, False, True)
        self.assertEqual(devices, ["cuda", "cpu"])
        self.assertEqual(args.result.read_text(encoding="utf-8").splitlines(),
                         ["[00:00:00.000 – 00:00:01.000] Перша фраза",
                          "[00:10:00.000 – 00:10:01.000] Друга фраза."])
        self.assertEqual(args.labeled.read_text(encoding="utf-8").count("Собеседник 1:"), 2)
        self.assertEqual(old_file.read_text(encoding="utf-8"), "legacy transcript")

    def test_cached_transcript_diarization_gpu_fallback(self):
        args = self.args(speakers=2, device="cuda")
        folder = tr.cache_dir(self.video, args.language)
        folder.mkdir(parents=True)
        self.write_words(folder / "000000.json", (0, 1, "First", 0),
                         (1, 2, " Second", 0), (2, 3, " Third", 0))
        devices = []

        def diarize(task, job, threads):
            self.assertEqual(task, "diarize")
            self.assertTrue(args.result.is_file())
            devices.append(job["device"])
            if job["device"] == "cuda":
                raise subprocess.CalledProcessError(1, "diarize")
            words = tr.load_words(job["parts"])
            tr.atomic_write(args.labeled, tr.render(words, [1, 2, 1]))

        with patch.object(tr, "options", return_value=(args, False)), \
             patch.object(tr, "prepare", return_value={tr.SPEAKER: self.root}) as prepare, \
             patch.object(tr, "run_worker", side_effect=diarize), redirect_stdout(io.StringIO()):
            tr.main()
        prepare.assert_called_once_with(args, False, False)
        self.assertEqual(devices, ["cuda", "cpu"])
        self.assertEqual(args.result.read_text(encoding="utf-8"),
                         "[00:00:00.000 – 00:00:03.000] First Second Third\n")
        self.assertEqual(args.labeled.read_text(encoding="utf-8").splitlines(), [
            "[00:00:00.000 – 00:00:01.000] Собеседник 1: First",
            "[00:00:01.000 – 00:00:02.000] Собеседник 2: Second",
            "[00:00:02.000 – 00:00:03.000] Собеседник 1: Third",
        ])

    def test_cluster_labels_in_first_appearance_order(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("Для перевірки групування потрібен numpy")
        vectors = [np.array(value, dtype=float) for value in [(0, 1), (1, 0), (0, 1), (1, 0)]]
        self.assertEqual(tr.cluster(vectors, 0), [1, 2, 1, 2])
        self.assertEqual(tr.cluster(vectors, 2), [1, 2, 1, 2])
        self.assertEqual(tr.cluster(vectors, 1), [1, 1, 1, 1])

    def test_stitch_preserves_one_copy_when_word_crosses_fragment_boundary(self):
        first = self.root / "000000.json"
        second = self.root / "000600.json"
        for first_time, second_time in [(599.85, 600.1), (600.05, 599.8)]:
            with self.subTest(first_time=first_time, second_time=second_time):
                self.write_words(first, (598, 598.4, "Left", 0),
                                 (first_time, first_time + 0.1, " boundary,", 0),
                                 (600.9, 601.1, " obsolete", 0))
                self.write_words(second, (598.3, 598.6, "ignored", 0),
                                 (second_time, second_time + 0.1, " Boundary", 0),
                                 (600.9, 601.1, " right", 0))
                words = tr.load_words([(0, first), (600, second)])
                self.assertEqual([word.text.strip() for word in words], ["Left", "boundary,", "right"])
                self.assertEqual([word.start for word in words], [598, first_time, 600.9])
                self.assertNotEqual(words[1].segment, words[2].segment)

    def test_stitch_without_matching_words_uses_fragment_boundary(self):
        first = self.root / "000000.json"
        second = self.root / "000600.json"
        self.write_words(first, (599, 599.4, "Left", 0), (600.2, 600.4, " Old", 0))
        self.write_words(second, (599.6, 599.9, "ignored", 0), (600.1, 600.3, " Right", 0))
        words = tr.load_words([(0, first), (600, second)])
        self.assertEqual([word.text.strip() for word in words], ["Left", "Right"])

    def test_stitch_aligns_repeated_words_as_sequence(self):
        first = self.root / "000000.json"
        second = self.root / "000600.json"
        self.write_words(first, (599.5, 599.7, "да", 0), (599.9, 600.1, " да", 0),
                         (600.3, 600.5, " снова", 0))
        self.write_words(second, (599.9, 600.1, "да", 0), (600.3, 600.5, " да", 0),
                         (600.7, 600.9, " снова", 0))
        words = tr.load_words([(0, first), (600, second)])
        self.assertEqual([word.text.strip() for word in words], ["да", "да", "снова"])

    def test_stitch_preserves_chronological_order_of_shifted_words(self):
        first = self.root / "000000.json"
        second = self.root / "000600.json"
        self.write_words(first, (599.5, 599.7, "раз", 0), (599.9, 600.1, " два", 0),
                         (600.3, 600.5, " три", 0))
        self.write_words(second, (598.9, 599.1, "раз", 0), (599.3, 599.5, " два", 0),
                         (599.7, 599.9, " три", 0))
        words = tr.load_words([(0, first), (600, second)])
        self.assertEqual([word.text.strip() for word in words], ["раз", "два", "три"])
        for previous, following in zip(words, words[1:]):
            self.assertLessEqual(previous.end, following.start)

    def test_stitch_keeps_overlap_when_adjacent_fragment_is_empty(self):
        first = self.root / "000000.json"
        second = self.root / "000600.json"
        for left, right in [([(600.1, 600.4, "word", 0)], []),
                            ([], [(599.5, 599.8, "word", 0)])]:
            with self.subTest(left=left, right=right):
                self.write_words(first, *left)
                self.write_words(second, *right)
                words = tr.load_words([(0, first), (600, second)])
                self.assertEqual([(word.start, word.end, word.text, word.segment) for word in words], left or right)

    def test_pause_threshold_is_independent_of_position(self):
        for end in (1.0, 8.0):
            with self.subTest(end=end):
                words = [tr.Word(end - .5, end, "Раз", 0), tr.Word(end + 1.2, end + 2, " два", 0)]
                lines = tr.render(words, [1, 1], language="ru").splitlines()
                self.assertEqual([line.split(": ")[-1] for line in lines], ["Раз.", "два."])

    def test_nearest_window_preserves_short_reply_between_strong_neighbors(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("Для перевірки групування потрібен numpy")
        words = [tr.Word(0, .8, "Можно?", 0), tr.Word(1, 1.4, "Да.", 1), tr.Word(1.6, 2.4, "Спасибо", 2)]
        times = [.4, .8, 1.2, 1.6, 2.0]
        scores = np.array([[.95, .05], [.95, .05], [.2, .8], [.95, .05], [.95, .05]])
        self.assertEqual(tr.label_words(words, times, scores), [1, 2, 1])

    def test_short_reply_and_isolated_speaker_noise(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("Для перевірки групування потрібен numpy")
        times = [0.5, 1.5, 2.5]
        scores = np.array([[.9, .1], [.44, .56], [.9, .1]])
        for first, second, expected in (("Можно?", "Да.", [1, 2, 1]), ("Можно", "так", [1, 1, 1])):
            words = [tr.Word(0, 1, first, 0), tr.Word(1, 2, second, 0), tr.Word(2, 3, "дальше", 0)]
            self.assertEqual(tr.label_words(words, times, scores), expected)

    def test_sentence_ending_and_pause_with_same_speaker(self):
        words = [tr.Word(0, .5, "Готово!", 0), tr.Word(1, 2, " А где ключ,", 0)]
        self.assertEqual(tr.render(words, [1, 1], language="ru").splitlines(), [
            "[00:00:00.000 – 00:00:00.500] Собеседник 1: Готово!",
            "[00:00:01.000 – 00:00:02.000] Собеседник 1: А где ключ?",
        ])
        self.assertEqual(tr.russian_ending("Где ключ? Вот он", "ru"), "Где ключ? Вот он.")
        self.assertEqual(tr.russian_ending("Є ключ", "auto"), "Є ключ")

    def test_word_level_speaker_changes_split_one_whisper_segment(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("Для перевірки групування потрібен numpy")
        words = [tr.Word(0.1, 0.4, "First", 0), tr.Word(1.6, 1.9, " Second", 0),
                 tr.Word(3.2, 3.5, " Third", 0), tr.Word(3.6, 3.9, "again", 1)]
        times = tr.speech_windows(words)
        scores = np.array([(0.1, 0.9) if t < 1 or t > 2.5 else (0.9, 0.1) for t in times])
        labels = tr.label_words(words, times, scores)
        self.assertEqual(labels, [1, 2, 1, 1])
        self.assertEqual(tr.render(words, labels).splitlines(), [
            "[00:00:00.100 – 00:00:00.400] Собеседник 1: First",
            "[00:00:01.600 – 00:00:01.900] Собеседник 2: Second",
            "[00:00:03.200 – 00:00:03.900] Собеседник 1: Third again",
        ])

    def test_render_punctuation_preserves_words_and_existing_marks(self):
        words = [tr.Word(0, 0.5, "Зачем", 0), tr.Word(0.5, 1, " нам карта", 0),
                 tr.Word(1.2, 2, "Я вижу реку,", 0),
                 tr.Word(2.2, 3, "Вот мост!", 1)]
        for language in ("ru", "auto"):
            with self.subTest(language=language):
                self.assertEqual(tr.render(words, [1, 1, 2, 1], language=language).splitlines(), [
                    "[00:00:00.000 – 00:00:01.000] Собеседник 1: Зачем нам карта?",
                    "[00:00:01.200 – 00:00:02.000] Собеседник 2: Я вижу реку.",
                    "[00:00:02.200 – 00:00:03.000] Собеседник 1: Вот мост!",
                ])
        for language in ("uk", "en"):
            with self.subTest(language=language):
                self.assertIn("Зачем нам карта\n", tr.render(words, [1, 1, 2, 1], language=language))
        self.assertTrue(tr.render([tr.Word(0, 1, "Це Україна", 0)], language="auto").endswith("Це Україна\n"))

    def test_debug_log_is_private_and_opt_in(self):
        folder = tr.cache_dir(self.video, "auto")
        folder.mkdir(parents=True)
        text = "UNIQUE_TRANSCRIPT_CONTENT"
        token = "dummy_unique_test_token"
        self.write_words(folder / "000000.json", (0, 1, text, 0))
        commands = [str(self.video), "--device", "cpu", "--offline"]
        for flag in ([], ["--debug"]):
            with self.subTest(flag=flag), patch.object(sys, "argv", ["transcribe.py", *commands, *flag]), \
                 patch.dict(os.environ, {"HF_TOKEN": token}), \
                 patch.object(tr, "probe", return_value=30), patch.object(tr, "gpu_available", return_value=False), \
                 patch.object(tr, "install") as install, patch.object(tr, "run_worker") as worker, \
                 redirect_stdout(io.StringIO()):
                tr.execute()
                install.assert_not_called()
                worker.assert_not_called()
            result = self.root / (self.video.stem + ".txt")
            self.assertIn(text, result.read_text(encoding="utf-8"))
            result.unlink()
            self.assertIsNone(tr.LOG)
            if not flag:
                self.assertFalse((self.root / "logs").exists())
                continue
            logs = list((self.root / "logs").glob("transcribe-*.jsonl"))
            self.assertEqual(len(logs), 1)
            if not host.WINDOWS:
                self.assertEqual(logs[0].stat().st_mode & 0o777, 0o600)
            raw = logs[0].read_text(encoding="utf-8")
            for secret in (text, token, str(self.root), self.video.name):
                self.assertNotIn(secret, raw)
            events = [json.loads(line) for line in raw.splitlines()]
            self.assertTrue({"start", "options", "cache", "word", "segment", "line", "complete"}
                            .issubset({event["event"] for event in events}))
            options = next(event for event in events if event["event"] == "options")
            self.assertTrue(options["offline"])
            self.assertTrue(options["word_timestamps"])
            self.assertTrue(next(event for event in events if event["event"] == "cache")["hit"])

    def test_debug_error_contains_error_type_only(self):
        message = f"dummy_sensitive_token {self.video} PRIVATE_TRANSCRIPT"
        with patch.object(sys, "argv", ["transcribe.py", str(self.video), "--debug", "--offline"]), \
             patch.object(tr, "probe", side_effect=ValueError(message)), \
             redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
            tr.execute()
        self.assertIsNone(tr.LOG)
        log, = (self.root / "logs").glob("transcribe-*.jsonl")
        raw = log.read_text(encoding="utf-8")
        for secret in ("dummy_sensitive_token", str(self.video), "PRIVATE_TRANSCRIPT"):
            self.assertNotIn(secret, raw)
        event = json.loads(raw.splitlines()[-1])
        self.assertEqual(event["event"], "error")
        self.assertEqual(event["kind"], "ValueError")

    def test_empty_cached_transcript_is_reported_without_results(self):
        args = self.args(speakers=1)
        folder = tr.cache_dir(self.video, args.language)
        folder.mkdir(parents=True)
        self.write_words(folder / "000000.json")
        with patch.object(tr, "options", return_value=(args, False)), \
             patch.object(tr, "prepare", return_value={}), \
             patch.object(tr, "run_worker") as worker, redirect_stdout(io.StringIO()), \
             self.assertRaisesRegex(SystemExit, "Речь не распознана"):
            tr.main()
        worker.assert_not_called()
        self.assertFalse(args.result.exists())
        self.assertFalse(args.labeled.exists())

    def test_label_count_mismatch_preserves_previous_output(self):
        args = self.args()
        args.result.write_text("[00:00:00.000 – 00:00:01.000] Text\n", encoding="utf-8")
        args.labeled.write_text("existing", encoding="utf-8")
        with self.assertRaises(ValueError):
            tr.write_labels(args.result, args.labeled, [])
        self.assertEqual(args.labeled.read_text(encoding="utf-8"), "existing")

    def test_concurrent_creation_preserves_both_result_types(self):
        folder = tr.cache_dir(self.video, "auto")
        folder.mkdir(parents=True)
        line = "[00:00:00.000 – 00:00:01.000] Text\n"
        self.write_words(folder / "000000.json", (0, 1, "Text", 0))
        for filename in ("result", "labeled"):
            with self.subTest(filename=filename):
                args, wizard = self.parse(str(self.video), "--speakers", "1")
                target = getattr(args, filename)

                def prepare(*unused):
                    target.write_text("concurrently created", encoding="utf-8")
                    return {}

                with patch.object(tr, "options", return_value=(args, wizard)), \
                     patch.object(tr, "prepare", side_effect=prepare), redirect_stdout(io.StringIO()), \
                     self.assertRaisesRegex(SystemExit, "Файл уже существует"):
                    tr.main()
                self.assertEqual(target.read_text(encoding="utf-8"), "concurrently created")
                if filename == "labeled":
                    self.assertEqual(args.result.read_text(encoding="utf-8"), line)
                args.result.unlink(missing_ok=True)
                args.labeled.unlink(missing_ok=True)


class TransferTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.bundle = self.root / "Перенесення моделей"
        self.hub = self.root / "source/hub"
        self.terms = self.root / "source/config/terms.txt"
        self.token = self.terms.with_name("hf_token")
        self.target_hub = self.root / "target/hub"
        self.target_terms = self.root / "target/config/terms.txt"
        self.terms.parent.mkdir(parents=True)
        self.terms.write_text("Синтетичний термін\n", encoding="utf-8")
        self.terms.chmod(0o600)
        self.token.write_text("dummy_private_token", encoding="utf-8")
        for change in (patch.object(tr, "HUB", self.hub), patch.object(tr, "TERMS", self.terms),
                       patch.object(tr, "TOKEN", self.token), patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"})):
            change.start()
            self.addCleanup(change.stop)

    def snapshot(self, hub, repo):
        return hub / ("models--" + repo.replace("/", "--")) / "snapshots/revision-test"

    def fixture_model(self, repo, *, linked=False):
        snapshot = self.snapshot(self.hub, repo)
        snapshot.mkdir(parents=True)
        contents = {name: f"{repo}/{name}".encode() for name in tr.MODELS[repo]}
        for name, value in contents.items():
            if linked:
                blob = snapshot.parents[1] / "blobs" / name
                blob.parent.mkdir(exist_ok=True)
                shared = self.hub / "shared" / name
                shared.parent.mkdir(exist_ok=True)
                shared.write_bytes(value)
                blob.symlink_to(shared)
                (snapshot / name).symlink_to(Path("../../blobs") / name)
            else:
                (snapshot / name).write_bytes(value)
        return contents

    def import_bundle(self):
        with patch.object(tr, "HUB", self.target_hub), patch.object(tr, "TERMS", self.target_terms):
            transfer.import_bundle(self.bundle)

    def test_offline_transfer_flattens_links_and_keeps_existing_data(self):
        if host.WINDOWS:
            self.skipTest("Фікстура двоступеневих посилань WSL")
        expected = {"small": self.fixture_model(tr.WHISPER, linked=True),
                    "large-v3-turbo": self.fixture_model(tr.TURBO),
                    "large-v3": self.fixture_model(tr.LARGE),
                    "speakers": self.fixture_model(tr.SPEAKER)}
        (self.snapshot(self.hub, tr.WHISPER) / "unrelated.txt").write_text("private", encoding="utf-8")
        with redirect_stdout(io.StringIO()) as out, patch.object(tr, "install") as install, \
             patch.object(tr, "run_worker") as worker, patch.object(tr, "token_for_download") as token:
            transfer.export_bundle(self.bundle)
            manifest = json.loads((self.bundle / "sha256.json").read_text(encoding="utf-8"))
            self.assertEqual(set(manifest), {*expected, "terms.txt"})
            self.assertEqual({path.relative_to(self.bundle).as_posix() for path in self.bundle.rglob("*")
                              if path.is_file()}, {"sha256.json", "terms.txt"} |
                             {f"{key}/{name}" for key, files in expected.items() for name in files})
            for key, files in expected.items():
                self.assertEqual(manifest[key], {"revision": "revision-test", "files": {
                    name: hashlib.sha256(value).hexdigest() for name, value in files.items()}})
                for name, value in files.items():
                    path = self.bundle / key / name
                    self.assertFalse(path.is_symlink())
                    self.assertEqual(path.read_bytes(), value)
            self.assertEqual(manifest["terms.txt"], hashlib.sha256(self.terms.read_bytes()).hexdigest())
            self.import_bundle()
            for key, repo in transfer.MODELS.items():
                with patch.object(tr, "HUB", self.target_hub):
                    path, missing = tr.cached_model(repo)
                self.assertFalse(missing)
                self.assertEqual(path, self.snapshot(self.target_hub, repo))
                for name, value in expected[key].items():
                    self.assertFalse((path / name).is_symlink())
                    self.assertEqual((path / name).read_bytes(), value)
            self.assertEqual(self.target_terms.read_bytes(), self.terms.read_bytes())
            self.assertFalse(self.target_terms.with_name("hf_token").exists())
            model = self.snapshot(self.target_hub, tr.WHISPER) / "model.bin"
            model.write_bytes(b"existing full model")
            self.target_terms.write_text("Existing dictionary", encoding="utf-8")
            self.import_bundle()
            self.assertEqual(model.read_bytes(), b"existing full model")
            self.assertEqual(self.target_terms.read_text(encoding="utf-8"), "Existing dictionary")
            with self.assertRaises(FileExistsError):
                transfer.export_bundle(self.bundle)
        self.assertNotIn("dummy_private_token", out.getvalue())
        install.assert_not_called()
        worker.assert_not_called()
        token.assert_not_called()

    def test_corrupt_bundle_rejected_before_any_destination_files(self):
        self.fixture_model(tr.WHISPER)
        self.fixture_model(tr.SPEAKER)
        with redirect_stdout(io.StringIO()):
            transfer.export_bundle(self.bundle)
            corrupted = self.bundle / "speakers" / tr.ONNX
            corrupted.write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                self.import_bundle()
            if not host.WINDOWS:
                corrupted.unlink()
                corrupted.symlink_to(self.snapshot(self.hub, tr.SPEAKER) / tr.ONNX)
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    self.import_bundle()
        self.assertFalse(self.target_hub.exists())
        self.assertFalse(self.target_terms.exists())

    def test_partial_cache_conflict_preserves_existing_files_and_can_resume(self):
        files = self.fixture_model(tr.WHISPER)
        target = self.snapshot(self.target_hub, tr.WHISPER)
        target.mkdir(parents=True)
        local = target / "model.bin"
        local.write_bytes(b"different")
        with redirect_stdout(io.StringIO()):
            transfer.export_bundle(self.bundle)
            self.assertFalse((self.bundle / "large-v3-turbo").exists())
            with self.assertRaisesRegex(ValueError, "Конфликт SHA-256"):
                self.import_bundle()
            self.assertEqual(local.read_bytes(), b"different")
            self.assertEqual(list(target.iterdir()), [local])
            self.assertFalse(self.target_terms.exists())
            local.write_bytes(files[local.name])
            original = local.stat().st_mtime_ns
            self.import_bundle()
        self.assertEqual(local.stat().st_mtime_ns, original)
        self.assertEqual({path.name: path.read_bytes() for path in target.iterdir()}, files)

    def test_export_rejects_model_links_outside_cache(self):
        if host.WINDOWS:
            self.skipTest("Фікстура двоступеневих посилань WSL")
        self.fixture_model(tr.WHISPER, linked=True)
        snapshot = self.snapshot(self.hub, tr.WHISPER)
        blob = snapshot.parents[1] / "blobs/model.bin"
        blob.unlink()
        blob.symlink_to(self.token)
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "за пределами кэша"):
            transfer.export_bundle(self.bundle)
        self.assertFalse((self.bundle / "small/model.bin").exists())
        self.assertFalse((self.bundle / "sha256.json").exists())

    def test_copy_rechecks_digest_and_never_replaces_destination(self):
        source = self.root / "source.bin"
        target = self.root / "target.bin"
        source.write_bytes(b"fixture")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            transfer.copy_verified(source, target, hashlib.sha256(b"wrong").hexdigest())
        self.assertFalse(target.exists())
        target.write_bytes(b"preserve")
        with self.assertRaises(FileExistsError):
            transfer.copy_verified(source, target, hashlib.sha256(b"fixture").hexdigest())
        self.assertEqual(target.read_bytes(), b"preserve")


class WindowsSetupTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.gui_venv = Path(temp.name) / "GUI Environment"
        self.gui_python = self.gui_venv / "Scripts/python.exe"
        for change in (patch.object(host, "GUI_VENV", self.gui_venv),
                       patch.object(windows_setup, "GUI_PYTHON", self.gui_python),
                       patch.object(tr, "TERMS", Path(temp.name) / "terms.txt"),
                       patch.object(tr, "HUB", Path(temp.name) / "hub"),
                       patch.object(tr, "PYTHON", Path(temp.name) / "recognition/Scripts/python.exe"),
                       patch.dict(os.environ, {"HF_HUB_OFFLINE": "", "HF_TOKEN": "dummy_setup_token"})):
            change.start()
            self.addCleanup(change.stop)

    def test_import_obeys_model_cache_guard(self):
        folder = self.gui_venv.parent / "fixture bundle"
        with patch.object(windows_setup, "import_bundle") as importer:
            with host.model_guard(tr.HUB, exclusive=True):
                with self.assertRaises(ValueError):
                    windows_setup.main(["import", str(folder)])
                importer.assert_not_called()
            windows_setup.main(["import", str(folder)])
            importer.assert_called_once_with(folder)

    def test_shortcut_uses_pythonw_and_never_replaces_existing_link(self):
        root = self.gui_venv.parent / "Відео A'B & C"
        script = root / "tools/gui.py"
        script.parent.mkdir(parents=True)
        script.touch()
        target = root / "Video Transcriber.lnk"
        pythonw = self.gui_python.with_name("pythonw.exe")
        pythonw.parent.mkdir(parents=True)
        pythonw.touch()

        def save_link(command, *, env, check):
            self.assertTrue(check)
            self.assertEqual(command[0], "powershell.exe")
            self.assertNotIn(str(root), command[-1])
            self.assertIn("$link.TargetPath = $env:VT_PYTHONW", command[-1])
            self.assertIn("$link.WorkingDirectory = $env:VT_ROOT", command[-1])
            self.assertIn("$env:VT_GUI", command[-1])
            self.assertEqual(env["VT_GUI"], str(script))
            self.assertEqual(env["VT_ROOT"], str(root))
            self.assertEqual(env["VT_PYTHONW"], str(pythonw))
            self.assertNotIn("HF_TOKEN", env)
            link = Path(env["VT_LINK"])
            self.assertNotEqual(link, target)
            link.write_bytes(b"new shortcut")

        with patch.object(windows_setup, "GUI_SCRIPT", script), \
             patch.object(windows_setup, "gui_version", return_value="6.7.0"), \
             patch.object(subprocess, "run", side_effect=save_link) as run, redirect_stdout(io.StringIO()):
            windows_setup.main(["shortcut"])
            self.assertEqual(target.read_bytes(), b"new shortcut")
            target.write_bytes(b"custom shortcut")
            with self.assertRaisesRegex(SystemExit, "уже существует"):
                windows_setup.main(["shortcut"])
            run.assert_called_once()
            self.assertEqual(target.read_bytes(), b"custom shortcut")

    def test_shortcut_never_installs_gui_and_cleans_up_after_powershell_error(self):
        root = self.gui_venv.parent
        with patch.object(windows_setup, "GUI_SCRIPT", root / "tools/gui.py"), \
             patch.object(windows_setup, "gui_version", return_value="6.7.0"), \
             patch.object(subprocess, "run", side_effect=OSError("powershell.exe")) as run:
            with self.assertRaisesRegex(SystemExit, "setup.bat gui"):
                windows_setup.main(["shortcut"])
            run.assert_not_called()
            self.gui_python.parent.mkdir(parents=True)
            self.gui_python.with_name("pythonw.exe").touch()
            with self.assertRaisesRegex(SystemExit, "PowerShell"):
                windows_setup.main(["shortcut"])
            self.assertFalse(Path(run.call_args.kwargs["env"]["VT_LINK"]).parent.exists())
            self.assertFalse((root / "Video Transcriber.lnk").exists())

    def test_default_check_inspects_only_local_components(self):
        with patch.object(windows_setup, "gui_version", return_value=None), \
             patch.object(windows_setup, "check_media") as media, patch.object(tr, "gpu_available") as gpu, \
             patch.object(tr, "packages_needed", return_value=({}, {})) as packages, \
             patch.object(tr, "cached_model", side_effect=lambda repo: (None, tr.MODELS[repo])) as cache, \
             patch.object(tr, "confirm") as confirm, patch.object(tr, "install") as install, \
             patch.object(tr, "run_worker") as worker, patch.object(subprocess, "run") as run, \
             redirect_stdout(io.StringIO()) as out:
            windows_setup.main([])
        media.assert_called_once_with()
        gpu.assert_called_once_with()
        packages.assert_called_once_with(True, True, "cuda")
        self.assertEqual(cache.call_args_list, [call(repo) for repo in tr.MODELS])
        for operation in (confirm, install, worker, run):
            operation.assert_not_called()
        self.assertNotIn("dummy_setup_token", out.getvalue())

    def test_gui_offline_or_declined_install_does_not_create_venv(self):
        with patch.object(windows_setup, "gui_version", return_value=None), \
             patch.object(tr, "confirm", return_value=False) as confirm, \
             patch.object(subprocess, "run") as run, redirect_stdout(io.StringIO()) as out:
            with patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}), \
                 self.assertRaisesRegex(SystemExit, "Автономный режим"):
                windows_setup.main(["gui"])
            confirm.assert_not_called()
            windows_setup.main(["launch-gui"])
        confirm.assert_called_once_with("Установить пакеты?")
        run.assert_not_called()
        self.assertFalse(self.gui_venv.exists())
        self.assertIn("250 МБ", out.getvalue())

    def test_gui_install_only_qt_after_estimate_and_confirmation(self):
        log = io.StringIO()

        def confirm(_):
            self.assertIn("250 МБ", log.getvalue())
            self.assertIn("PySide6-Addons", log.getvalue())
            run.assert_not_called()
            return True

        with patch.object(windows_setup, "gui_version", side_effect=[None, "6.7.0", "6.7.0"]), \
             patch.object(tr, "confirm", side_effect=confirm) as approval, \
             patch.object(subprocess, "run") as run, patch.object(tr, "install") as recognition, \
             patch.object(tr, "run_worker") as worker, redirect_stdout(log):
            windows_setup.main(["gui"])
        approval.assert_called_once()
        self.assertEqual([record.args[0] for record in run.call_args_list], [
            [sys.executable, "-m", "venv", str(self.gui_venv)],
            [str(self.gui_python), "-m", "pip", "--disable-pip-version-check", "install",
             "--only-binary=:all:", "PySide6-Essentials>=6.7,<7", "PySide6-Addons>=6.7,<7"],
        ])
        for record in run.call_args_list:
            self.assertNotIn("HF_TOKEN", record.kwargs["env"])
        recognition.assert_not_called()
        worker.assert_not_called()

    def test_existing_gui_can_launch_offline_without_player_install(self):
        with patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}), \
             patch.object(windows_setup, "gui_version", return_value="6.7.0") as version, \
             patch.object(tr, "confirm") as confirm, patch.object(subprocess, "run") as install, \
             patch.object(subprocess, "call", return_value=0) as launch, redirect_stdout(io.StringIO()):
            self.assertEqual(windows_setup.main(["launch-gui"]), 0)
        version.assert_called_once_with()
        confirm.assert_not_called()
        install.assert_not_called()
        launch.assert_called_once_with([str(self.gui_python), "-B", "-X", "utf8",
                                       str(Path(windows_setup.__file__).with_name("gui.py"))])

    def test_recognition_and_cuda_require_separate_confirmation(self):
        cpu = {"faster-whisper>=1.1,<2": 110, "kaldi-native-fbank>=1.20,<2": 1}
        cuda = {"nvidia-cublas-cu12": 590, "nvidia-cudnn-cu12>=9,<10": 700}
        for stage, selection, expected in (("recognition", (True, True, "cpu"), cpu),
                                           ("cuda", (True, False, "cuda"), cuda)):
            with self.subTest(stage=stage), patch.object(tr, "packages_needed", return_value=(cpu, cuda)) as packages, \
                 patch.object(tr, "install") as install, patch.object(tr, "confirm", return_value=False) as confirm, \
                 patch.object(tr, "run_worker") as worker, redirect_stdout(io.StringIO()) as out:
                with patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}), \
                     self.assertRaisesRegex(SystemExit, "Автономный режим"):
                    windows_setup.main([stage])
                confirm.assert_not_called()
                windows_setup.main([stage])
                install.assert_not_called()
                confirm.return_value = True
                packages.side_effect = [(cpu, cuda), ({}, {})]
                windows_setup.main([stage])
                for args in packages.call_args_list:
                    self.assertEqual(args.args, selection)
                install.assert_called_once_with(expected)
                self.assertEqual(confirm.call_count, 2)
                worker.assert_not_called()
                self.assertIn(f"{sum(expected.values())} МБ", out.getvalue())


if __name__ == "__main__":
    unittest.main()

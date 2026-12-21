"""Каталоги перекладу та резервні повідомлення без Qt."""

import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
import i18n


class CatalogTests(unittest.TestCase):
    def test_bundled_messages_and_parameters_match(self):
        names, catalogs, damaged, errors = i18n.load(i18n.LOCALES)
        self.assertFalse(errors, errors)
        self.assertFalse(damaged)
        self.assertTrue({"en", "ru", "uk"} <= names.keys())
        self.assertIn("settings.ui_language", catalogs["en"])
        for code, messages in catalogs.items():
            with self.subTest(code=code):
                self.assertEqual(messages.keys(), catalogs["en"].keys())
                for key, text in messages.items():
                    self.assertEqual(i18n.parameters(text), i18n.parameters(catalogs["en"][key]), key)

    def test_extra_language_partial_and_damaged_catalogs(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            for code in ("en", "ru", "uk"):
                shutil.copy(i18n.LOCALES / f"{code}.json", directory)
            (directory / "fr.json").write_text(json.dumps({
                "name": "Français",
                "messages": {"common.yes": "Oui", "engine.missing": "{file}",
                             "common.no": "{", "common.close": 123},
            }), encoding="utf-8")
            (directory / "de.json").write_text("{", encoding="utf-8")
            (directory / "it.json").write_text('{"name":"A","name":"B","messages":{}}', encoding="utf-8")
            _, _, _, errors = i18n.load(directory)
            self.assertTrue(any("engine.missing" in error for error in errors))
            with patch.object(i18n, "LOCALES", directory), patch.object(i18n, "_language", None):
                i18n._catalogs.cache_clear()
                self.addCleanup(i18n._catalogs.cache_clear)
                with self.assertWarns(RuntimeWarning):
                    self.assertEqual(i18n.damaged_files(), ["de.json", "it.json"])
                self.assertEqual(i18n.languages()["fr"], "Français")
                i18n.activate("fr")
                self.assertEqual(i18n.t("common.yes"), "Oui")
                self.assertEqual(i18n.t("common.no"), "No")
                self.assertEqual(i18n.t("common.close"), "Close")
                self.assertEqual(i18n.t("settings.title"), "Settings")
                self.assertEqual(i18n.t("engine.missing", path="a.wav"), "File not found: a.wav")

    def test_custom_speaker_prefix_and_invalid_translation_fallback(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            for code in ("en", "ru", "uk"):
                shutil.copy(i18n.LOCALES / f"{code}.json", directory)
            for code, label in (("fr", "Voix (A) {number}"), ("de", "{number}: Stimme")):
                catalog = {"name": code, "messages": {"speakers.label": label}}
                (directory / f"{code}.json").write_text(json.dumps(catalog), encoding="utf-8")
            with patch.object(i18n, "LOCALES", directory), patch.object(i18n, "_language", None):
                i18n._catalogs.cache_clear()
                self.addCleanup(i18n._catalogs.cache_clear)
                with self.assertWarnsRegex(RuntimeWarning, "de.json: speakers.label"):
                    i18n.activate("fr")
                self.assertEqual(i18n.display_speaker("Speaker 12"), "Voix (A) 12")
                i18n.activate("de")
                self.assertEqual(i18n.display_speaker("Voix (A) 12"), "Speaker 12")
                self.assertEqual(i18n.stored_speaker("Voix (A) 12"), "Собеседник 12")

    def test_duplicate_filters_after_whitespace_normalization_use_distinct_fallbacks(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            for code in ("en", "ru", "uk"):
                shutil.copy(i18n.LOCALES / f"{code}.json", directory)
            (directory / "fr.json").write_text(json.dumps({
                "name": "Français",
                "messages": {"export.mp4": "Vidéo  MP4 (*.mp4)", "export.burn_mp4": "Vidéo MP4 (*.mp4)",
                             "export.mkv": "Piste  MKV  (*.mkv)"},
            }), encoding="utf-8")
            with patch.object(i18n, "LOCALES", directory), patch.object(i18n, "_language", "fr"):
                i18n._catalogs.cache_clear()
                self.addCleanup(i18n._catalogs.cache_clear)
                with self.assertWarnsRegex(RuntimeWarning, "duplicate filters"):
                    self.assertEqual(i18n.t("export.mp4"), "MP4 track (*.mp4)")
                self.assertEqual(i18n.t("export.burn_mp4"), "Burn into MP4 (*.mp4)")
                self.assertEqual(i18n.t("export.mkv"), "Piste MKV (*.mkv)")

    def test_incorrect_english_placeholder_keeps_other_bundled_translations(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            for code in ("en", "ru", "uk"):
                path = i18n.LOCALES / f"{code}.json"
                catalog = json.loads(path.read_text(encoding="utf-8"))
                if code == "en":
                    catalog["messages"]["engine.missing"] = "File not found: {file}"
                (directory / path.name).write_text(json.dumps(catalog), encoding="utf-8")
            with patch.object(i18n, "LOCALES", directory), patch.object(i18n, "_language", None):
                i18n._catalogs.cache_clear()
                self.addCleanup(i18n._catalogs.cache_clear)
                with self.assertWarnsRegex(RuntimeWarning, "en.json: engine.missing"):
                    i18n.activate("en")
                self.assertEqual(i18n.t("engine.missing", path="a.wav"), "Файл не найден: a.wav")
                i18n.activate("ru")
                self.assertEqual(i18n.t("engine.missing", path="a.wav"), "Файл не найден: a.wav")
                i18n.activate("uk")
                self.assertEqual(i18n.t("engine.missing", path="a.wav"), "Файл не знайдено: a.wav")

    def test_cli_uses_original_message_without_loading_catalogs(self):
        with patch.object(i18n, "_language", None), patch.object(i18n, "_catalogs") as catalogs:
            self.assertEqual(i18n.shared("engine.missing", "Missing {path}", path="a.wav"), "Missing a.wav")
            self.assertEqual(i18n.speaker_label(1), "Собеседник 1")
            catalogs.assert_not_called()

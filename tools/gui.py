"""Вікно Video Transcriber."""

from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import dataclass
import faulthandler
import gc
import hashlib
import os
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import sys
from threading import Thread
import time

from PySide6.QtCore import QLibraryInfo, QTimer, QTranslator, Signal
from PySide6.QtGui import QFont, QIcon
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QFileDialog, QGridLayout,
    QHBoxLayout, QLineEdit, QListWidget, QMainWindow,
    QPlainTextEdit, QProgressBar, QScrollArea, QSpinBox, QTabWidget,
    QVBoxLayout, QWidget,
)

import i18n
from i18n import t
import host
import transcribe as tr
from gui_bridge import Job
from gui_settings import devices, languages, MODELS, SettingsStore
from settings_dialog import SettingsDialog
from gui_widgets import FileField, button, combo, label, message, panel, row
from editor_gui import Editor
from project_files import MediaImport, default_root, matches_recording

STYLE = """
QWidget { background: #10141e; color: #e9eef9; font-size: 14px; }
QLabel, QCheckBox { background: transparent; }
QCheckBox { spacing: 7px; }
QCheckBox::indicator { width: 14px; height: 14px; border-radius: 4px; }
QCheckBox::indicator:unchecked { background: #101725; border: 1px solid #93a6c4; }
QCheckBox::indicator:checked { background: #79e3c9; border: 1px solid #a5f2df; }
QCheckBox::indicator:hover { border: 1px solid white; }
QCheckBox:disabled { color: #8190a9; }
QMenu { background: #191f2d; border: 1px solid #37445c; padding: 5px; }
QMenu::item { padding: 7px 24px 7px 10px; }
QMenu::item:selected { background: #244d4b; }
QMenu::separator { height: 1px; margin: 5px 8px; background: #37445c; }
QLabel#brand { font-size: 23px; font-weight: 700; }
QLabel#section { font-weight: 600; font-size: 16px; color: #a1e8d8; }
QLabel#hint { color: #acb9d3; }
QFrame#panel { background: #191f2d; border: 1px solid #293345; border-radius: 13px; }
QTabWidget::pane, QScrollArea { border: none; }
QTabBar::tab { background: #10141e; color: #acb9d3; padding: 13px 20px; border-bottom: 2px solid #303949; }
QTabBar::tab:selected { color: #86efd8; border-color: #65dbc0; }
QTabBar::tab:hover { color: white; }
QPushButton, QLineEdit, QSpinBox, QComboBox, QListWidget, QPlainTextEdit {
    background: #101725; border: 1px solid #37445c; border-radius: 7px; padding: 8px;
    selection-background-color: #25594f; selection-color: white;
}
QPushButton { background: #29364c; padding: 8px 15px; font-weight: 600; }
QPushButton:hover { background: #344760; }
QPushButton#primary { background: #79e3c9; color: #09251f; border-color: #79e3c9; }
QPushButton#primary:hover { background: #a5f2df; }
QPushButton#primary:disabled { background: #29364c; color: #8190a9; border-color: #37445c; }
QPushButton#stop { color: #ffbab7; border-color: #874446; background: #402931; }
QPushButton:disabled, QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled { color: #8190a9; }
QPushButton:focus, QLineEdit:focus, QSpinBox:focus, QComboBox:focus { border-color: #79e3c9; }
QProgressBar { background: #0c1320; border: none; border-radius: 5px; min-height: 10px; max-height: 10px; }
QProgressBar::chunk { background: #6cddc2; border-radius: 5px; }
QListWidget::item { padding: 6px; border-radius: 4px; }
QListWidget::item:selected { background: #244d4b; }
QToolTip { color: white; background: #24344b; }
"""

def review(parent, title, text, action=None):
    dialog = QDialog(parent)
    dialog.setWindowTitle(title)
    dialog.resize(690, 490)
    layout = QVBoxLayout(dialog)
    layout.addWidget(label(title, "section"))
    view = QPlainTextEdit()
    view.setReadOnly(True)
    view.setPlainText(text)
    layout.addWidget(view)
    buttons = row(None, button(t("settings.cancel") if action else t("common.close"), dialog.reject))
    if action:
        accept = button(action, dialog.accept, "primary")
        accept.setAutoDefault(False)
        buttons.addWidget(accept)
    layout.addLayout(buttons)
    try:
        return dialog.exec() == QDialog.Accepted
    finally:
        dialog.deleteLater()


def preview(parent, path):
    try:
        review(parent, path.name, path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError):
        message(parent, t("main.utf8"))


def ask_token(parent):
    dialog = QDialog(parent)
    dialog.setWindowTitle(t("token.downloading"))
    dialog.setMinimumWidth(490)
    layout = QVBoxLayout(dialog)
    layout.addWidget(label(t("token.optional"), "section"))
    layout.addWidget(label(t("token.hint")))
    link = QLineEdit("https://huggingface.co/settings/tokens")
    link.setReadOnly(True)
    layout.addWidget(link)
    token = QLineEdit()
    token.setEchoMode(QLineEdit.Password)
    token.setPlaceholderText(t("token.token"))
    save = QCheckBox(t("token.windows") if host.WINDOWS else
                     t("token.linux"))
    layout.addWidget(token)
    layout.addWidget(save)
    layout.addLayout(row(None, button(t("settings.cancel"), dialog.reject), button(t("token.continue"), dialog.accept, "primary")))
    try:
        if dialog.exec() == QDialog.Accepted:
            return {"token": token.text(), "save": save.isChecked()}
        return None
    finally:
        token.setText("")
        dialog.deleteLater()


class Dictionary(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        frame, content = panel(t("dictionary.terms"))
        layout.addWidget(frame)
        content.addWidget(label(t("dictionary.hint")))
        self.input = QLineEdit()
        self.input.setPlaceholderText(t("dictionary.placeholder"))
        self.input.returnPressed.connect(self.add)
        content.addLayout(row(self.input, button(t("dictionary.add"), self.add, "primary")))
        self.items = QListWidget()
        self.items.setSelectionMode(QListWidget.ExtendedSelection)
        content.addWidget(self.items)
        self.count = label()
        content.addLayout(row(self.count, None, button(t("settings.refresh"), self.reload),
                              button(t("dictionary.remove"), self.remove)))
        self.terms = []

    def reload(self):
        try:
            self.terms = tr.read_terms()
        except (SystemExit, OSError, UnicodeError) as error:
            message(self, str(error))
            return
        self.items.clear()
        self.items.addItems(self.terms)
        self.count.setText(t("dictionary.count", count=len(self.terms)))

    def save(self, terms):
        try:
            if not tr.save_terms(self.terms, terms):
                message(self, t("dictionary.changed"))
            else:
                self.input.clear()
        except (SystemExit, OSError, UnicodeError) as error:
            message(self, str(error))
        self.reload()

    def add(self):
        if self.input.text().strip():
            self.save(tr.add_terms(self.terms, self.input.text()))

    def remove(self):
        selected = {index.row() for index in self.items.selectedIndexes()}
        if selected and message(self, t("dictionary.confirm", count=len(selected)), ask=True):
            self.save([term for i, term in enumerate(self.terms) if i not in selected])


class Speakers(QWidget):
    saved = Signal(object, object)

    def __init__(self):
        super().__init__()
        self.source = self.project_editor = None
        self.entries = {}
        self.search = ThreadPoolExecutor(max_workers=1)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.search_finished)
        layout = QVBoxLayout(self)
        frame, files = panel(t("speakers.file"))
        layout.addWidget(frame)
        self.files = QComboBox()
        self.files.setPlaceholderText(t("speakers.hint"))
        self.files.setMinimumContentsLength(25)
        self.files.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.files.activated.connect(self.open_index)
        self.scan = button(t("speakers.find"), lambda: self.find(tr.transcript_roots()))
        self.folder = button(t("speakers.folder"), self.pick_folder)
        files.addLayout(row(self.files, self.scan, self.folder, button(t("speakers.open"), self.pick_file)))
        self.info = label(t("speakers.copy_hint"))
        files.addWidget(self.info)
        self.editor, content = panel(t("speakers.merge"))
        layout.addWidget(self.editor, 1)
        self.editor.setEnabled(False)
        body = QHBoxLayout()
        content.addLayout(body)
        self.numbers = QListWidget()
        self.numbers.setMaximumWidth(225)
        self.numbers.currentRowChanged.connect(self.select)
        body.addWidget(self.numbers)
        right = QVBoxLayout()
        body.addLayout(right)
        self.examples = QPlainTextEdit()
        self.examples.setReadOnly(True)
        self.merge = QComboBox()
        self.merge.currentIndexChanged.connect(self.change)
        self.name = QLineEdit()
        self.name.setPlaceholderText(t("speakers.name"))
        self.name.textChanged.connect(self.change)
        right.addWidget(self.examples)
        right.addLayout(row(self.merge, self.name))
        self.destination = FileField(t("speakers.destination"), folder=True)
        content.addLayout(row(self.destination, button(t("speakers.review"), self.save, "primary")))

    def pick_folder(self):
        path = QFileDialog.getExistingDirectory(self, t("speakers.location"))
        if path:
            self.find([Path(path)])

    def find(self, roots):
        self.scan.setEnabled(False)
        self.folder.setEnabled(False)
        self.scan.setText(t("speakers.searching"))
        self.future = self.search.submit(tr.transcript_files, roots)
        self.timer.start(150)

    def search_finished(self):
        if not self.future.done():
            return
        self.timer.stop()
        self.scan.setEnabled(True)
        self.folder.setEnabled(True)
        self.scan.setText(t("speakers.find"))
        try:
            paths = self.future.result()
        except OSError:
            message(self, t("speakers.read_failed"))
            return
        self.files.clear()
        for path in paths:
            self.files.addItem(host.display_path(path), str(path))
        self.files.setCurrentIndex(-1)
        if paths:
            self.files.showPopup()
        else:
            message(self, t("speakers.empty"))

    def open_index(self, index):
        self.load(Path(self.files.itemData(index)))

    def pick_file(self):
        path = QFileDialog.getOpenFileName(self, t("speakers.select"), "", t("speakers.filter"))[0]
        if path:
            self.load(Path(path))

    def load(self, path):
        if self.entries and not message(self, t("speakers.discard_file"), ask=True):
            return
        try:
            text, groups = tr.read_speakers(path)
        except (SystemExit, OSError, UnicodeError) as error:
            message(self, str(error))
            return
        self.project_editor = None
        self.source, self.text = path, text
        self.show_groups(groups, str(path))

    def load_project(self, editor):
        project = editor.project
        if (self.project_editor is editor and self.project is project and self.revision == project.revision
                and self.editor.isEnabled()):
            return
        if self.entries and not message(self, t("speakers.discard_project"), ask=True):
            return
        groups = {}
        for line in project.lines:
            if number := i18n.speaker_number(line.speaker):
                groups.setdefault(number, []).append(line)
        if not groups:
            message(self, t("speakers.no_numbers"))
            return
        self.source = None
        self.project_editor = editor
        self.project, self.revision = project, project.revision
        self.show_groups(groups, t("speakers.version", path=project.path, version=project.active))

    def show_groups(self, groups, title):
        self.groups = groups
        self.entries = {}
        self.keys = list(groups)
        self.info.setText(title)
        self.destination.setVisible(self.project_editor is None)
        self.destination.edit.clear()
        self.editor.setEnabled(True)
        self.numbers.clear()
        for number, lines in groups.items():
            self.numbers.addItem(t("speakers.number", label=i18n.speaker_label(number), count=len(lines)))
        self.numbers.setCurrentRow(0)

    def select(self, index):
        if index < 0:
            return
        current = self.keys[index]
        lines = self.groups[current]
        if self.project_editor:
            examples = (f"[{tr.ts(line.start / 1000)} – {tr.ts(line.end / 1000)}] {line.text}" for line in lines[:5])
        else:
            examples = tr.speaker_examples(lines)
        self.examples.setPlainText("\n\n".join(examples))
        self.merge.blockSignals(True)
        self.name.blockSignals(True)
        self.merge.clear()
        self.merge.addItem(t("speakers.own"), "")
        for number in self.keys:
            if number != current:
                self.merge.addItem(t("speakers.merge_with", number=number), "=" + number)
        value = self.entries.get(current, "")
        target = self.merge.findData(value)
        self.merge.setCurrentIndex(max(0, target))
        self.name.setText("" if target > 0 else value)
        self.name.setEnabled(target <= 0)
        self.merge.blockSignals(False)
        self.name.blockSignals(False)

    def change(self):
        index = self.numbers.currentRow()
        if index >= 0:
            self.name.setEnabled(not self.merge.currentData())
            value = self.merge.currentData() or self.name.text()
            if value.strip():
                self.entries[self.keys[index]] = value
            else:
                self.entries.pop(self.keys[index], None)

    def save(self):
        try:
            names = tr.resolve_names(self.groups, self.entries)
            summary = "\n".join(t("speakers.summary", label=i18n.speaker_label(n), name=name)
                                for n, name in names.items())
            if self.project_editor:
                editor = self.project_editor
                if not review(self, t("speakers.confirm"), f"{self.info.text()}\n\n{summary}", t("speakers.apply")):
                    return
                if (editor.project is not self.project or not editor.open.isEnabled() or editor.dirty
                        or self.project.revision != self.revision):
                    message(self, t("speakers.busy"))
                    return
                self.project.rename_speakers({i18n.speaker_label(n): name for n, name in names.items()})
                editor.refresh(editor.index)
                self.entries.clear()
                self.editor.setEnabled(False)
                self.info.setText(t("speakers.saved"))
                return
            target = tr.named_target(self.source, self.destination.value())
            if not review(self, t("speakers.confirm"), f"{target}\n\n{summary}", t("speakers.copy")):
                return
            overwrite = target.exists() or target.is_symlink()
            if overwrite and not message(self, t("speakers.replace", path=target), ask=True):
                return
            if self.source.read_bytes().decode("utf-8") != self.text:
                message(self, t("speakers.changed"))
                return
            tr.save_speakers(target, self.text, names, overwrite=overwrite)
        except (RuntimeError, subprocess.CalledProcessError):
            message(self, t("speakers.path_error"))
            return
        except (SystemExit, OSError, ValueError, sqlite3.Error) as error:
            message(self, str(error))
            return
        self.saved.emit(self.source, target)
        self.entries.clear()
        self.editor.setEnabled(False)
        self.info.setText(t("speakers.copy_saved", path=target))
        preview(self, target)


def clock(seconds):
    hours, rest = divmod(round(seconds), 3600)
    return f"{hours:02}:{rest // 60:02}:{rest % 60:02}"


def megabytes(size):
    return "<0.01" if 0 < size < 10000 else f"{size / 1e6:.2f}"


class Transcription(QWidget):
    def __init__(self, open_speakers, open_editor=None):
        super().__init__()
        self.open_speakers = open_speakers
        self.open_editor = open_editor
        self.recording = self.labeled = self.ready_txt = None
        self.job = self.project = None
        self.pip = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        layout = QVBoxLayout(self)
        layout.setSpacing(14)

        self.settings, settings = panel(t("transcription.options"))
        layout.addWidget(self.settings)
        self.video = FileField(t("host.windows") if host.WINDOWS else t("host.linux"))
        self.output = FileField(t("transcription.default", path=Path.cwd()), folder=True)
        form = QGridLayout()
        for i, (title, field) in enumerate([(t("transcription.media"), self.video), (t("transcription.output"), self.output)]):
            form.addWidget(label(title), i, 0)
            form.addWidget(field, i, 1)
        settings.addLayout(form)
        self.model = combo(MODELS)
        self.language = combo(languages())
        self.device = combo(devices())
        self.threads = QSpinBox()
        self.threads.setRange(1, tr.THREADS)
        self.threads.setValue(min(2, tr.THREADS))
        self.speakers = QSpinBox()
        self.speakers.setRange(0, 2147483647)
        self.speakers.setSpecialValueText(t("options.auto"))
        self.speakers.setEnabled(False)
        self.split = QCheckBox(t("settings.split"))
        self.split.toggled.connect(self.speakers.setEnabled)
        grid = QGridLayout()
        for i, (title, field) in enumerate([(t("settings.whisper"), self.model), (t("settings.language"), self.language),
                                            (t("settings.device"), self.device), (t("settings.threads"), self.threads),
                                            (self.split, self.speakers)]):
            grid.addWidget(label(title) if isinstance(title, str) else title, 0, i)
            grid.addWidget(field, 1, i)
            grid.setColumnStretch(i, 1)
        settings.addLayout(grid)
        self.offline = QCheckBox(t("transcription.offline"))
        if os.getenv("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes", "on"):
            self.offline.setChecked(True)
            self.offline.setEnabled(False)
        self.debug = QCheckBox(t("settings.diagnostics"))
        self.debug.setToolTip(t("transcription.log_hint"))
        self.start_button = button(t("transcription.start"), self.start, "primary")
        settings.addLayout(row(self.offline, self.debug, None, self.start_button))

        panel_widget, progress = panel(t("transcription.progress"))
        layout.addWidget(panel_widget, 1)
        self.stage = label(t("transcription.select"), "")
        self.stop = button(t("settings.stop"), self.cancel, "stop")
        self.stop.hide()
        progress.addLayout(row(self.stage, None, self.stop))
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setValue(0)
        progress.addWidget(self.bar)
        self.estimate = label(t("transcription.local"))
        progress.addWidget(self.estimate)
        self.history = QPlainTextEdit()
        self.history.setReadOnly(True)
        self.history.setMinimumHeight(92)
        progress.addWidget(self.history, 1)
        self.show_log = button(t("transcription.log"), lambda: preview(self, self.log))
        self.show_txt = button(t("transcription.open_text"), lambda: preview(self, self.result))
        self.show_labeled = button(t("transcription.lines"), lambda: preview(self, self.labeled))
        self.edit = button(t("transcription.label"), lambda: self.open_speakers(self.project or self.labeled), "primary")
        self.to_editor = button(t("transcription.editor"), lambda: self.open_editor(self.recording, self.ready_txt))
        self.actions = [self.show_log, self.show_txt, self.show_labeled, self.edit, self.to_editor]
        progress.addLayout(row(None, *self.actions))
        for action in self.actions:
            action.hide()

    def use_signed_copy(self, source, target):
        if self.labeled is None:
            return

        def matches(path, current):
            try:
                return current is not None and path.samefile(current)
            except OSError:
                return False

        if matches(source, self.labeled) or matches(source, self.ready_txt):
            self.ready_txt = target
        elif matches(target, self.ready_txt):
            # Інший запис перезаписав вибрану копію в спільній теці.
            self.ready_txt = self.labeled

    def apply_settings(self, settings, previous=None):
        def changed(key):
            return previous is None or getattr(previous, key) != getattr(settings, key)

        self.defaults = settings
        if changed("output") and not (self.project and self.project.source_key):
            self.output.edit.setText(settings.output)
        for key in ("model", "language", "device"):
            if changed(key):
                field = getattr(self, key)
                field.setCurrentIndex(field.findData(getattr(settings, key)))
        for key in ("threads", "speakers"):
            if changed(key):
                getattr(self, key).setValue(getattr(settings, key))
        for key in ("split", "debug"):
            if changed(key):
                getattr(self, key).setChecked(getattr(settings, key))
        if changed("offline") and "HF_HUB_OFFLINE" not in os.environ:
            self.offline.setChecked(settings.offline)

    def options(self, output=None):
        args = ["--output-dir=" + (output or self.output.value()), "--threads", str(self.threads.value()),
                "--model", self.model.currentData(), "--device", self.device.currentData(),
                "--language", self.language.currentData()]
        if self.split.isChecked():
            args.extend(["--speakers", str(self.speakers.value() or "auto")])
        if self.debug.isChecked():
            args.append("--debug")
        if self.offline.isChecked():
            args.append("--offline")
        return args + ["--", self.video.value()]

    def bind_editor(self, editor):
        self.editor = editor
        editor.loaded.connect(self.project_loaded)
        self.import_timer = QTimer(self)
        self.import_timer.setSingleShot(True)
        self.import_timer.timeout.connect(self.prepare_media)
        self.video.edit.textChanged.connect(self.media_changed)
        self.video.edit.returnPressed.connect(self.prepare_media)
        self.video.chosen.connect(self.prepare_media)

    def media_changed(self):
        self.clear_results()
        self.import_timer.start(450)

    def clear_results(self):
        self.labeled = self.ready_txt = None
        for action in self.actions:
            action.hide()

    def project_loaded(self, project):
        self.import_timer.stop()
        if self.project is not project or self.version != project.active:
            self.clear_results()
            self.history.clear()
            self.output.edit.setText(str(project.exports) if project.source_key else self.defaults.output)
        self.project = project
        self.recording = str(project.media)
        self.version = project.active
        self.video.edit.blockSignals(True)
        self.video.edit.setText(str(project.media))
        self.video.edit.blockSignals(False)
        self.to_editor.show()
        self.edit.setVisible(any(i18n.speaker_number(line.speaker) for line in project.lines))
        self.stage.setText(t("transcription.project", path=project.path, count=len(project.lines)))

    def prepare_media(self, *, launch=False):
        self.import_timer.stop()
        if self.job:
            return
        if not self.video.value():
            self.stage.setText(t("transcription.choose"))
            return
        if not self.editor.open.isEnabled() or not self.editor.save_edit():
            self.stage.setText(t("transcription.busy"))
            return
        try:
            source = tr.local_path(self.video.value())
        except (SystemExit, OSError, RuntimeError, subprocess.CalledProcessError):
            self.stage.setText(t("transcription.path_failed"))
            return
        if not launch and not source.is_file():
            self.stage.setText(t("transcription.missing"))
            return
        if self.project and matches_recording(self.project, source):
            if launch:
                self.run_job()
            else:
                self.project_loaded(self.project)
            return
        root = self.defaults.projects or default_root()
        if self.defaults.ask_location and source.is_file():
            root = QFileDialog.getExistingDirectory(self, t("transcription.location"), str(root))
            if not root:
                self.stage.setText(t("transcription.cancelled"))
                return
        try:
            self.job = MediaImport(source, root, self.defaults.copy_media, self.defaults.style)
        except (OSError, RuntimeError, ValueError) as exc:
            self.stage.setText(t("transcription.open_failed", error=exc))
            return
        self.launch_after_import = launch
        self.editor.pause()
        self.editor.busy(True)
        self.settings.setEnabled(False)
        self.clear_results()
        self.stop.show()
        self.stop.setEnabled(True)
        self.phase(t("transcription.preparing"))
        self.future = self.editor.executor.submit(self.job.run)
        self.timer.start(100)

    def poll_import(self):
        task = self.job
        if not self.future.done():
            if task.total and not task.stopped.is_set():
                percent = task.done * 100 // task.total
                self.stage.setText(t("transcription.copying", percent=percent))
                self.bar.setRange(0, 100)
                self.bar.setValue(percent)
            return
        self.timer.stop()
        self.job = None
        self.settings.setEnabled(True)
        self.stop.hide()
        self.editor.busy(False)
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        try:
            project = self.future.result()
        except CancelledError:
            self.stage.setText(t("transcription.cancelled"))
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.stage.setText(t("transcription.interrupted") if self.launch_after_import else t("transcription.prepare_failed"))
            self.history.appendPlainText(str(exc))
        else:
            if task.stopped.is_set():
                self.stage.setText(t("transcription.open_cancelled", path=project.path))
                return
            self.editor.load(project)
            if self.launch_after_import:
                self.prepare_media(launch=True)

    def start(self):
        self.prepare_media(launch=True)

    def run_job(self):
        project = self.project
        self.run_output = self.output.value() or str(project.exports)
        try:
            if project.source_key and Path(self.run_output) == project.exports:
                folder = project.exports
                folder.mkdir(exist_ok=True)
                # Повторний запуск залишає експорт попередніх версій у спокої.
                if any(os.path.lexists(folder / (project.media.stem + suffix))
                       for suffix in (".txt", ".speakers.txt")):
                    folder = Path(tempfile.mkdtemp(prefix=f"v{len(project.versions)+1}-", dir=folder))
                self.run_output = str(folder)
            self.job = Job()
        except OSError as exc:
            message(self, t("transcription.start_failed", error=exc))
            return
        self.clear_results()
        self.recording = self.video.value()
        self.editor.pause()
        self.editor.busy(True)
        self.settings.setEnabled(False)
        self.history.clear()
        self.stop.show()
        self.stop.setEnabled(True)
        self.error = None
        self.declined = False
        self.phase(t("transcription.checking"))
        self.timer.start(120)

    def cancel(self):
        if self.job:
            self.job.cancel()
            self.stop.setEnabled(False)
            self.phase(t("transcription.stopping"))

    def phase(self, text):
        self.title = text
        self.stage.setText(text)
        self.history.appendPlainText(text)
        self.started = time.monotonic()
        self.pip = None
        self.eta = None
        self.estimate.clear()
        self.bar.setRange(0, 0)

    def package_progress(self, data):
        self.pip = data
        self.pip_updated = time.monotonic()
        action = data.get("action")
        if not action:
            return
        title = {"collect": t("progress.collect"), "download": t("progress.download"),
                 "cache": t("progress.cache"), "install": t("progress.install")}
        parts = [title[action]]
        if data["package"]:
            parts.append(data["package"])
        done, total = data.get("done"), data.get("total")
        if done is not None and total:
            percent = min(100, done * 100 // total)
            parts.append(t("progress.transfer", done=megabytes(done), total=megabytes(total), percent=percent))
            self.bar.setRange(0, 100)
            self.bar.setValue(percent)
        else:
            self.bar.setRange(0, 0)
            if done is not None:
                parts.append(t("progress.size", size=megabytes(done)))
            elif total:
                parts.append(t("progress.size", size=megabytes(total)))
        self.stage.setText(" · ".join(parts))
        self.update_timing()

    def update_timing(self):
        now = time.monotonic()
        if self.pip is not None:
            idle = now - self.pip_updated
            timing = t("progress.elapsed", time=clock(self.pip.get('elapsed', 0) + idle))
            speed, total = self.pip.get("speed"), self.pip.get("total")
            if idle >= 5:
                timing += t("progress.idle", time=clock(idle))
            elif speed:
                timing += t("progress.speed", speed=megabytes(speed))
                if total and self.pip["done"] < total:
                    remaining = (total - self.pip["done"]) / speed
                    timing += t("progress.file_remaining", time=clock(remaining))
        else:
            timing = t("progress.elapsed", time=clock(now - self.started))
            if self.eta is not None:
                timing += t("progress.remaining", time=clock(max(0, self.eta - now)))
                timing += t("progress.total", time=clock(self.eta - self.started))
        self.estimate.setText(timing)

    def poll(self):
        if isinstance(self.job, MediaImport):
            self.poll_import()
            return
        # Модальні діалоги запускають вкладений цикл подій Qt.
        self.timer.stop()
        job = self.job
        code = job.process.poll()
        try:
            for data in job.events():
                if not job.cancelled:
                    self.handle(data)
        except (OSError, ValueError):
            self.error = t("progress.connection")
            job.cancel()
        if code is None:
            if self.pip is not None and (job.cancelled or self.error or self.declined):
                self.pip = None
                self.stage.setText(self.title)
                self.bar.setRange(0, 0)
            self.update_timing()
            self.timer.start()
            return
        if not (code or self.error or self.declined or job.cancelled):
            try:
                title = f"{self.model.currentData()} · {self.language.currentData()} · {time.strftime('%d.%m.%Y %H:%M')}"
                self.project.add_version(job.result_lines(), title)
            except (OSError, ValueError, sqlite3.Error) as exc:
                self.error = t("progress.save_failed", error=exc)
            else:
                self.version = self.project.active
                self.editor.load(self.project)
                self.history.appendPlainText(t("progress.saved", version=self.version, path=self.project.path))
        job.close()
        self.job = None
        self.pip = None
        self.editor.busy(False)
        self.to_editor.show()
        self.edit.setVisible(any(i18n.speaker_number(line.speaker) for line in self.project.lines))
        self.settings.setEnabled(True)
        self.stop.hide()
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        self.estimate.clear()
        if self.error or (code and not job.cancelled):
            self.stage.setText(t("transcription.interrupted"))
            self.history.appendPlainText(self.error or t("progress.failed", stage=self.title))
        elif self.declined or job.cancelled:
            self.stage.setText(t("progress.stopped"))
            self.history.appendPlainText(t("progress.resume"))
        else:
            self.stage.setText(t("progress.done", version=self.version, path=self.project.path))
            self.bar.setValue(100)

    def handle(self, data):
        event = data["event"]
        append = self.history.appendPlainText
        if event == "ready":
            self.job.transcribe(self.options(self.run_output))
        elif event == "confirm":
            self.job.reply(message(self, data["message"], ask=True))
        elif event == "approve":
            action = t("progress.approve") if data["download"] else t("progress.begin")
            self.job.reply(review(self, t("progress.review"), self.history.toPlainText(), action))
        elif event == "token":
            self.job.reply(ask_token(self))
        elif event == "log":
            self.log = Path(data["path"])
            self.show_log.show()
        elif event == "source":
            append(t("progress.source", recording=self.video.value(), folder=self.run_output))
            append(t("progress.audio", duration=tr.ts(data['duration']), free=f"{data['free'] / 1e9:.2f}"))
        elif event == "gpu":
            append(t("progress.gpu", cards=data["cards"] or t("engine.unknown"),
                     count=data["count"] or t("engine.unknown")))
        elif event == "cache":
            append(t("progress.cached", ready=data["ready"], total=data["total"],
                     duration=tr.ts(data["cached"]), terms=data["terms"]))
        elif event == "summary":
            voices = t("progress.off") if data["speakers"] is None else data["speakers"] or t("progress.auto")
            append(t("progress.summary", model=data["model"], language=data["language"],
                     device=data["device"].upper(), threads=data["threads"], voices=voices))
            for name, size in data["packages"].items():
                append(t("progress.package", name=name, size=size))
            for name, size in data["models"].items():
                append(name + (t("progress.model_size", size=f"{size / 1e6:.3f}") if size else t("progress.in_cache")))
            extra = t("progress.extra") if data["packages"] else ""
            append(t("progress.download_size", size=f"{data['total']:.3f}", extra=extra))
            if data["offline"]:
                append(t("progress.offline"))
        elif event == "install":
            self.phase(t("progress.cuda") if data["cuda"] else t("progress.packages"))
            self.package_progress(data)
        elif event == "pip":
            self.package_progress(data)
        elif event == "worker":
            self.error = None
            phase = {"download": t("token.downloading"), "recognize": t("settings.recognition"), "diarize": t("progress.voices")}
            device = data["device"]
            self.phase(phase[data["task"]] + (" · " + device.upper() if device else ""))
        elif event == "status":
            if self.pip is not None:
                self.phase(data["message"])
            else:
                append(data["message"])
        elif event == "provider":
            self.phase(t("progress.provider", provider=data["provider"]))
        elif event == "part":
            done, total = data["index"] - 1, data["total"]
            self.stage.setText(f"{self.title}    {done + 1}/{total}    {done / total:.0%} · {clock(data['start'])}")
            self.bar.setRange(0, total)
            self.bar.setValue(done)
        elif event == "progress":
            now = time.monotonic()
            self.started = now - data["elapsed"]
            self.eta = now + data["remaining"]
            self.bar.setValue(data["done"])
            append(t("progress.progress", done=data["done"], total=data["total"],
                     percent=f"{data['done'] / data['total']:.0%}",
                     elapsed=clock(data["elapsed"]), remaining=clock(data["remaining"])))
        elif event == "clustering":
            self.phase(t("progress.group"))
        elif event == "render":
            self.phase(t("progress.render"))
        elif event == "voices":
            append(t("progress.count", count=data['count']))
        elif event == "result":
            self.ready_txt = Path(data["path"])
            if self.open_editor and not self.project:
                self.to_editor.show()
            append(t("progress.result", path=data["path"]))
            if data["labeled"]:
                self.labeled = Path(data["path"])
                self.show_labeled.show()
                if not self.project:
                    self.edit.show()
            else:
                self.result = Path(data["path"])
                self.show_txt.show()
        elif event == "cancelled":
            self.declined = True
        elif event == "error":
            self.error = data["message"]


@dataclass
class Shutdown:
    confirmed: bool = False
    playback_released: bool = False
    transcription_closed: bool = False
    editor_stopped: bool = False
    search_stopped: bool = False
    ready_for_deletion: bool = False
    window_destroyed: bool = False

    def complete(self):
        return (self.confirmed and self.playback_released and self.transcription_closed
                and self.editor_stopped and self.search_stopped and self.ready_for_deletion
                and self.window_destroyed)

    def wait_workers(self, job, executor, search):
        try:
            if job is not None:
                job.close()
            self.transcription_closed = job is None or job.closed is True
            host.trace_shutdown("transcription closed" if self.transcription_closed else "transcription still open")
        except Exception as error:
            host.trace_shutdown(f"transcription close failed: {type(error).__name__}")
        self.editor_stopped = self.stop_pool("editor", executor)
        self.search_stopped = self.stop_pool("search", search)

    @staticmethod
    def stop_pool(name, pool):
        try:
            pool.shutdown(wait=True, cancel_futures=True)
        except Exception as error:
            host.trace_shutdown(f"{name} shutdown failed: {type(error).__name__}")
            return False
        host.trace_shutdown(f"{name} workers stopped")
        return True


def build_number(directory):
    """Однаковий код має той самий номер після копіювання між Windows і Linux."""
    digest = hashlib.sha256()
    try:
        for path in sorted(directory.glob("*.py"), key=lambda item: item.name):
            digest.update(path.name.encode("utf-8") + b"\0")
            digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    except OSError:
        return t("main.unknown")
    return digest.hexdigest()[:8].upper()


class Window(QMainWindow):
    shutdown_started = Signal()
    shutdown_finished = Signal()

    def __init__(self, shutdown=None, store=None):
        super().__init__()
        self.shutdown = shutdown or Shutdown()
        self.store = store or SettingsStore()
        if store:
            i18n.activate(store.startup.ui_language)
        else:
            self.store.activate()
        self.closing = False
        self.setWindowTitle(t("main.title", build=build_number(Path(__file__).parent)))
        self.resize(1020, 790)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(22, 16, 22, 16)
        self.preferences = button(t("settings.title"), self.show_settings)
        layout.addLayout(row(label("Video Transcriber", "brand"), None, self.preferences,
                             button(t("main.help"), lambda: review(self, t("main.guide"), t("main.help_text")))))
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)
        self.transcription = Transcription(self.open_speakers, self.open_editor)
        self.transcription.apply_settings(self.store.settings)
        self.editor = Editor(self.transcription.offline.isChecked, self.store)
        self.transcription.bind_editor(self.editor)
        self.dictionary = Dictionary()
        self.speakers = Speakers()
        self.speakers.saved.connect(self.transcription.use_signed_copy)
        self.tabs.addTab(self.transcription, t("main.transcription"))
        self.tabs.addTab(self.dictionary, t("main.dictionary"))
        self.tabs.addTab(self.speakers, t("main.speakers"))
        self.tabs.addTab(self.editor, t("settings.editor"))
        self.tabs.currentChanged.connect(self.change_tab)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)
        self.setCentralWidget(scroll)

        warnings = [self.store.warning]
        if i18n.damaged_files():
            warnings.append(t("settings.locale_warning", files=", ".join(i18n.damaged_files())))
        if any(warnings):
            self.statusBar().showMessage(" ".join(filter(None, warnings)))

    def show_settings(self):
        if self.transcription.job or not self.editor.open.isEnabled() or self.editor.installer:
            message(self, t("main.busy"))
            return
        dialog = SettingsDialog(self, self.store, self.apply_settings)
        try:
            dialog.exec()
        finally:
            dialog.deleteLater()

    def apply_settings(self, previous):
        self.transcription.apply_settings(self.store.settings, previous)
        self.editor.apply_settings(self.store.settings)
        restart = self.store.settings.ui_language != self.store.startup.ui_language
        self.statusBar().showMessage(t("settings.restart") if restart else t("main.saved"), 4000)

    def change_tab(self, index):
        if self.tabs.widget(index) is not self.editor:
            self.editor.stop_playback()
        if self.tabs.widget(index) is self.dictionary:
            self.dictionary.reload()

    def open_editor(self, recording, path):
        if self.transcription.project:
            self.tabs.setCurrentWidget(self.editor)
            return
        try:
            media = tr.local_path(recording)
        except (SystemExit, OSError, subprocess.CalledProcessError):
            message(self, t("main.path"))
            return
        self.tabs.setCurrentWidget(self.editor)
        self.editor.new_project(media, path)

    def open_speakers(self, source):
        if source is self.editor.project and source is not None:
            if not self.editor.save_edit():
                return
            self.speakers.load_project(self.editor)
        else:
            self.speakers.load(source)
        self.tabs.setCurrentWidget(self.speakers)

    def closeEvent(self, event):
        if self.closing:
            event.accept()
            return
        host.trace_shutdown("close requested")
        if self.speakers.entries and not message(self, t("main.discard"), ask=True):
            event.ignore()
            return
        if not self.editor.can_close():
            event.ignore()
            return
        if self.transcription.job:
            prompt = (t("main.cancel_import") if isinstance(self.transcription.job, MediaImport)
                      else t("main.cancel"))
            if not message(self, prompt, ask=True):
                event.ignore()
                return
        self.closing = True
        self.shutdown.confirmed = True
        host.trace_shutdown("close confirmed")
        self.shutdown_started.emit()
        self.transcription.timer.stop()
        self.transcription.import_timer.stop()
        if self.transcription.job:
            host.trace_shutdown("transcription stopping")
            self.transcription.cancel()
        self.speakers.timer.stop()
        self.editor.begin_shutdown()
        # Імпорт належить пулу редактора, окремий процес має лише розпізнавання.
        job = self.transcription.job
        self.waiter = Thread(target=self.shutdown.wait_workers,
                             args=(None if isinstance(job, MediaImport) else job,
                                   self.editor.executor, self.speakers.search))
        event.accept()
        QTimer.singleShot(0, self.wait_for_players)

    def wait_for_players(self):
        if not self.editor.release_playback():
            QTimer.singleShot(25, self.wait_for_players)
            return
        self.shutdown.playback_released = True
        host.trace_shutdown("playback released, stopping workers")
        self.waiter.start()
        self.finish_close()

    def finish_close(self):
        if self.waiter.is_alive():
            QTimer.singleShot(25, self.finish_close)
            return
        if self.shutdown.transcription_closed:
            self.transcription.job = None
        self.editor.jobs.clear()
        self.shutdown.ready_for_deletion = True
        host.trace_shutdown("window ready for deletion")
        self.shutdown_finished.emit()


def main(shutdown=None):
    shutdown = shutdown or Shutdown()
    store = SettingsStore()
    store.activate()
    host.trace_shutdown(f"GUI PID {os.getpid()}")
    os.umask(0o077)
    if sys.platform == "win32":
        # Окрема група на панелі завдань замість спільної з pythonw.exe.
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("TranscriptPulse.VideoTranscriber")
    app = QApplication(sys.argv)
    # Стандартні кнопки й контекстні меню Qt постачаються разом із PySide6.
    translator = QTranslator()
    translations = QLibraryInfo.path(QLibraryInfo.TranslationsPath)
    if translator.load("qtbase_" + i18n.current_language().replace("-", "_"), translations):
        app.installTranslator(translator)
    app.setWindowIcon(QIcon(str(Path(__file__).resolve().parent.parent / "transcript-pulse-yellow.ico")))
    app.setStyle("Fusion")
    app.setFont(QFont("Sans Serif"))
    app.setStyleSheet(STYLE)
    app.setQuitOnLastWindowClosed(False)
    dump_armed = False

    def trace_if_slow():
        nonlocal dump_armed
        if os.getenv("VIDEO_TRANSCRIBER_DEBUG_SHUTDOWN") != "1" or sys.stderr is None:
            return
        try:
            faulthandler.dump_traceback_later(3, file=sys.stderr)
        except (OSError, ValueError, RuntimeError, AttributeError):
            host.trace_shutdown("Python traceback unavailable")
        else:
            dump_armed = True
            host.trace_shutdown("Python traceback armed for 3 seconds")

    def window_destroyed():
        shutdown.window_destroyed = True
        host.trace_shutdown("window destroyed")
        app.quit()

    window = Window(shutdown, store)
    window.shutdown_started.connect(trace_if_slow)
    window.shutdown_finished.connect(window.deleteLater)
    window.destroyed.connect(window_destroyed)
    window.show()
    try:
        code = app.exec()
        host.trace_shutdown(f"app.exec returned {code}")
        window = None
        gc.collect()
        host.trace_shutdown("Python garbage collection complete")
        # На Windows явний QApplication.shutdown() може зависнути після виходу з Qt Multimedia.
        return code
    finally:
        if dump_armed:
            faulthandler.cancel_dump_traceback_later()


def run():
    shutdown = Shutdown()
    exit_code = main(shutdown)
    host.trace_shutdown(f"main returned {exit_code}")
    if host.WINDOWS and exit_code == 0:
        if not shutdown.complete():
            host.trace_shutdown("incomplete shutdown, normal Python exit")
            return 1
        # Після закриття Qt Multimedia фіналізація Python у Windows може зависати.
        host.trace_shutdown("clean Windows shutdown, flushing streams")
        for stream in (sys.stdout, sys.stderr):
            if stream is not None:
                stream.flush()
        host.exit_windows_gui()
    return exit_code


if __name__ == "__main__":
    sys.exit(run())

"""Зміна налаштувань GUI та локальна перевірка середовища."""

from dataclasses import replace
import os
from pathlib import Path
import sys
import tempfile

from PySide6.QtCore import QProcess, QProcessEnvironment
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout, QInputDialog, QLineEdit, QPlainTextEdit,
    QPushButton, QScrollArea, QSpinBox, QTabWidget, QVBoxLayout, QWidget,
)

import i18n
from i18n import t
import host
import model_cache as cache
import separation
import transcribe as tr
from editor_gui import StyleDialog
from gui_settings import devices, languages, MODELS, PATHS, previews, RATES, zooms, Settings, valid_path
from project_files import default_root
from gui_widgets import FileField, button, combo, label, message, panel, row


class SettingsDialog(QDialog):
    def __init__(self, parent, store, apply_changes):
        super().__init__(parent)
        self.setWindowTitle(t("settings.title"))
        self.resize(790, 640)
        self.store = store
        self.apply_changes = apply_changes
        self.fields = {}
        self.process = None
        self.installing = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 14, 18, 16)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)
        self.general()
        self.recognition()
        self.editor()
        self.paths()
        self.system()
        self.models()
        self.projects()
        self.status = label(store.warning or t("settings.scope"))
        layout.addWidget(self.status)
        layout.addLayout(row(button(t("settings.defaults"), self.reset), None,
                             button(t("settings.cancel"), self.reject), button(t("settings.apply"), self.apply),
                             button(t("settings.save"), self.save, "primary")))
        for control in self.findChildren(QPushButton):
            control.setAutoDefault(False)
        self.baseline = store.settings
        self.populate(self.baseline)

    def page(self, name):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(2, 14, 2, 2)
        layout.setSpacing(12)
        scroll.setWidget(content)
        self.tabs.addTab(scroll, name)
        return layout

    def group(self, page, title, *fields):
        frame, body = panel(title)
        page.addWidget(frame)
        body.setContentsMargins(16, 10, 16, 10)
        body.setSpacing(7)
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        form.setVerticalSpacing(7)
        body.addLayout(form)
        for key, caption, field in fields:
            self.fields[key] = field
            if caption:
                form.addRow(caption, field)
            else:
                form.addRow(field)
            override = self.store.overrides.get(key)
            if override:
                field.setEnabled(False)
                form.addRow(label(t("settings.override", variable=override)))
        return body

    def general(self):
        page = self.page(t("settings.general"))
        ui_languages = [(name, code) for code, name in i18n.languages().items()]
        group = self.group(page, t("settings.startup"),
                           ("ui_language", t("settings.ui_language"), combo(ui_languages)),
                           ("output", t("settings.output"), FileField(str(Path.cwd()), folder=True)),
                           ("offline", "", QCheckBox(t("settings.offline"))),
                           ("history", "", QCheckBox(t("settings.history"))))
        group.addWidget(label(t("settings.history_hint")))
        group = self.group(page, t("settings.diagnostics"),
                           ("debug", "", QCheckBox(t("settings.log"))),
                           ("debug_shutdown", "", QCheckBox(t("settings.shutdown"))))
        group.addWidget(label(t("settings.log_hint")))
        page.addStretch()

    def projects(self):
        page = self.page(t("settings.projects"))
        group = self.group(page, t("settings.new_project"),
                           ("projects", t("settings.projects_folder"), FileField(str(default_root()), folder=True)),
                           ("copy_media", "", QCheckBox(t("settings.copy"))),
                           ("ask_location", "", QCheckBox(t("settings.ask"))))
        group.addWidget(label(t("settings.copy_hint")))
        page.addStretch()

    def recognition(self):
        page = self.page(t("settings.recognition"))
        threads, speakers = QSpinBox(), QSpinBox()
        threads.setRange(1, tr.THREADS)
        speakers.setRange(0, 2147483647)
        speakers.setSpecialValueText(t("options.auto"))
        split = QCheckBox(t("settings.split"))
        split.toggled.connect(speakers.setEnabled)
        speakers.setEnabled(False)
        group = self.group(page, t("settings.new_transcription"),
                           ("model", t("settings.whisper"), combo(MODELS)),
                           ("language", t("settings.language"), combo(languages())),
                           ("device", t("settings.device"), combo(devices())),
                           ("threads", t("settings.threads"), threads),
                           ("split", "", split), ("speakers", t("settings.voices"), speakers))
        group.addWidget(label(t("settings.recognition_hint")))
        page.addStretch()

    def editor(self):
        page = self.page(t("settings.editor"))
        qualities = [(text, i) for i, (text, _) in enumerate(previews())]
        group = self.group(page, t("settings.preview"),
                           ("quality", t("settings.quality"), combo(qualities)),
                           ("rate", t("settings.speed"), combo(RATES)),
                           ("zoom", t("settings.zoom"), combo(zooms())),
                           ("follow", "", QCheckBox(t("settings.follow"))),
                           ("preview", "", QCheckBox(t("settings.frame"))))
        self.style_summary = label()
        group.addLayout(row(button(t("settings.style_action"), self.choose_style), self.style_summary))
        group = self.group(page, t("settings.repeat"),
                           ("fragment_model", t("settings.model"), combo(MODELS)),
                           ("fragment_language", t("settings.language"), combo(languages())),
                           ("fragment_device", t("settings.device"), combo(devices())))
        group.addWidget(label(t("settings.repeat_hint")))
        page.addStretch()

    def models(self):
        page = self.page(t("settings.models"))
        self.space = label()
        self.refresh = button(t("settings.refresh"), self.refresh_model)
        self.cancel_model = button(t("settings.stop"), self.stop_model)
        self.cancel_model.hide()
        page.addLayout(row(self.space, None, self.refresh, self.cancel_model))
        self.model_rows = {}
        whisper = self.group(page, t("models.speech"))
        for title, key in MODELS:
            self.model_row(whisper, title, tr.WHISPER_MODELS[key])
        voices = self.group(page, t("models.speaker_tools"))
        self.model_row(voices, t("models.wespeaker"), tr.SPEAKER)
        self.model_row(voices, t("models.moss"), cache.MOSS)
        self.model_status, self.download_model, _ = self.model_rows[cache.MOSS]
        self.import_model = button(t("models.moss_file"), self.local_model)
        voices.addLayout(row(self.import_model, label(t("models.checksum"))))
        page.addWidget(label(t("models.cache_hint")))
        page.addStretch()
        self.refresh_model()

    def model_row(self, group, title, repo):
        caption = label()
        caption.setProperty("title", title)
        fetch = button(t("models.download"), lambda: self.fetch_model(repo))
        remove = button(t("models.remove"), lambda: self.remove_model(repo))
        self.model_rows[repo] = (caption, fetch, remove)
        group.addLayout(row(caption, None, fetch, remove))

    def refresh_model(self):
        try:
            free = t("models.space", free=f"{cache.free_space() / 1e9:.2f}")
        except OSError:
            free = t("models.unknown_space")
        self.space.setText(f"{free} · {tr.HUB}")
        for repo, (caption, fetch, remove) in self.model_rows.items():
            title = caption.property("title")
            try:
                item = cache.inspect(repo)
            except (OSError, RuntimeError):
                caption.setText(t("models.no_cache", title=title))
                fetch.setEnabled(False)
                remove.setEnabled(False)
                continue
            state = t("models.installed") if not item.missing else (t("models.partial") if item.present else t("common.no"))
            caption.setText(t("models.model_status", title=title, size=f"{item.size / 1e6:.1f}", state=state))
            caption.setToolTip(str(item.path))
            fetch.setText(t("models.download_size", size=f"{item.missing / 1e6:.1f}") if item.missing else
                          (t("models.retry") if repo == cache.MOSS else t("models.cached")))
            fetch.setEnabled(bool(item.missing or repo == cache.MOSS))
            remove.setEnabled(item.present)

    def remove_model(self, repo):
        if self.process:
            return
        try:
            item = cache.inspect(repo)
            plan = cache.removal_plan(repo, item.path)
            title = self.model_rows[repo][0].property("title")
            if message(self, t("models.confirm_remove", title=title, path=item.path.absolute()),
                       ask=True):
                cache.remove(repo, item.path, plan)
                self.status.setText(t("models.removed"))
        except ValueError as error:
            self.status.setText(str(error))
        except (OSError, RuntimeError):
            self.status.setText(t("models.remove_failed"))
        self.refresh_model()

    def fetch_model(self, repo=cache.MOSS):
        form = getattr(self.parent(), "transcription", None)
        if (self.fields["offline"].isChecked() or (form and form.offline.isChecked())
                or os.getenv("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes", "on")):
            self.status.setText(t("models.offline_model"))
            return
        if repo != cache.MOSS and not tr.PYTHON.is_file():
            self.status.setText(t("models.install_env"))
            return
        try:
            item = cache.inspect(repo)
            needed = separation.SIZE if repo == cache.MOSS else item.missing
            if not needed:
                self.refresh_model()
                return
            if needed > cache.free_space():
                self.status.setText(t("models.low_space"))
                return
        except (OSError, RuntimeError):
            self.status.setText(t("models.cache_failed"))
            return
        name = "mhavo/mossformer2-ss-16k-onnx" if repo == cache.MOSS else repo
        if message(self, t("models.confirm_download", model=name, size=max(1, round(needed / 1e6)), path=item.path.absolute()),
                   ask=True):
            if repo == cache.MOSS:
                self.install_model()
            else:
                self.install_model(repo=repo, limit=needed)

    def local_model(self):
        source, _ = QFileDialog.getOpenFileName(self, t("models.choose", name=separation.FILENAME), "", "ONNX (*.onnx)")
        if source:
            self.install_model(source)

    def install_model(self, source=None, *, repo=cache.MOSS, limit=0):
        if self.process:
            return
        moss = repo == cache.MOSS
        self.partial = self.guard = None
        try:
            self.guard = host.model_guard(tr.HUB, exclusive=True)
            if moss:
                target = separation.model_path(tr.HUB)
                target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                cache.plain(target.parent, directory=True)
                with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as file:
                    self.partial = Path(file.name)
            self.total = separation.SIZE if moss else cache.inspect(repo).missing
        except (OSError, ValueError, RuntimeError):
            if self.guard:
                self.guard.close()
            self.status.setText(t("models.cache_busy"))
            return
        self.installing = True
        self.install_repo = repo
        self.install_name = self.model_rows[repo][0].property("title")
        self.cancelled = False
        self.cancel_model.show()
        self.status.setText(t("models.preparing", model=self.install_name))
        self.enable_commands(False)
        process = self.process = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        if moss:
            for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
                env.remove(name)
        env.insert("HF_HUB_DISABLE_TELEMETRY", "1")
        env.insert("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
        env.insert("HF_HUB_CACHE", str(tr.HUB))
        process.setProcessEnvironment(env)
        process.readyReadStandardOutput.connect(self.model_progress)
        process.finished.connect(self.finish_model)
        process.errorOccurred.connect(lambda error: self.finish_model(1)
                                      if error == QProcess.FailedToStart else None)
        args = ["-B", "-X", "utf8", "-u"]
        if moss:
            args.extend([separation.__file__, str(self.partial)])
            if source:
                args.append(source)
        else:
            args.extend([cache.__file__, repo, str(limit)])
        process.start(sys.executable if moss else str(tr.PYTHON), args)

    def model_progress(self):
        while self.process and self.process.canReadLine():
            line = bytes(self.process.readLine()).strip()
            if line.isdigit():
                self.status.setText(t("models.progress", model=self.install_name,
                                      done=f"{int(line) / 1e6:.1f}", total=f"{self.total / 1e6:.1f}"))

    def stop_model(self):
        if self.installing:
            self.cancelled = True
            self.process.kill()

    def finish_model(self, code):
        process, self.process = self.process, None
        self.installing = False
        self.cancel_model.hide()
        try:
            if self.cancelled:
                self.status.setText(t("models.cancelled", model=self.install_name))
            elif code or process.exitStatus() != QProcess.NormalExit:
                self.status.setText(t("models.install_failed"))
            else:
                if self.partial:
                    self.partial.replace(separation.model_path(tr.HUB))
                if cache.inspect(self.install_repo).missing:
                    self.status.setText(t("models.missing"))
                else:
                    self.status.setText(t("models.success", model=self.install_name))
        except (OSError, RuntimeError):
            self.status.setText(t("models.write_failed"))
        finally:
            self.guard.close()
            process.deleteLater()
            self.enable_commands(True)
            if self.partial:
                try:
                    self.partial.unlink(missing_ok=True)
                except OSError:
                    self.status.setText(t("models.cleanup_failed", path=self.partial))

    def enable_commands(self, enabled):
        for control in (self.check, self.shortcut, self.import_model, self.refresh):
            control.setEnabled(enabled)
        if enabled:
            self.refresh_model()
        else:
            for _, fetch, remove in self.model_rows.values():
                fetch.setEnabled(False)
                remove.setEnabled(False)

    def paths(self):
        page = self.page(t("settings.paths"))
        group = self.group(page, t("settings.paths_restart"),
                           ("ffmpeg", t("settings.tools"), FileField(t("settings.detect"), folder=True)),
                           ("hub", t("settings.hub"), FileField(str(tr.HUB), folder=True)),
                           ("cache", t("settings.cache"), FileField(t("settings.default_path"), folder=True)))
        group.addWidget(label(t("settings.path_hint")))
        group = self.group(page, t("settings.local"))
        group.addWidget(label(t("settings.locations", settings=self.store.path, terms=tr.TERMS, environment=tr.VENV)))
        page.addStretch()

    def system(self):
        page = self.page(t("settings.system"))
        group = self.group(page, t("settings.token"))
        self.token_status = label()
        self.write_token = button(t("settings.add"), self.set_token)
        self.erase_token = button(t("models.remove"), self.remove_token)
        group.addLayout(row(self.token_status, None, self.write_token, self.erase_token))
        protection = t("settings.dpapi") if host.WINDOWS else t("settings.private")
        group.addWidget(label(t("settings.token_hint", protection=protection)))
        self.refresh_token()
        group = self.group(page, t("settings.check"))
        self.check = button(t("settings.dependencies"), lambda: self.run("check"))
        self.shortcut = button(t("settings.shortcut"), self.create_shortcut)
        self.shortcut.setVisible(host.WINDOWS)
        group.addLayout(row(self.check, self.shortcut, None))
        self.report = QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setPlaceholderText(t("settings.check_hint"))
        group.addWidget(self.report, 1)

    def populate(self, settings):
        for key, field in self.fields.items():
            value = getattr(settings, key)
            override = self.store.overrides.get(key)
            if override:
                if key in PATHS:
                    value = str(tr.HUB) if key == "hub" else os.getenv(override)
                elif key == "offline":
                    value = os.getenv(override, "").lower() in ("1", "true", "yes", "on")
                else:
                    value = (os.getenv(override) == "1") == (key == "debug_shutdown")
            if isinstance(field, FileField):
                field.edit.setText(value)
            elif isinstance(field, QComboBox):
                if key == "ui_language" and value not in i18n.languages():
                    value = i18n.current_language()
                field.setCurrentIndex(field.findData(value))
            elif isinstance(field, QCheckBox):
                field.setChecked(value)
            else:
                field.setValue(value)
        self.show_style(settings.style)

    def show_style(self, style):
        self.subtitle_style = style
        self.style_summary.setText(f"{style.font}  ·  {style.size}  ·  {style.color}")

    def choose_style(self):
        dialog = StyleDialog(self, self.subtitle_style, lambda style: None)
        dialog.setWindowTitle(t("settings.style"))
        try:
            if dialog.exec() == QDialog.Accepted:
                self.show_style(dialog.value())
        finally:
            dialog.deleteLater()

    def reset(self):
        self.populate(Settings())
        self.status.setText(t("settings.reset"))

    def apply(self):
        previous = self.store.settings
        values = {}
        for key, field in self.fields.items():
            if self.store.overrides.get(key):
                continue
            if isinstance(field, FileField):
                value = field.value()
                if value and value != getattr(previous, key):
                    folder = Path(value)
                    try:
                        if not valid_path(value):
                            raise ValueError(t("settings.absolute"))
                        if folder.exists() and not folder.is_dir():
                            raise ValueError(t("settings.folder"))
                        if key == "ffmpeg":
                            for tool in ("ffmpeg", "ffprobe"):
                                path = folder / (tool + ".exe" if host.WINDOWS else tool)
                                if not path.is_file() or not os.access(path, os.X_OK):
                                    raise ValueError(t("settings.missing_tools"))
                    except (OSError, ValueError) as error:
                        self.status.setText(str(error) if isinstance(error, ValueError) else t("settings.unavailable"))
                        for index in range(self.tabs.count()):
                            if self.tabs.widget(index).isAncestorOf(field):
                                self.tabs.setCurrentIndex(index)
                                break
                        field.edit.setFocus()
                        return False
            elif isinstance(field, QComboBox):
                if field.currentIndex() < 0:
                    continue
                value = field.currentData()
            elif isinstance(field, QCheckBox):
                value = field.isChecked()
            else:
                value = field.value()
            values[key] = value
        settings = replace(previous, style=self.subtitle_style, **values)
        try:
            self.store.update(settings=settings, baseline=self.baseline)
        except (OSError, RuntimeError, ValueError):
            self.status.setText(t("settings.save_failed"))
            return False
        settings = self.baseline = self.store.settings
        self.populate(settings)
        self.apply_changes(previous)
        restart = any(getattr(settings, key) != getattr(self.store.startup, key)
                      for key in (*PATHS, "debug_shutdown", "ui_language"))
        self.status.setText(t("settings.restart") if restart else t("settings.saved"))
        return True

    def save(self):
        if self.apply():
            self.accept()

    def refresh_token(self):
        try:
            exists = tr.TOKEN.is_file()
        except OSError:
            self.token_status.setText(t("settings.token_check_failed"))
            self.erase_token.setEnabled(False)
            return
        state = t("settings.token_present") if exists else t("settings.token_absent")
        self.token_status.setText(state + (t("settings.token_override") if os.getenv("HF_TOKEN") else ""))
        self.write_token.setText(t("settings.replace") if exists else t("settings.add"))
        self.erase_token.setEnabled(exists)

    def set_token(self):
        value, ok = QInputDialog.getText(self, t("settings.token"), t("settings.save_token"),
                                         QLineEdit.Password)
        if ok and value.strip():
            try:
                tr.save_token(value.strip())
            except (SystemExit, OSError, ValueError, RuntimeError):
                self.token_status.setText(t("settings.token_save_failed"))
            else:
                self.refresh_token()

    def remove_token(self):
        if not message(self, t("settings.confirm_delete"), ask=True):
            return
        try:
            tr.check_token_location()
            tr.TOKEN.unlink(missing_ok=True)
        except (OSError, RuntimeError, SystemExit):
            self.token_status.setText(t("settings.token_delete_failed"))
        else:
            self.refresh_token()

    def create_shortcut(self):
        if message(self, t("settings.confirm_shortcut"), ask=True):
            self.run("shortcut")

    def run(self, stage):
        if self.process:
            return
        self.enable_commands(False)
        self.report.setPlainText(t("settings.running"))
        process = self.process = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
            env.remove(name)
        env.insert("HF_HUB_OFFLINE", "1")
        env.insert(i18n.WORKER_LANGUAGE, i18n.current_language())
        process.setProcessEnvironment(env)
        process.setProcessChannelMode(QProcess.MergedChannels)
        process.finished.connect(self.finished_check)
        process.errorOccurred.connect(lambda error: self.finished_check(1)
                                      if error == QProcess.FailedToStart else None)
        script = Path(__file__).with_name("windows_setup.py")
        process.start(sys.executable, ["-B", "-X", "utf8", str(script), stage])

    def finished_check(self, code):
        process, self.process = self.process, None
        output = bytes(process.readAllStandardOutput()).decode("utf-8", errors="replace")
        self.report.setPlainText(output or (t("settings.command_failed") if code else t("settings.done")))
        process.deleteLater()
        self.enable_commands(True)

    def done(self, result):
        if self.installing:
            self.status.setText(t("settings.wait_install"))
            return
        if self.process:
            self.status.setText(t("settings.wait_check"))
            return
        super().done(result)

"""Редактор реплік та субтитрів."""

from bisect import bisect_left, bisect_right
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import accumulate
import math
import os
from pathlib import Path
import re
import sqlite3
import sys
from time import monotonic

import PySide6
from PySide6.QtCore import QAbstractTableModel, QModelIndex
from PySide6.QtGui import QTextDocument
from PySide6.QtWidgets import QApplication, QHeaderView, QStyle, QStyledItemDelegate, QTableView
from PySide6.QtCore import QBuffer, QIODevice, QProcess, QProcessEnvironment, QRectF, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import (
    QColor, QFont, QFontMetricsF, QImage, QKeySequence, QPainter, QPainterPath, QPen, QShortcut,
    QTextCharFormat, QTextCursor,
)
from PySide6.QtWidgets import (
    QCheckBox, QColorDialog, QComboBox, QDialog, QFileDialog, QFontComboBox, QFormLayout,
    QInputDialog, QLineEdit, QListWidget, QListWidgetItem, QMenu, QPlainTextEdit, QScrollArea, QScrollBar,
    QSlider, QSpinBox, QSplitter, QTextEdit, QVBoxLayout, QWidget,
)

from i18n import normalize_filter, speaker_label, speaker_number, t
import host
import separation
import transcribe as tr
import voice_library as voices
from gui_bridge import VoiceJob
from editor import Fragment, Project, Style, TimeRange, milliseconds, timestamp
from gui_settings import devices, languages, previews, RATES, zooms, Settings
from gui_widgets import button, combo, label, message, panel, row
from subtitles import Cancelled, MediaTask, VoiceComparison, cues

try:
    from PySide6.QtMultimedia import QAudioOutput, QMediaMetaData, QMediaPlayer, QVideoFrame, QVideoSink
except (ImportError, OSError):
    QMediaPlayer = None


COLORS = ("#79e3c9", "#98baff", "#ffc485", "#f6aadb", "#c8afff", "#9ae5ff", "#e8ec9a")
PROJECT = "editor.filter"
ERRORS = (OSError, ValueError, sqlite3.Error)
PLAYER_HINT = "editor.player_hint"


def active_index(items, ms, ends=None):
    i = bisect_right(items, ms, key=lambda x: x.start) - 1
    # Після короткої вставки знову може звучати довша попередня репліка.
    while i >= 0 and items[i].end <= ms:
        if ends is not None and ends[i] <= ms:
            return -1
        i -= 1
    return i


def qt_offset(text, index):
    return len(text[:index].encode("utf-16-le")) // 2


def threshold_box(value=70):
    box = QSpinBox()
    box.setRange(0, 100)
    box.setSuffix(" %")
    box.setValue(value)
    box.setToolTip(t("editor.threshold_hint"))
    return box


def warning_format():
    fmt = QTextCharFormat()
    fmt.setBackground(QColor("#794313"))
    fmt.setForeground(QColor("#ffedac"))
    fmt.setUnderlineColor(QColor("#ffc485"))
    fmt.setUnderlineStyle(QTextCharFormat.SingleUnderline)
    return fmt


class Phrase(QPlainTextEdit):
    wordClicked = Signal(int)

    def __init__(self):
        super().__init__()
        self.untimed = []
        self.warnings = []
        self.marked = None

    def offsets(self):
        cursor = self.textCursor()
        data = self.toPlainText().encode("utf-16-le")
        return tuple(len(data[:2*n].decode("utf-16-le")) for n in (cursor.selectionStart(), cursor.selectionEnd()))

    def mouseDoubleClickEvent(self, event):
        super().mouseDoubleClickEvent(event)
        self.wordClicked.emit(self.offsets()[0])

    def word_cursor(self, word):
        text = self.toPlainText()
        cursor = self.textCursor()
        cursor.setPosition(qt_offset(text, word.first))
        cursor.setPosition(qt_offset(text, word.last), QTextCursor.KeepAnchor)
        return cursor

    def highlight(self, words):
        self.warnings = []
        for word in words:
            mark = QTextEdit.ExtraSelection()
            mark.cursor = self.word_cursor(word)
            mark.format = warning_format()
            self.warnings.append(mark)
        self.mark(self.marked, force=True)

    def mark(self, word, *, force=False):
        if not force and self.marked == word:
            return
        self.marked = word
        marks = self.untimed + self.warnings
        if word:
            mark = QTextEdit.ExtraSelection()
            mark.cursor = self.word_cursor(word)
            mark.format.setBackground(QColor("#25594f"))
            marks.append(mark)
        self.setExtraSelections(marks)

    def mark_untimed(self, line, threshold):
        self.untimed = []
        words = iter(line.words)
        word = next(words, None)
        for part in re.finditer(r"\S+", line.text):
            while word and word.first < part.start():
                word = next(words, None)
            if word and word.first < part.end():
                continue
            mark = QTextEdit.ExtraSelection()
            mark.cursor = self.textCursor()
            mark.cursor.setPosition(qt_offset(line.text, part.start()))
            mark.cursor.setPosition(qt_offset(line.text, part.end()), QTextCursor.KeepAnchor)
            mark.format.setUnderlineStyle(QTextCharFormat.DotLine)
            mark.format.setUnderlineColor(QColor("#ffc485"))
            self.untimed.append(mark)
        self.marked = None
        self.highlight(w for w in line.words if w.doubtful(threshold))


def preview_image(frame, height):
    image = frame.toImage()
    if height and image.height() > height:
        return image.scaledToHeight(height, Qt.FastTransformation)
    return image


def submit_preview(executor, frame, height):
    def convert():
        nonlocal frame
        try:
            return preview_image(frame, height)
        finally:
            # Future.done() може випередити очищення аргументів у ThreadPoolExecutor.
            del frame

    return executor.submit(convert)


def delete_player(player, name, pending):
    # Після Esc або закриття діалогу попередній плеєр ще може чекати на deleteLater.
    ticket = object()
    pending.add(ticket)

    def destroyed():
        host.trace_shutdown(f"{name} destroyed")
        # QObject.destroyed надходить до завершення деструктора й видалення дочірніх об'єктів.
        QTimer.singleShot(0, lambda: pending.remove(ticket))

    player.destroyed.connect(destroyed)
    host.trace_shutdown(f"{name} scheduling deletion")
    player.deleteLater()
    host.trace_shutdown(f"{name} deletion queued")


def memory_usage():
    try:
        return t("editor.memory", size=host.working_set() // 1048576)
    except (OSError, ValueError, IndexError, AttributeError):
        return "—"


class Screen(QWidget):
    """Кадр і титри в одному віджеті, включно з режимом без Qt Multimedia."""

    def __init__(self, executor):
        super().__init__()
        self.executor = executor
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.timeout.connect(self.sample)
        self.pending = self.sink = self.last_pts = None
        self.discard = False
        self.frames = 0
        self.setMinimumSize(300, 154)
        self.image = QImage()
        self.style_data = Style()
        self.cue = None
        self.active_words = ()
        self.ms = 0

    def reset_frame(self):
        self.discard = True
        self.last_pts = None
        self.image = QImage()
        self.update()

    def preview(self, sink=None, height=0, fps=0):
        self.reset_frame()
        self.sink, self.height_limit = sink, height
        if sink is not None:
            self.timer.start((1000 + fps - 1) // fps)
        elif not self.pending:
            self.timer.stop()

    def sample(self):
        # У чергу Qt не потрапляють кадри. Поки триває конвертація, сховище Qt
        # самостійно замінює попередній кадр останнім, навіть за повільного GUI.
        if self.pending:
            if not self.pending.done():
                return
            job, self.pending = self.pending, None
            if not self.discard:
                self.image = job.result()
                if not self.image.isNull():
                    self.frames += 1
                self.update()
        if self.sink is None:
            self.timer.stop()
            return
        frame = self.sink.videoFrame()
        if frame.isValid() and (frame.startTime() < 0 or frame.startTime() != self.last_pts):
            self.last_pts = frame.startTime()
            self.discard = False
            self.pending = submit_preview(self.executor, frame, self.height_limit)

    def paintEvent(self, event):
        painter = QPainter(self)
        try:
            painter.fillRect(self.rect(), QColor("#070a11"))
            rect = QRectF(self.rect())
            if not self.image.isNull():
                size = self.image.size().scaled(self.size(), Qt.KeepAspectRatio)
                rect = QRectF(0, 0, size.width(), size.height())
                rect.moveCenter(QRectF(self.rect()).center())
                painter.drawImage(rect, self.image)
            else:
                painter.setPen(QColor("#8190a9"))
                painter.drawText(self.rect(), Qt.AlignCenter, t("editor.preview") if not self.cue else "")
            if self.cue:
                self.draw_caption(painter, rect)
        finally:
            painter.end()

    def draw_caption(self, painter, rect):
        style = self.style_data
        painter.setRenderHint(QPainter.Antialiasing)
        painter.translate(rect.topLeft())
        painter.scale(rect.width()/1280, rect.height()/720)
        font = QFont(style.font)
        font.setPixelSize(style.size)
        metrics = QFontMetricsF(font)
        rows = self.cue.text.splitlines()
        height = metrics.height() * len(rows)
        y = {2: 680-height, 5: (720-height)/2, 8: 40}[style.position]
        first = 0
        for text in rows:
            width = metrics.horizontalAdvance(text)
            x = (1280-width)/2
            if style.background:
                painter.fillRect(QRectF(x-6, y-6, width+12, metrics.height()+12), QColor(0, 0, 0, 145))
            path = QPainterPath()
            path.addText(x, y + metrics.ascent(), font, text)
            if style.outline:
                painter.strokePath(path, QPen(QColor("black"), 2*style.outline))
            painter.fillPath(path, QColor(style.color))
            for active in self.active_words:
                if not first <= active.first < first + len(text):
                    continue
                start = metrics.horizontalAdvance(text[:active.first-first])
                end = metrics.horizontalAdvance(text[:active.last-first])
                painter.save()
                painter.setClipRect(QRectF(x+start, y, end-start, metrics.height()))
                painter.fillPath(path, QColor(style.accent))
                painter.restore()
            first += len(text) + 1
            y += metrics.height()


class Timeline(QWidget):
    seek = Signal(int)
    seekSelected = Signal(int)
    panned = Signal(float)
    zoomed = Signal(float, float)
    select = Signal(int)
    edgePressed = Signal(int, str)
    moved = Signal(int, str, int)
    rangePressed = Signal()
    rangeChanged = Signal()
    LEFT = 114
    TOP = 56
    HEIGHT = 26

    def __init__(self):
        super().__init__()
        self.setMouseTracking(True)
        self.setToolTip(t("editor.timeline_hint"))
        self.peaks = None
        self.wave_key = None
        self.lines = []
        self.ends = []
        self.colors = {}
        self.ms = self.left = 0
        self.span = self.total = 1
        self.selected = -1
        self.drag = None
        self.range_start = self.range_end = self.range_drag = None
        self.range_limit = 0
        self.pan_origin = None
        self.blocks = []

    def tracks(self, lines, colors):
        self.lines, self.colors = lines, colors
        self.ends = list(accumulate((line.end for line in lines), max))
        self.setFixedHeight(self.TOP + self.HEIGHT*len(colors))
        self.update()

    def x(self, ms):
        return self.LEFT + (ms-self.left) * max(1, self.width()-self.LEFT) / self.span

    def time_at(self, x):
        ms = self.left + (x-self.LEFT) * self.span / max(1, self.width()-self.LEFT)
        return max(0, min(round(ms), self.total))

    def set_range(self, start=None, end=None):
        self.range_start, self.range_end = start, end
        self.rangeChanged.emit()
        self.update()

    def range_handle(self, point):
        if point.x() < self.LEFT or not 18 <= point.y() < self.TOP:
            return None
        handles = [(abs(self.x(ms)-point.x()), side) for side, ms in
                   (("start", self.range_start), ("end", self.range_end))
                   if ms is not None and self.left <= ms <= self.left + self.span]
        if handles and min(handles)[0] <= 7:
            return min(handles)[1]

    @classmethod
    def track_label(cls, speaker, metrics):
        mode = Qt.ElideMiddle if speaker_number(speaker or "") else Qt.ElideRight
        return metrics.elidedText(speaker or t("editor.unnamed"), mode, cls.LEFT - 8)

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#141d2c"))
        p.setPen(QColor("#acb9d3"))
        p.drawText(5, 17, t("editor.sound"))
        for n in range(4):
            ms = self.left + self.span*n//4
            stamp = timestamp(ms)
            p.drawText(int(self.x(ms))+2, 15, stamp if self.span < 4000 else stamp[:-4])
        if self.peaks:
            p.setPen(QColor("#5ba398"))
            key = id(self.peaks), self.left, self.span, self.width(), self.total
            if self.wave_key != key:
                self.wave_key = key
                self.wave_path = QPainterPath()
                for x in range(self.LEFT, self.width()):
                    i, j = self.time_at(x)//50, self.time_at(x+1)//50
                    h = max(self.peaks[i:max(i+1, j)], default=0) * 18 // 128
                    self.wave_path.moveTo(x, 35-h)
                    self.wave_path.lineTo(x, 35+h)
            p.drawPath(self.wave_path)
        elif self.peaks is None:
            p.drawText(self.LEFT, 41, t("editor.building"))
        else:
            p.drawText(self.LEFT, 41, t("editor.unavailable"))
        tracks = {}
        for n, (speaker, color) in enumerate(self.colors.items()):
            y = self.TOP + n*self.HEIGHT
            tracks[speaker] = y
            p.setPen(color)
            name = self.track_label(speaker, p.fontMetrics())
            p.drawText(4, y+17, name)
        p.setClipRect(self.LEFT, 0, self.width()-self.LEFT, self.height())
        self.blocks = []
        first = bisect_right(self.ends, self.left - 1)
        for i in range(first, len(self.lines)):
            line = self.lines[i]
            if line.start > self.left+self.span:
                break
            if line.end < self.left:
                continue
            a, b = self.x(line.start), self.x(line.end)
            if self.drag and self.drag[0] == i:
                if self.drag[1] == "start":
                    a = self.x(self.drag[2])
                else:
                    b = self.x(self.drag[2])
            rect = QRectF(a, tracks[line.speaker]+2, max(2, b-a), self.HEIGHT-4)
            self.blocks.append((i, rect))
            color = self.colors[line.speaker]
            p.setPen(QPen(QColor("white") if i == self.selected else color, 2 if i == self.selected else 1))
            p.setBrush(color.darker(235))
            p.drawRoundedRect(rect, 3, 3)
            if rect.width() > 32:
                p.drawText(rect.adjusted(6, 0, -6, 0), Qt.AlignVCenter,
                           p.fontMetrics().elidedText(line.text, Qt.ElideRight, int(rect.width()-12)))
        a, b = self.range_start, self.range_end
        if a is not None and b is not None and a < b:
            left, right = max(a, self.left), min(b, self.left + self.span)
            if left < right:
                p.fillRect(QRectF(self.x(left), 18, self.x(right)-self.x(left), self.height()-18),
                           QColor(255, 161, 67, 48))
        if self.left <= self.ms <= self.left + self.span:
            x = int(self.x(self.ms))
            p.setPen(QPen(QColor("#ffedac"), 2))
            p.drawLine(x, 0, x, self.height())
        for ms, offset in ((a, 0), (b, -7)):
            if ms is not None and self.left <= ms <= self.left + self.span:
                x = min(self.width()-1, round(self.x(ms)))
                p.setPen(QPen(QColor("#ffa143"), 2))
                p.drawLine(x, 18, x, self.TOP-1)
                p.fillRect(x+offset, 18, 8, 9, QColor("#ffa143"))
        p.end()

    def hit(self, point):
        for i, rect in sorted(self.blocks, key=lambda pair: pair[0] != self.selected):
            if rect.adjusted(-3, 0, 3, 0).contains(point):
                left = abs(point.x()-rect.left())
                right = abs(point.x()-rect.right())
                if min(left, right) < 6:
                    return i, "start" if left < right else "end"
                return i, None
        return -1, None

    def wheelEvent(self, event):
        if self.drag or self.pan_origin or self.range_drag:
            event.accept()
            return
        pixels = event.pixelDelta()
        delta = event.angleDelta() if pixels.isNull() else pixels
        width = max(1, self.width() - self.LEFT)
        if event.modifiers() & Qt.ControlModifier:
            fraction = max(0, min(1, (event.position().x() - self.LEFT) / width))
            self.zoomed.emit((delta.y() or delta.x()) / 120, fraction)
        elif event.modifiers() & Qt.ShiftModifier or abs(delta.x()) > abs(delta.y()):
            distance = delta.x() or delta.y()
            self.panned.emit(self.left - self.span * distance / (1200 if pixels.isNull() else width))
        else:
            event.ignore()  # Звичайне колесо прокручує доріжки у QScrollArea.
            return
        event.accept()

    def mousePressEvent(self, event):
        if event.button() == Qt.MiddleButton and not self.drag and not self.range_drag:
            self.pan_origin = event.position().x(), self.left
            self.setCursor(Qt.ClosedHandCursor)
            return
        if self.pan_origin or event.button() != Qt.LeftButton or event.position().x() < self.LEFT:
            return
        if event.modifiers() & Qt.ShiftModifier:
            self.seekSelected.emit(self.time_at(event.position().x()))
            return
        handle = self.range_handle(event.position())
        if handle:
            ms = self.range_start if handle == "start" else self.range_end
            self.rangePressed.emit()
            self.range_drag = handle, self.time_at(event.position().x()) - ms
            self.setCursor(Qt.SizeHorCursor)
            return
        i, side = self.hit(event.position())
        if side:
            self.edgePressed.emit(i, side)
            if self.drag:
                self.drag_offset = self.time_at(event.position().x()) - self.drag[2]
        elif i >= 0:
            self.select.emit(i)
        else:
            self.seek.emit(self.time_at(event.position().x()))

    def mouseMoveEvent(self, event):
        if self.pan_origin:
            origin, left = self.pan_origin
            self.panned.emit(left + (origin - event.position().x()) * self.span / max(1, self.width()-self.LEFT))
        elif self.range_drag:
            side, offset = self.range_drag
            ms = max(0, min(self.range_limit, self.time_at(event.position().x()) - offset))
            if side == "start":
                self.set_range(ms, self.range_end)
            else:
                self.set_range(self.range_start, ms)
        elif self.drag:
            i, side, _ = self.drag
            ms = self.time_at(event.position().x()) - self.drag_offset
            self.drag = (i, side, max(0, min(ms, self.total)))
            self.update()
        else:
            edge = self.range_handle(event.position()) or self.hit(event.position())[1]
            self.setCursor(Qt.SizeHorCursor if edge else Qt.PointingHandCursor)

    def mouseReleaseEvent(self, event):
        if self.pan_origin and event.button() == Qt.MiddleButton:
            self.pan_origin = None
            self.unsetCursor()
        elif self.range_drag and event.button() == Qt.LeftButton:
            self.range_drag = None
            self.unsetCursor()
        elif self.drag and event.button() == Qt.LeftButton:
            change, self.drag = self.drag, None
            self.moved.emit(*change)
            self.update()


class StyleDialog(QDialog):
    def __init__(self, parent, style, preview):
        super().__init__(parent)
        self.setWindowTitle(t("style.title"))
        self.preview = preview
        self.font_name = QFontComboBox()
        self.font_name.setCurrentFont(QFont(style.font))
        self.size_px = QSpinBox()
        self.size_px.setRange(12, 90)
        self.size_px.setValue(style.size)
        self.stroke = QSpinBox()
        self.stroke.setRange(0, 8)
        self.stroke.setValue(style.outline)
        self.position = combo([(t("style.bottom"), 2), (t("style.center"), 5), (t("style.top"), 8)])
        self.position.setCurrentIndex(self.position.findData(style.position))
        self.box = QCheckBox(t("style.dark"))
        self.box.setChecked(style.background)
        self.highlight = QCheckBox(t("style.highlight"))
        self.highlight.setChecked(style.highlight)
        self.color = button(style.color, lambda: self.choose(self.color))
        self.accent = button(style.accent, lambda: self.choose(self.accent))
        for field in (self.color, self.accent):
            field.setStyleSheet("color:" + field.text())
        layout = QFormLayout(self)
        layout.addRow(t("style.font"), self.font_name)
        layout.addRow(t("style.size"), self.size_px)
        layout.addRow(t("style.color"), self.color)
        layout.addRow(t("style.outline"), self.stroke)
        layout.addRow(t("style.position"), self.position)
        layout.addRow(self.box)
        layout.addRow(self.highlight)
        layout.addRow(t("style.accent"), self.accent)
        layout.addRow(row(button(t("settings.cancel"), self.reject), button(t("settings.apply"), self.accept, "primary")))
        for signal in (self.size_px.valueChanged, self.stroke.valueChanged, self.position.currentIndexChanged,
                       self.box.toggled, self.highlight.toggled, self.font_name.currentFontChanged):
            signal.connect(self.changed)

    def choose(self, field):
        value = QColorDialog.getColor(QColor(field.text()), self, t("style.choose"))
        if value.isValid():
            field.setText(value.name())
            field.setStyleSheet("color:" + value.name())
            self.changed()

    def changed(self):
        self.preview(self.value())

    def value(self):
        return Style(self.font_name.currentFont().family(), self.size_px.value(), self.color.text(),
                     self.stroke.value(), self.box.isChecked(), self.position.currentData(),
                     self.highlight.isChecked(), self.accent.text())


class ListenerDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.media = parent.project.media if parent.project else None
        self.pending_players = parent.pending_players
        self.player = self.comparison = None

    def listen_status(self, text):
        self.listen.setText(t(text))

    def play(self):
        if not self.player:
            host.trace_shutdown("listen player creating")
            self.player = QMediaPlayer(self)
            self.audio = QAudioOutput(self.player)
            self.player.setAudioOutput(self.audio)
            self.player.mediaStatusChanged.connect(self.media_status)
            self.player.positionChanged.connect(self.position)
            self.player.errorOccurred.connect(lambda: self.listen_status("player.error"))
            if self.comparison:
                # Буфер живе разом із плеєром. Тимчасові WAV вже видалено.
                buffer = QBuffer(self.player)
                buffer.setData(self.comparison.audio[self.track_index])
                buffer.open(QIODevice.ReadOnly)
                self.player.setSourceDevice(buffer, QUrl("fragment.wav"))
            else:
                self.player.setSource(QUrl.fromLocalFile(str(self.media)))
        elif self.player.playbackState() == QMediaPlayer.PlayingState:
            self.player.pause()
            self.listen_status("player.listen")
        elif self.player.mediaStatus() != QMediaPlayer.LoadingMedia:
            self.player.setPosition(self.fragment.start - (self.fragment.audio_start if self.comparison else 0))
            self.player.play()
            self.listen_status("player.stop")

    def media_status(self, status):
        if status == QMediaPlayer.LoadedMedia:
            self.player.setActiveVideoTrack(-1)
            self.play()
        elif status == QMediaPlayer.EndOfMedia:
            self.listen_status("player.listen")

    def position(self, ms):
        if ms >= self.fragment.end - (self.fragment.audio_start if self.comparison else 0):
            self.player.pause()
            self.listen_status("player.listen")

    def stop_listener(self):
        if self.player:
            self.player.blockSignals(True)
            host.trace_shutdown("listen player stopping")
            self.player.stop()
            self.player.setAudioOutput(None)
            delete_player(self.player, "listen player", self.pending_players)
            self.player = self.audio = None
            self.listen_status("player.listen")


class VoiceDialog(ListenerDialog):
    def __init__(self, editor):
        super().__init__(editor)
        self.editor = editor
        self.project = editor.project
        self.library = voices.Library()
        self.job = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.setWindowTitle(t("library.title"))
        self.resize(720, 540)
        layout = QVBoxLayout(self)
        layout.addWidget(label(t("library.scope")))
        self.controls = QWidget()
        layout.addWidget(self.controls)
        form = QVBoxLayout(self.controls)
        form.setContentsMargins(0, 0, 0, 0)
        self.profiles = QComboBox()
        self.profiles.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.profiles.setMinimumContentsLength(20)
        self.rename_btn = button(t("library.rename"), self.rename)
        self.delete_btn = button(t("models.remove"), self.delete)
        form.addLayout(row(self.profiles, self.rename_btn, self.delete_btn))
        self.status = label()
        self.close_btn = button(t("common.close"), self.reject)
        layout.addLayout(row(self.status, self.close_btn))
        self.reload()
        if not self.project or not self.project.lines:
            self.status.setText(t("library.open"))
            self.adjustSize()
            return
        self.revision = self.project.revision
        self.groups = voices.samples(self.project.lines, self.project.duration_ms)
        self.speakers = combo([(name or t("editor.unnamed"), name) for name in self.groups])
        self.samples = QListWidget()
        self.samples.setTextElideMode(Qt.ElideRight)
        self.samples.currentRowChanged.connect(self.select_sample)
        self.listen = button(t("player.listen"), self.play)
        self.listen.setEnabled(False)
        if not QMediaPlayer:
            self.listen.setToolTip(t("library.multimedia"))
        self.add_btn = button(t("library.add_action"), self.add)
        self.find_btn = button(t("library.find"), self.search)
        self.apply_btn = button(t("library.apply"), self.apply_names, "primary")
        self.back_btn = button(t("library.back"), self.show_samples)
        self.hint = label()
        form.addWidget(self.hint)
        form.addLayout(row(self.speakers, None, self.find_btn))
        form.addWidget(self.samples, 1)
        form.addLayout(row(self.listen, None, self.add_btn, self.back_btn, self.apply_btn))
        current = self.project.lines[self.editor.index]
        self.speakers.setCurrentIndex(max(0, self.speakers.findData(current.speaker)))
        self.speakers.currentIndexChanged.connect(self.show_samples)
        self.show_samples()
        if not self.media.is_file():
            self.status.setText(t("library.missing"))
            self.add_btn.setEnabled(False)
            self.find_btn.setEnabled(False)

    def reload(self):
        self.saved = self.library.profiles()
        self.profiles.clear()
        for profile in self.saved:
            suffix = "" if profile.vector else t("library.unavailable")
            self.profiles.addItem(profile.name + suffix)
        self.profiles.setPlaceholderText(t("library.empty"))
        if self.saved:
            self.profiles.setCurrentIndex(0)
        for widget in (self.rename_btn, self.delete_btn):
            widget.setEnabled(bool(self.saved))

    def rename(self):
        profile = self.saved[self.profiles.currentIndex()]
        name, ok = QInputDialog.getText(self, t("library.rename_title"), t("library.new_name"), text=profile.name)
        if ok:
            try:
                self.library.rename(profile, name)
                self.reload()
                self.profiles.setCurrentText(name.strip())
                self.status.setText(t("library.renamed"))
            except ERRORS as exc:
                message(self, str(exc))

    def delete(self):
        profile = self.saved[self.profiles.currentIndex()]
        if message(self, t("library.confirm", name=profile.name), ask=True):
            try:
                self.library.delete(profile)
                self.reload()
                self.status.setText(t("library.deleted"))
            except ERRORS as exc:
                message(self, str(exc))

    def show_samples(self):
        self.hint.setText(t("library.samples"))
        group = self.groups.get(self.speakers.currentData(), [])
        current = self.project.lines[self.editor.index]
        self.show_rows([(line, "") for line in group], current)
        self.status.setText("" if group else t("library.none"))
        self.add_btn.setEnabled(bool(group) and self.media.is_file())

    def show_rows(self, rows, current=None):
        self.stop_listener()
        self.samples.clear()
        self.rows = rows
        review = current is None
        for widget in (self.add_btn, self.speakers, self.find_btn):
            widget.setVisible(not review)
        for widget in (self.back_btn, self.apply_btn):
            widget.setVisible(review)
        for widget in (self.rename_btn, self.delete_btn):
            widget.setEnabled(bool(self.saved) and not review)
        selected = 0
        for i, (line, name) in enumerate(rows):
            a, b = voices.interval(line)
            prefix = f"{line.speaker} → {name}   ·   " if name else ""
            item = QListWidgetItem(f"{prefix}{timestamp(a)}   {line.text}")
            item.setToolTip(f"{timestamp(a)} — {timestamp(b)}")
            item.setCheckState(Qt.Checked if line is current else Qt.Unchecked)
            if line is current:
                selected = i
            self.samples.addItem(item)
        if rows:
            self.samples.setCurrentRow(selected)
        else:
            self.listen.setEnabled(False)

    def select_sample(self, index):
        self.stop_listener()
        self.listen.setEnabled(index >= 0 and QMediaPlayer is not None and self.media.is_file())
        if index >= 0:
            line = self.rows[index][0]
            self.fragment = Fragment(line, 0, len(line.text), *voices.interval(line))

    def checked(self):
        return [(line, name) for i, (line, name) in enumerate(self.rows)
                if self.samples.item(i).checkState() == Qt.Checked]

    def add(self):
        lines = [line for line, _ in self.checked()]
        if not lines:
            self.status.setText(t("library.select"))
            return
        speaker = lines[0].speaker
        name, ok = QInputDialog.getText(self, t("library.add"), t("library.name"),
                                        text="" if speaker_number(speaker) else speaker)
        if ok:
            try:
                name = voices.profile_name(name)
                if any(p.name.casefold() == name.casefold() for p in self.saved):
                    raise ValueError(t("library.duplicate"))
                self.start([lines], name)
            except ERRORS as exc:
                message(self, str(exc))

    def search(self):
        try:
            self.reload()
            if not any(p.vector for p in self.saved):
                self.status.setText(t("library.required"))
                return
            groups = voices.samples(self.project.lines, self.project.duration_ms, search=True)
            if not groups:
                self.status.setText(t("library.numbered", label=speaker_label(1)))
                return
            self.start(list(groups.values()), None)
        except ERRORS as exc:
            message(self, str(exc))

    def start(self, groups, name):
        self.stop_listener()
        intervals = [[voices.interval(line) for line in group] for group in groups]
        self.job = VoiceJob(self.media, intervals, name is None)
        self.targets = groups
        self.name = name
        self.controls.setEnabled(False)
        self.close_btn.setText(t("settings.cancel"))
        self.status.setText(self.job.status)
        self.timer.start(100)

    def poll(self):
        try:
            vectors = self.job.poll()
            if vectors is None:
                self.status.setText(self.job.status)
                return
            examples = self.job.examples
            self.finish_job()
            if self.name is not None:
                if vectors[0] is None:
                    raise ValueError(t("library.failed"))
                self.library.add(self.name, vectors[0])
                self.reload()
                self.profiles.setCurrentText(self.name)
                self.status.setText(t("library.added", name=self.name))
                return
            self.reload()
            results = [(group[index], name) for group, vector, index in zip(self.targets, vectors, examples)
                       if vector and (name := voices.match(vector, self.saved))]
            if results:
                self.show_rows(results)
                self.hint.setText(t("library.matches"))
                self.status.setText(t("library.verify"))
            else:
                self.status.setText(t("library.no_matches"))
        except ERRORS as exc:
            self.finish_job()
            self.status.setText(str(exc))

    def finish_job(self):
        self.timer.stop()
        if self.job:
            job, self.job = self.job, None
            self.controls.setEnabled(True)
            self.close_btn.setText(t("common.close"))
            job.close()

    def apply_names(self):
        names = {line.speaker: name for line, name in self.checked()}
        if names:
            try:
                saved = self.library.profiles()
            except ERRORS as exc:
                message(self, str(exc))
                return
            if self.editor.project is not self.project or self.editor.dirty or saved != self.saved:
                message(self, t("library.changed"))
                return
            self.editor.apply(self.project.apply_voice_names, self.revision, names, seek=False)
            if self.project.revision == self.revision:
                return
        self.accept()

    def done(self, result):
        self.stop_listener()
        self.finish_job()
        super().done(result)


class RecognitionItem(QListWidgetItem):
    TRACKS = ("fragment.original", "fragment.voice_a", "fragment.voice_b")

    def __init__(self, track, part, selected):
        super().__init__()
        self.track = track
        self.part = part
        self.title = t(self.TRACKS[track])
        if part:
            self.setCheckState(Qt.Checked if selected else Qt.Unchecked)
            self.title += f"   {timestamp(part.start)} — {timestamp(part.end)}"
            # Ці початкові підписи можуть потрапити в проєкт та експорт.
            speaker = (part.speaker, "Голос A", "Голос B")[track]
            self.update_draft(part.text, speaker)
        else:
            self.setFlags(self.flags() & ~Qt.ItemIsUserCheckable)
            self.setText(self.title + t("fragment.empty"))

    def update_draft(self, text, speaker):
        self.draft = text
        self.speaker = speaker
        self.setText(f"{self.title}   ·   {speaker or t('editor.unnamed')}   ·   {text}")

    def value(self):
        text = self.draft.strip()
        return replace(self.part, text=text, speaker=self.speaker.strip(), words=self.part.words_after_edit(text))


class RecognitionDialog(ListenerDialog):
    def __init__(self, parent, fragment, fallback):
        super().__init__(parent)
        self.setWindowTitle(t("settings.repeat"))
        self.resize(740, 640)
        self.fragment = fragment
        self.executor = parent.executor
        self.task = self.proposal = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        layout = QVBoxLayout(self)
        self.manual = isinstance(fragment, TimeRange)
        if self.manual:
            title = t("fragment.interval")
        else:
            whole = fragment.first == 0 and fragment.last == len(fragment.line.text)
            title = t("fragment.line") if whole else t("fragment.words")
        layout.addWidget(label(f"{title}   ·   {timestamp(fragment.start)} — {timestamp(fragment.end)}", "section"))
        if not self.manual and whole and fallback:
            layout.addWidget(label(t("fragment.no_timing")))
        self.device_info = label(t("fragment.offline"))
        layout.addWidget(self.device_info)
        self.model = combo([(name, name) for name, repo in tr.WHISPER_MODELS.items()
                            if not tr.cached_model(repo)[1]])
        self.language = combo(languages())
        defaults = getattr(parent, "defaults", Settings())
        self.device = combo(devices())
        self.device.setCurrentIndex(self.device.findData(defaults.fragment_device))
        self.model.setCurrentIndex(max(0, self.model.findData(defaults.fragment_model)))
        self.language.setCurrentIndex(self.language.findData(defaults.fragment_language))
        self.run_btn = button(t("fragment.run"), self.start)
        self.run_btn.setAutoDefault(False)
        layout.addLayout(row(self.model, self.language, self.device, self.run_btn))
        self.separate = QCheckBox(t("fragment.separate"))
        self.can_separate = separation.available(tr.HUB)
        self.separate.setEnabled(self.can_separate)
        layout.addWidget(self.separate)
        if not self.can_separate:
            layout.addWidget(label(t("fragment.install")))
        self.comparison = None
        if self.manual:
            self.show_targets(layout)
        else:
            layout.addWidget(label(t("fragment.current")))
            original = QPlainTextEdit()
            original.setReadOnly(True)
            original.setPlainText(fragment.line.text)
            layout.addWidget(original)
        layout.addWidget(label(t("fragment.select")))
        self.tracks = QListWidget()
        self.tracks.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.tracks.setTextElideMode(Qt.ElideRight)
        self.tracks.currentItemChanged.connect(self.choose_track)
        self.tracks.itemChanged.connect(self.update_selection)
        self.tracks.hide()
        layout.addWidget(self.tracks)
        self.speaker = QComboBox()
        self.speaker.setEditable(True)
        self.speaker.setInsertPolicy(QComboBox.NoInsert)
        self.speaker.lineEdit().setPlaceholderText(t("fragment.speaker"))
        self.speaker.addItems(list(dict.fromkeys(line.speaker for line in getattr(parent.project, "lines", ()))))
        self.speaker.editTextChanged.connect(self.edit_draft)
        self.speaker.hide()
        layout.addWidget(self.speaker)
        self.result = QPlainTextEdit()
        self.result.setReadOnly(True)
        self.result.textChanged.connect(self.edit_draft)
        layout.addWidget(self.result)
        self.status = label(t("fragment.review"))
        layout.addWidget(self.status)
        self.listen = button(t("player.listen"), self.play)
        self.listen.setEnabled(QMediaPlayer is not None and self.media.is_file())
        if not QMediaPlayer:
            self.listen.setToolTip(t("library.multimedia"))
        self.apply_btn = button(t("settings.apply"), self.accept, "primary")
        self.apply_btn.setEnabled(False)
        self.apply_btn.setAutoDefault(False)
        layout.addLayout(row(self.listen, None, button(t("settings.cancel"), self.reject), self.apply_btn))
        if not self.media.is_file():
            self.status.setText(t("library.missing"))
        elif not tr.PYTHON.is_file() or not self.model.count():
            self.status.setText(t("fragment.requirements"))
        elif not host.executable("ffmpeg"):
            self.status.setText(t("fragment.ffmpeg"))
        else:
            self.separate.toggled.connect(self.clear_result)
            self.model.currentIndexChanged.connect(self.clear_result)
            self.language.currentIndexChanged.connect(self.clear_result)
            self.device.currentIndexChanged.connect(self.clear_result)
            return
        self.run_btn.setEnabled(False)
        self.separate.setEnabled(False)

    def show_targets(self, layout):
        targets = self.fragment.targets
        self.targets = QListWidget()
        self.confirm_whole = QCheckBox(t("fragment.confirm"))
        if not targets:
            layout.addWidget(label(t("fragment.insert")))
            return
        overlap = any(a.line.end > b.line.start for a, b in zip(targets, targets[1:]))
        layout.addWidget(label(t("fragment.targets")))
        self.targets.setWordWrap(True)
        self.targets.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.targets.setMinimumHeight(68)
        for target in targets:
            line = target.line
            detail = t("fragment.replace", text=target.removed) if target.removed else t("fragment.between")
            if target.needs_confirmation:
                detail = t("fragment.whole")
            item = QListWidgetItem(f"{timestamp(line.start)} — {timestamp(line.end)}   ·   "
                                   f"{line.speaker or t('editor.unnamed')}   ·   {line.text}\n{detail}")
            item.setCheckState(Qt.Unchecked if overlap else Qt.Checked)
            self.targets.addItem(item)
        layout.addWidget(self.targets)
        if any(target.needs_confirmation for target in targets):
            layout.addWidget(self.confirm_whole)
            self.confirm_whole.toggled.connect(self.targets_changed)
        self.targets.itemChanged.connect(self.targets_changed)

    def target_indices(self):
        return {t.index for i, t in enumerate(self.fragment.targets)
                if self.targets.item(i).checkState() == Qt.Checked}

    def targets_changed(self):
        if self.sender() is self.targets:
            self.confirm_whole.setChecked(False)
        if self.tracks.count():
            self.update_selection()

    def clear_result(self):
        self.device_info.setText(t("fragment.offline"))
        self.stop_listener()
        self.comparison = None
        self.tracks.clear()
        self.tracks.hide()
        self.speaker.hide()
        self.result.clear()
        self.result.setReadOnly(True)
        self.apply_btn.setEnabled(False)
        self.proposal = None
        self.status.setText(t("fragment.new"))

    def start(self):
        self.clear_result()
        separate = self.separate.isChecked()
        action = t("fragment.separating") if separate else t("fragment.transcribing")
        self.status.setText(action + t("fragment.cancel"))
        for field in (self.run_btn, self.model, self.device, self.language, self.separate):
            field.setEnabled(False)
        self.task = MediaTask()
        self.future = self.executor.submit(self.task.recognize, self.media, self.fragment,
                                           self.model.currentData(), self.language.currentData(), separate,
                                           device=self.device.currentData())
        self.timer.start(100)

    def poll(self):
        if self.task and self.task.device_info:
            self.device_info.setText(self.task.device_info)
        if not self.future.done():
            return
        self.timer.stop()
        self.task = None
        self.separate.setEnabled(self.can_separate)
        for field in (self.run_btn, self.model, self.device, self.language):
            field.setEnabled(True)
        try:
            result = self.future.result()
        except Exception as exc:
            self.status.setText(str(exc) if isinstance(exc, ValueError) else
                                t("fragment.failed"))
            return
        self.stop_listener()
        if isinstance(result, VoiceComparison):
            if result.audio:
                self.comparison = result
            groups = result.segments or tuple((self.fragment.part(p),) if p else () for p in result.proposals)
        else:
            groups = ((self.fragment.part(result),),)
        separated = any(groups[1:])
        first = None
        for track, parts in enumerate(groups):
            selected = track > 0 or not separated
            for part in parts or (None,):
                if first is None and part and selected:
                    first = self.tracks.count()
                self.tracks.addItem(RecognitionItem(track, part, selected))
        self.tracks.show()
        self.speaker.show()
        self.tracks.setCurrentRow(first or 0)
        self.update_selection()

    def choose_track(self, item):
        if item is None:
            return
        self.stop_listener()
        self.track_index = item.track
        self.speaker.setEnabled(bool(item.part))
        self.result.setReadOnly(not item.part)
        self.result.blockSignals(True)
        self.speaker.blockSignals(True)
        self.result.setPlainText(item.draft if item.part else "")
        self.speaker.setEditText(item.speaker if item.part else "")
        self.speaker.blockSignals(False)
        self.result.blockSignals(False)

    def edit_draft(self):
        item = self.tracks.currentItem()
        if item and item.part:
            item.update_draft(self.result.toPlainText(), self.speaker.currentText())

    def update_selection(self):
        self.proposal = None
        try:
            selected = tuple(item.value() for item in (self.tracks.item(i) for i in range(self.tracks.count()))
                             if item.part and item.checkState() == Qt.Checked)
            partial = not self.manual and (self.fragment.first or self.fragment.last != len(self.fragment.line.text))
            if self.manual:
                proposal = selected
                parts = self.fragment.replacements(selected, self.target_indices(), self.confirm_whole.isChecked())
                changed = parts != [t.line for t in self.fragment.targets]
            elif partial and self.tracks.count() == 1 and selected and selected[0].speaker == self.fragment.line.speaker:
                proposal = self.fragment.join(selected[0])
                changed = proposal != self.fragment.line
            else:
                proposal = selected
                changed = self.fragment.replacements(selected) != [self.fragment.line]
            if changed:
                self.proposal = proposal
            note = t("fragment.selected", count=len(selected)) if changed else t("fragment.unchanged")
        except ValueError as exc:
            note = str(exc)
        self.apply_btn.setEnabled(self.proposal is not None)
        if self.comparison:
            note += (t("fragment.uncertain") if self.comparison.uncertain else
                     t("fragment.local"))
        self.status.setText(note)

    def done(self, result):
        self.timer.stop()
        if self.task:
            self.task.cancel()
        self.stop_listener()
        super().done(result)


class ReviewModel(QAbstractTableModel):
    TIME, WORD, SCORE, AUDIO, TEXT, CONFIRM, SAVE = range(7)

    def __init__(self, dialog):
        super().__init__(dialog)
        self.dialog = dialog
        self.headers = (t("review.time"), t("review.word"), t("review.score"), t("review.audio"),
                        t("review.line"), t("review.review"), t("review.edits"))
        self.lines = dialog.editor.project.lines
        self.entries = []
        self.groups = {}
        self.word_row = -1
        self.drafts = {}
        self.can_play = QMediaPlayer is not None and dialog.media.is_file()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.entries)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.headers)

    def headerData(self, section, orientation, role):
        if role == Qt.DisplayRole and orientation == Qt.Horizontal:
            return self.headers[section]

    def reload(self, entries, order):
        self.beginResetModel()
        key = (lambda entry: entry[1].start) if order < 2 else (lambda entry: entry[1].probability)
        # Перше слово у вибраному порядку визначає місце всієї репліки.
        grouped = {}
        for entry in sorted(entries, key=key, reverse=bool(order % 2)):
            grouped.setdefault(entry[0], []).append(entry)
        self.entries = []
        self.groups = {}
        self.word_row = -1
        for i, group in grouped.items():
            first = len(self.entries)
            self.entries.extend(group)
            self.groups[i] = range(first, len(self.entries))
        self.endResetModel()

    def flags(self, index):
        if not index.isValid():
            return Qt.NoItemFlags
        i, _ = self.entries[index.row()]
        column = index.column()
        flags = super().flags(index)
        if column == self.TEXT:
            return flags | Qt.ItemIsEditable
        if ((column == self.AUDIO and not self.can_play)
                or (column == self.CONFIRM and i in self.drafts)
                or (column == self.SAVE and i not in self.drafts)):
            return flags & ~Qt.ItemIsEnabled
        return flags

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid() or role not in (Qt.DisplayRole, Qt.ToolTipRole):
            return None
        i, word = self.entries[index.row()]
        line = self.lines[i]
        column = index.column()
        if column == self.TIME:
            return timestamp(word.start)
        if column == self.WORD:
            return line.text[word.first:word.last]
        if column == self.SCORE:
            return f"{word.probability:.1%}"
        if column == self.AUDIO:
            if role == Qt.ToolTipRole and not self.can_play:
                return t("review.requirements")
            return t("player.stop") if i == self.dialog.playing else t("player.listen")
        if column == self.TEXT:
            return self.drafts.get(i, line.text)
        if column == self.CONFIRM:
            return t("review.correct")
        return t("settings.save")

    def warnings(self, index):
        i, _ = self.entries[index.row()]
        words = self.lines[i].words_after_edit(index.data())
        threshold = self.dialog.threshold.value()
        return [w for w in words if w.doubtful(threshold)]

    def target(self, index, warnings):
        i, word = self.entries[index.row()]
        if self.word_row in self.groups[i]:
            word = self.entries[self.word_row][1]
        if i not in self.drafts:
            return word
        return next((w for w in warnings
                     if (w.start, w.end) == (word.start, word.end)), None)

    def edit_text(self, index, text):
        i, _ = self.entries[index.row()]
        if text == self.lines[i].text:
            self.drafts.pop(i, None)
        else:
            self.drafts[i] = text
        self.dialog.update_status()
        self.dialog.table.viewport().update()


class ReviewTable(QTableView):
    def __init__(self):
        super().__init__()
        self.text_scroll = {}

    def wheelEvent(self, event):
        cell = self.indexAt(event.position().toPoint())
        if cell.column() == self.model().TEXT:
            y, limit = self.text_scroll.get(cell.row(), (0, 0))
            lines = event.angleDelta().y() / 120 * QApplication.wheelScrollLines()
            delta = event.pixelDelta().y() or lines * self.fontMetrics().height()
            offset = max(0, min(limit, y - delta))
            if offset != y:
                self.text_scroll[cell.row()] = offset, limit
                self.viewport().update(self.visualRect(cell))
                event.accept()
                return
        super().wheelEvent(event)


class ReviewDelegate(QStyledItemDelegate):
    def paint(self, painter, option, index):
        model = index.model()
        col = index.column()
        if col < model.AUDIO:
            return super().paint(painter, option, index)
        painter.save()
        painter.setClipRect(option.rect)
        if option.state & QStyle.State_Selected:
            painter.fillRect(option.rect, QColor("#244d4b"))
        if col == model.TEXT:
            rect = option.rect.adjusted(6, 4, -6, -4)
            painter.setClipRect(rect)
            doc = QTextDocument()
            doc.setDefaultFont(option.font)
            doc.setTextWidth(rect.width())
            text = index.data()
            doc.setPlainText(text)
            cursor = QTextCursor(doc)
            warnings = model.warnings(index)
            for word in warnings:
                cursor.setPosition(qt_offset(text, word.first))
                cursor.setPosition(qt_offset(text, word.last), QTextCursor.KeepAnchor)
                cursor.setCharFormat(warning_format())
            limit = max(0, doc.size().height() - rect.height())
            scroll = model.dialog.table.text_scroll
            y, _ = scroll.get(index.row(), (0, 0))
            if limit and index.row() not in scroll:
                word = model.target(index, warnings)
                if word:
                    cursor.setPosition(qt_offset(text, word.first))
                    line = cursor.block().layout().lineForTextPosition(cursor.positionInBlock())
                    if line.isValid():
                        y = max(0, line.y() - rect.height()/2 + line.height())
            y = min(y, limit)
            scroll[index.row()] = y, limit
            painter.translate(rect.x(), rect.y()-y)
            painter.setPen(QColor("#e8ecf4"))
            doc.drawContents(painter)
        else:
            enabled = bool(index.flags() & Qt.ItemIsEnabled)
            rect = option.rect.adjusted(4, 0, -4, 0)
            rect.setHeight(option.fontMetrics.height()+16)
            rect.moveCenter(option.rect.center())
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor("#344760" if enabled else "#1c2739"))
            painter.drawRoundedRect(rect, 6, 6)
            painter.setPen(QColor("#ffffff" if enabled else "#8190a9"))
            painter.drawText(rect, Qt.AlignCenter, index.data())
        painter.restore()

    def createEditor(self, parent, option, index):
        field = Phrase()
        field.setParent(parent)
        field.setTabChangesFocus(True)
        return field

    def setEditorData(self, field, index):
        model = index.model()
        field.setPlainText(index.data())
        warnings = model.warnings(index)
        field.highlight(warnings)
        word = model.target(index, warnings)
        if word:
            field.setTextCursor(field.word_cursor(word))

        def changed():
            model.edit_text(index, field.toPlainText())
            field.highlight(model.warnings(index))
        field.textChanged.connect(changed)

    def setModelData(self, field, model, index):
        # Чернетка спільна для всіх рядків репліки й оновлюється під час введення.
        pass


class ReviewDialog(ListenerDialog):
    def __init__(self, editor):
        super().__init__(editor)
        self.editor = editor
        self.playing = None
        self.paused = False
        self.pause_buttons = []
        self.setWindowTitle(t("review.title"))
        self.resize(1100, 600)
        layout = QVBoxLayout(self)
        self.threshold = threshold_box(editor.threshold.value())
        self.order = combo([(t("review.time_asc"), 0), (t("review.time_desc"), 1),
                            (t("review.score_asc"), 2), (t("review.score_desc"), 3)])
        self.count = label("", "section")
        layout.addLayout(row(self.count, None, label(t("review.threshold")), self.threshold, self.order))
        self.table = ReviewTable()
        self.table.setStyleSheet("QTableView {background:#101725; color:white; gridline-color:#37445c;"
                                 "selection-background-color:#244d4b; selection-color:white}"
                                 "QHeaderView::section {background:#29364c; color:white; padding:6px; border:none}"
                                 "QPlainTextEdit {padding:2px}"
                                 "QPushButton {padding:3px}")
        self.model = ReviewModel(self)
        self.table.setModel(self.model)
        self.table.setItemDelegate(ReviewDelegate(self.table))
        self.table.setSelectionMode(QTableView.SingleSelection)
        self.table.setSelectionBehavior(QTableView.SelectRows)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(self.fontMetrics().height()*4+12)
        widths = ("00:00:00.000", t("review.uncertain"), t("review.score"), t("player.listen"),
                  "", t("review.review"), t("settings.save"))
        for column, sample in enumerate(widths):
            self.table.setColumnWidth(column, self.fontMetrics().horizontalAdvance(sample)+32)
        header = self.table.horizontalHeader()
        header.setMinimumSectionSize(85)
        header.setSectionResizeMode(self.model.TEXT, QHeaderView.Stretch)
        layout.addWidget(self.table)
        self.status = label()
        layout.addLayout(row(self.status, None, button(t("common.close"), self.reject)))
        self.table.clicked.connect(self.clicked)
        self.table.selectionModel().currentChanged.connect(self.select_word)
        self.order.currentIndexChanged.connect(self.reload)
        self.threshold.valueChanged.connect(editor.threshold.setValue)
        self.threshold.valueChanged.connect(self.reload)
        self.reload()

    def update_status(self):
        drafts = len(self.model.drafts)
        self.threshold.setEnabled(not drafts)
        if drafts:
            self.status.setText(t("review.drafts", count=drafts))
        elif not self.model.entries:
            self.status.setText(t("review.empty"))
        else:
            self.status.setText(t("review.hint"))

    def reload(self):
        self.stop_listener()
        row_number = self.model.word_row
        self.table.clearSpans()
        self.table.text_scroll.clear()
        self.model.reload(self.editor.doubtful, self.order.currentData())
        for rows in self.model.groups.values():
            if len(rows) > 1:
                self.table.setSpan(rows.start, self.model.TEXT, len(rows), 1)
        size = len(self.model.entries)
        self.count.setText(t("review.count", count=size))
        if size:
            self.table.selectRow(max(0, min(row_number, size-1)))
        self.update_status()

    def select_word(self, current, previous):
        if not current.isValid() or current.row() == self.model.word_row:
            return
        index, word = self.model.entries[current.row()]
        rows = self.model.groups[index]
        # Qt прив'язує спільну комірку до першого рядка незалежно від вибраного слова.
        if current.column() == self.model.TEXT and self.model.word_row in rows:
            return
        self.model.word_row = current.row()
        self.table.text_scroll.pop(rows.start, None)
        if index != self.playing:
            self.stop_listener()
        self.editor.focus_word(index, word, preview=False)

    def clicked(self, cell):
        if not cell.flags() & Qt.ItemIsEnabled:
            return
        i, word = self.model.entries[cell.row()]
        project = self.editor.project
        if cell.column() == self.model.AUDIO:
            if i == self.playing:
                self.stop_listener()
            else:
                self.stop_listener()
                self.playing = i
                self.fragment = Fragment.select(project.lines[i])
                self.play()
                self.table.viewport().update()
            return
        try:
            if cell.column() == self.model.SAVE:
                project.edit(i, text=self.model.drafts[i])
                del self.model.drafts[i]
            elif cell.column() == self.model.CONFIRM:
                project.confirm_word(i, word)
            else:
                return
        except ERRORS as exc:
            message(self, str(exc))
            return
        self.editor.refresh(i)
        self.reload()

    def toggle_pause(self):
        if not self.player or self.playing is None:
            return
        self.paused = not self.paused
        if self.paused:
            self.player.pause()
        else:
            self.player.play()
        for pause in self.pause_buttons:
            pause.setText(t("token.continue") if self.paused else t("review.pause"))

    def listen_status(self, text):
        if self.playing is None:
            return
        rows = self.model.groups[self.playing]
        if text == "player.stop":
            if self.pause_buttons:
                return
            # Створюємо кнопки лише для репліки, що зараз звучить.
            for number in rows:
                controls = QWidget()
                controls.setAutoFillBackground(True)
                layout = QVBoxLayout(controls)
                layout.setContentsMargins(4, 2, 4, 2)
                layout.setSpacing(2)
                pause = button(t("token.continue"), self.toggle_pause)
                stop = button(t("player.stop"), self.stop_listener)
                for action in (pause, stop):
                    action.setAutoDefault(False)
                    layout.addWidget(action)
                self.pause_buttons.append(pause)
                self.table.setIndexWidget(self.model.index(number, self.model.AUDIO), controls)
                if number == rows.start:
                    # Враховуємо довший напис, поля контейнера та лінію сітки.
                    width = controls.sizeHint().width() + 1
                    if self.table.columnWidth(self.model.AUDIO) < width:
                        self.table.setColumnWidth(self.model.AUDIO, width)
                pause.setText(t("review.pause"))
        else:
            for number in rows:
                self.table.setIndexWidget(self.model.index(number, self.model.AUDIO), None)
            self.pause_buttons.clear()
            self.paused = False
            self.playing = None
        if text == "player.error":
            self.status.setText(t("review.play_failed"))
        self.table.viewport().update()

    def can_close(self):
        return not self.model.drafts or message(self, t("review.discard"), ask=True)

    def reject(self):
        if self.can_close():
            super().reject()

    def done(self, result):
        self.stop_listener()
        super().done(result)


class Editor(QWidget):
    loaded = Signal(object)

    def __init__(self, offline=lambda: False, store=None):
        super().__init__()
        self.offline = offline
        self.store = store
        self.defaults = store.settings if store else Settings()
        self.project = self.player = self.interval = self.installer = self.recognition = None
        self.audio = self.sink = None
        self.pending_players = set()
        self.player_available = False
        self.loading = self.autoplay = False
        self.review = self.voices = None
        self.doubtful = []
        self.index = -1
        self.selected_ms = None
        self.dirty = False
        self.captions = []
        self.caption_ends = []
        self.executor = ThreadPoolExecutor(max_workers=2)
        self.jobs = {}
        self.poller = QTimer(self)
        self.poller.timeout.connect(self.poll)
        self.save_timer = QTimer(self)
        self.save_timer.setSingleShot(True)
        self.save_timer.timeout.connect(lambda: self.save_edit(False))
        self.setStyleSheet("QPushButton {padding: 6px 10px} QLineEdit, QComboBox {padding: 6px}")
        layout = QVBoxLayout(self)
        self.create = button(t("editor.new"), lambda: self.new_project(), "primary")
        self.other_txt = button(t("editor.other"), lambda: self.new_project(use_current=True))
        self.other_txt.setToolTip(t("editor.other_hint"))
        self.open = button(t("editor.open"), self.open_project)
        self.recent = button(t("editor.recent"))
        self.recent_menu = QMenu(self.recent)
        self.recent_menu.setToolTipsVisible(True)
        self.remove_menu = QMenu(t("editor.remove"), self.recent)
        self.remove_menu.setToolTipsVisible(True)
        self.recent.setMenu(self.recent_menu)
        self.recent_menu.aboutToShow.connect(self.show_recent)
        self.recent.setToolTip(t("editor.recent_hint"))
        self.install = button(t("editor.install"), self.install_player)
        self.install.setVisible(QMediaPlayer is None)
        self.voices_btn = button(t("editor.library"), self.open_voices)
        self.style_btn = button(t("editor.style"), self.configure)
        self.export_btn = button(t("editor.export"), self.export)
        self.stop = button(t("editor.cancel"), self.cancel_export, "stop")
        self.stop.hide()
        layout.addLayout(row(self.create, self.other_txt, self.open, self.recent, self.voices_btn, None, self.install,
                             self.style_btn, self.export_btn, self.stop))
        self.status = label(t("editor.intro"))
        self.versions = QComboBox()
        self.versions.setMaximumWidth(340)
        self.versions.setToolTip(t("editor.versions"))
        self.versions.activated.connect(self.switch_version)
        self.versions.hide()
        layout.addLayout(row(self.status, None, self.versions))
        self.welcome, intro = panel(t("editor.project"))
        intro.addWidget(label(t("editor.step1")))
        intro.addWidget(label(t("editor.step2")))
        intro.addWidget(label(t("editor.step3")))
        if QMediaPlayer is None:
            intro.addWidget(label(t("editor.player")))
        layout.addWidget(self.welcome, 1)
        self.workspace = QWidget()
        body = QVBoxLayout(self.workspace)
        body.setContentsMargins(0, 0, 0, 0)
        columns = QSplitter()
        columns.setChildrenCollapsible(False)
        columns.addWidget(self.playback())
        self.text_pane = self.transcript()
        columns.addWidget(self.text_pane)
        columns.setSizes([440, 500])
        body.addWidget(columns, 1)
        self.timeline = Timeline()
        self.timeline.seek.connect(self.seek)
        self.timeline.seekSelected.connect(lambda ms: self.seek(ms, keep_index=True))
        self.timeline.select.connect(self.choose)
        self.timeline.edgePressed.connect(self.start_edge)
        self.timeline.moved.connect(self.move_edge)
        self.timeline.panned.connect(lambda left: self.pan.setValue(round(left)))
        self.timeline.zoomed.connect(self.zoom_by)
        self.timeline.rangePressed.connect(self.pause)
        self.timeline.rangeChanged.connect(self.update_range)
        self.mark_start = button(t("timeline.from"), lambda: self.timeline.set_range(self.screen.ms, self.timeline.range_end))
        self.mark_end = button(t("timeline.to"), lambda: self.timeline.set_range(self.timeline.range_start, self.screen.ms))
        self.mark_start.setToolTip(t("timeline.start"))
        self.mark_end.setToolTip(t("timeline.end"))
        self.range_label = label()
        self.range_label.setWordWrap(False)
        self.range_reset = button(t("timeline.reset"), lambda: self.timeline.set_range())
        self.range_play = button(t("player.listen"), self.play_range)
        self.range_recognize = button(t("timeline.transcribe"), lambda: self.recognize(manual=True))
        body.addLayout(row(label(t("timeline.interval")), self.mark_start, self.mark_end, self.range_label,
                           None, self.range_reset, self.range_play, self.range_recognize))
        self.zoom = combo(zooms())
        self.zoom.setCurrentIndex(self.zoom.findData(self.defaults.zoom))
        self.zoom.setMaximumWidth(112)
        self.zoom.currentIndexChanged.connect(lambda: self.scale_timeline(self.zoom.currentData()))
        self.zoom_slider = QSlider(Qt.Horizontal)
        self.zoom_slider.setRange(0, 1000)
        self.zoom_slider.setToolTip(t("timeline.zoom"))
        self.zoom_slider.valueChanged.connect(self.slide_zoom)
        self.follow = QCheckBox(t("settings.follow"))
        self.follow.setChecked(self.defaults.follow)
        self.follow.toggled.connect(lambda checked: self.center_cursor() if checked else None)
        self.pan = QScrollBar(Qt.Horizontal)
        self.pan.setStyleSheet("QScrollBar:horizontal {background:#141d2c; height:14px; border-radius:6px}"
                               "QScrollBar::handle:horizontal {background:#507080; min-width:22px; border-radius:6px}"
                               "QScrollBar::add-line:horizontal,QScrollBar::sub-line:horizontal {width:0px}"
                               "QScrollBar::add-page:horizontal,QScrollBar::sub-page:horizontal {background:none}")
        self.pan.valueChanged.connect(self.pan_timeline)
        body.addLayout(row(label(t("timeline.timeline")), self.zoom, button("−", lambda: self.zoom_by(-1)),
                           self.zoom_slider, button("+", lambda: self.zoom_by(1)),
                           button(t("timeline.whole"), lambda: self.scale_timeline(0)),
                           button(t("timeline.cursor"), self.center_cursor), self.follow))
        body.addWidget(self.pan)
        self.track_view = QScrollArea()
        self.track_view.setWidgetResizable(True)
        self.track_view.setFixedHeight(125)
        self.track_view.setWidget(self.timeline)
        body.addWidget(self.track_view)
        layout.addWidget(self.workspace, 1)
        self.workspace.hide()
        self.busy(False)

    def playback(self):
        pane = QWidget()
        layout = QVBoxLayout(pane)
        layout.setContentsMargins(0, 0, 6, 0)
        self.screen = Screen(self.executor)
        layout.addWidget(self.screen, 1)
        self.seekbar = QSlider(Qt.Horizontal)
        self.seekbar.sliderMoved.connect(self.seek)
        self.seekbar.sliderReleased.connect(lambda: self.seek(self.seekbar.value()))
        self.seekbar.actionTriggered.connect(self.slider_action)
        self.clock = label()
        self.clock.setWordWrap(False)
        self.clock.setAlignment(Qt.AlignCenter)
        self.rate = combo(RATES)
        self.rate.setCurrentIndex(self.rate.findData(self.defaults.rate))
        self.rate.currentIndexChanged.connect(self.speed)
        self.play = button(t("player.play"), self.toggle, "primary")
        self.replay = button(t("player.fragment"), self.play_line)
        self.repeat = QCheckBox(t("player.loop"))
        self.repeat.setToolTip(t("player.loop_hint"))
        self.repeat.toggled.connect(self.loop)
        self.quality = combo(previews())
        self.quality.setCurrentIndex(self.defaults.quality)
        self.quality.setToolTip(t("player.quality"))
        self.quality.currentIndexChanged.connect(self.set_preview)
        self.halt = button(t("player.stop_key"), self.stop_playback, "stop")
        self.halt.setToolTip(t(PLAYER_HINT))
        self.escape = QShortcut(QKeySequence(Qt.Key_Escape), self)
        self.escape.activated.connect(self.stop_playback)
        self.diagnostics = QTimer(self)
        self.diagnostics.setTimerType(Qt.PreciseTimer)
        self.diagnostics.timeout.connect(self.show_diagnostics)
        controls = QWidget()
        controls.setLayout(QVBoxLayout())
        controls.layout().addLayout(row(self.play, self.replay, self.repeat, self.rate))
        controls.layout().addLayout(row(self.quality, self.halt))
        controls.layout().setContentsMargins(0, 0, 0, 0)
        controls.setEnabled(QMediaPlayer is not None)
        layout.addWidget(self.seekbar)
        layout.addLayout(row(button(t("player.back"), lambda: self.seek(self.screen.ms-5000)),
                             self.clock, button(t("player.forward"), lambda: self.seek(self.screen.ms+5000))))
        layout.addWidget(controls)
        self.player_status = label(t(PLAYER_HINT) if QMediaPlayer else t("player.missing"))
        layout.addWidget(self.player_status)
        return pane

    def transcript(self):
        pane = QWidget()
        layout = QVBoxLayout(pane)
        layout.setContentsMargins(6, 0, 0, 0)
        self.search = QLineEdit()
        self.search.setClearButtonEnabled(True)
        self.search.setPlaceholderText(t("line.search"))
        self.search.returnPressed.connect(self.find_next)
        self.undo = button(t("line.undo"), lambda: self.history(False))
        self.redo = button(t("line.redo"), lambda: self.history(True))
        for key, target in (("Ctrl+Z", self.undo), ("Ctrl+Y", self.redo),
                            ("Ctrl+Shift+Z", self.redo), ("Space", self.play)):
            shortcut = QShortcut(QKeySequence(key), self.workspace)
            shortcut.setAutoRepeat(False)
            shortcut.activated.connect(target.click)
        layout.addLayout(row(self.search, button(t("speakers.find"), self.find_next), self.undo, self.redo))
        self.threshold = threshold_box()
        self.threshold.valueChanged.connect(self.update_doubtful)
        self.review_btn = button(t("line.empty"), self.open_review)
        self.previous_word = button("←", lambda: self.navigate_word(-1))
        self.next_word = button("→", lambda: self.navigate_word(1))
        self.previous_word.setToolTip(t("line.previous"))
        self.next_word.setToolTip(t("line.next"))
        layout.addLayout(row(self.review_btn, self.previous_word, self.next_word, None,
                             label(t("review.threshold")), self.threshold))
        self.items = QListWidget()
        self.items.setMinimumHeight(80)
        self.items.setUniformItemSizes(True)
        self.items.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.items.setTextElideMode(Qt.ElideRight)
        self.items.currentRowChanged.connect(self.choose)
        self.items.itemClicked.connect(self.click_line)
        layout.addWidget(self.items, 1)
        self.speaker = QComboBox()
        self.speaker.setEditable(True)
        self.speaker.setInsertPolicy(QComboBox.NoInsert)
        self.speaker.setMinimumContentsLength(9)
        self.speaker.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.speaker.lineEdit().setPlaceholderText(t("line.speaker"))
        self.start = QLineEdit()
        self.end = QLineEdit()
        for field, title in ((self.start, t("line.start")), (self.end, t("line.end"))):
            field.setMinimumWidth(118)
            field.setToolTip(title + t("line.format"))
            field.textEdited.connect(self.modified)
        self.speaker.editTextChanged.connect(self.modified)
        layout.addLayout(row(self.speaker, self.start, label("—"), self.end))
        self.start_here = button(t("line.start_here"), lambda: self.edge_here("start"))
        self.end_here = button(t("line.end_here"), lambda: self.edge_here("end"))
        layout.addLayout(row(label(t("line.position")), self.start_here, self.end_here))
        self.phrase = Phrase()
        self.phrase.setMaximumHeight(90)
        self.phrase.setTabChangesFocus(True)
        self.phrase.textChanged.connect(self.modified)
        self.phrase.wordClicked.connect(self.word)
        self.phrase.cursorPositionChanged.connect(self.update_navigation)
        self.phrase.selectionChanged.connect(self.update_navigation)
        layout.addWidget(self.phrase)
        self.precision = label()
        self.recognize_btn = button(t("line.repeat"), self.recognize)
        self.recognize_btn.setToolTip(t("line.repeat_hint"))
        layout.addLayout(row(self.precision, self.recognize_btn))
        self.split_btn = button(t("line.split"), self.split)
        self.split_btn.setToolTip(t("line.split_hint"))
        self.assign_btn = button(t("line.selection"), self.assign)
        self.merge_btn = button(t("line.merge"), self.merge)
        layout.addLayout(row(self.split_btn, self.assign_btn, self.merge_btn))
        return pane

    def apply_settings(self, settings):
        previous, self.defaults = self.defaults, settings
        self.refresh_recent()
        if self.project:
            if previous.quality != settings.quality:
                self.quality.setCurrentIndex(settings.quality)
            if previous.rate != settings.rate:
                self.rate.setCurrentIndex(self.rate.findData(settings.rate))
            if previous.zoom != settings.zoom:
                self.scale_timeline(settings.zoom)
            if previous.follow != settings.follow:
                self.follow.setChecked(settings.follow)

    def refresh_recent(self):
        self.recent.setVisible(bool(self.store and self.store.settings.history))
        self.recent.setEnabled(bool(self.store and self.store.settings.recent and self.open.isEnabled()))

    def show_recent(self):
        menu = self.recent_menu
        menu.clear()
        self.remove_menu.clear()
        for path in self.store.settings.recent:
            file = Path(path)
            title = f"{file.name}   ·   {file.parent.name}".replace("&", "&&")
            entry = menu.addAction(title)
            entry.setToolTip(path)
            entry.triggered.connect(lambda checked=False, p=path: self.open_recent(p))
            forget = self.remove_menu.addAction(title)
            forget.setToolTip(path)
            forget.triggered.connect(lambda checked=False, p=path: self.change_history(remove=p))
        menu.addSeparator()
        menu.addMenu(self.remove_menu)
        menu.addAction(t("recent.clear"), self.clear_history)

    def clear_history(self):
        if message(self, t("recent.confirm_clear"), ask=True):
            self.change_history(clear=True)

    def change_history(self, **changes):
        try:
            self.store.update(**changes)
        except (OSError, ValueError, RuntimeError):
            self.status.setText(t("recent.failed"))
        self.refresh_recent()

    def open_recent(self, path):
        if not self.open.isEnabled() or not self.save_edit():
            return
        try:
            available = Path(path).is_file()
        except OSError:
            available = False
        if not available:
            if message(self, t("recent.remove", path=path), ask=True):
                self.change_history(remove=path)
            return
        self.start_project(Project.open, path)

    def busy(self, working):
        for b in (self.create, self.open, self.voices_btn):
            b.setEnabled(not working)
        self.refresh_recent()
        for widget in (self.other_txt, self.style_btn, self.workspace):
            widget.setEnabled(not working and self.project is not None)
        self.export_btn.setEnabled(not working and bool(self.project and self.project.lines))
        self.versions.setEnabled(not working and self.versions.count() > 1)

    def install_player(self):
        if self.offline() or os.getenv("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes", "on"):
            message(self, t("installer.offline"))
            return
        if Path(sys.prefix) != host.GUI_VENV:
            message(self, t("installer.command", command=host.GUI_COMMAND))
            return
        package = "PySide6-Addons==" + PySide6.__version__
        estimate = t("installer.windows") if host.WINDOWS else t("installer.linux")
        if not message(self, t("installer.confirm", package=package, estimate=estimate), ask=True):
            return
        process = QProcess(self)
        self.installer = process
        env = QProcessEnvironment.systemEnvironment()
        for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
            env.remove(name)
        process.setProcessEnvironment(env)
        process.setStandardOutputFile(QProcess.nullDevice())
        process.setStandardErrorFile(QProcess.nullDevice())
        process.finished.connect(self.installed)
        process.errorOccurred.connect(lambda error: self.installed(1) if error == QProcess.FailedToStart else None)
        self.install.setEnabled(False)
        self.install.setText(t("installer.running"))
        process.start(sys.executable, ["-m", "pip", "--disable-pip-version-check", "install", "--only-binary=:all:",
                                       package])

    def installed(self, code):
        self.installer.deleteLater()
        self.installer = None
        self.install.setEnabled(bool(code))
        self.install.setText(t("editor.install") if code else t("installer.restart"))
        message(self, t("installer.failed") if code
                else t("installer.done"))

    def new_project(self, media=None, transcript=None, *, use_current=False):
        if self.jobs.get("project") or self.jobs.get("export") or not self.save_edit():
            return
        if use_current:
            media = self.project.media
        if not media:
            media = QFileDialog.getOpenFileName(self, t("import.choose_media"))[0]
        if not media:
            return
        if not transcript:
            transcript = QFileDialog.getOpenFileName(self, t("import.choose_text"), "", t("import.filter"))[0]
        if not transcript:
            return
        if use_current and self.project.source_key:
            self.start_project(self.project.import_txt, Path(transcript))
            return
        target = QFileDialog.getSaveFileName(self, t("import.title"),
                                             str(Path(transcript).with_suffix(".sqlite")), t(PROJECT),
                                             options=QFileDialog.DontConfirmOverwrite)[0]
        if target:
            if not target.lower().endswith(".sqlite"):
                target += ".sqlite"
            if os.path.lexists(target):
                message(self, t("import.exists"))
                return
            self.start_project(Project.create, target, media, transcript, self.defaults.style)

    def open_project(self):
        if self.open.isEnabled() and self.save_edit():
            path = QFileDialog.getOpenFileName(self, t("import.open"), "", t(PROJECT))[0]
            if path:
                self.start_project(Project.open, path)

    def start_project(self, action, *args):
        self.pause()
        self.status.setText(t("import.loading"))
        self.busy(True)
        self.jobs["project"] = (None, self.executor.submit(action, *args))
        self.poller.start(100)

    def poll(self):
        for name, (task, future) in list(self.jobs.items()):
            if not future.done() or self.jobs.get(name) != (task, future):
                continue
            del self.jobs[name]
            if name != "wave":
                self.busy(False)
            if name == "export":
                self.stop.hide()
            try:
                value = future.result()
            except Cancelled:
                if name == "export":
                    self.status.setText(t("import.cancelled"))
            except Exception as exc:
                if name == "wave":
                    self.timeline.peaks = bytearray()
                    self.timeline.update()
                else:
                    self.status.setText(t("import.failed") if name == "export" else t("import.open_failed"))
                    message(self, str(exc) if isinstance(exc, ValueError) else
                            t("import.hint"))
            else:
                if name == "wave":
                    self.timeline.peaks = value
                    self.timeline.update()
                elif name == "project":
                    self.load(value)
                else:
                    self.status.setText(t("import.created", path=value))
        if not self.jobs:
            self.poller.stop()

    def load(self, project):
        self.stop_playback()
        if "wave" in self.jobs:
            self.jobs.pop("wave")[0].cancel()
        self.project = project
        self.index = -1
        self.welcome.hide()
        self.workspace.show()
        self.busy(False)
        self.search.clear()
        self.versions.clear()
        for version, name in project.versions.items():
            self.versions.addItem(t("document.version", number=version, name=name), version)
        self.versions.setCurrentIndex(self.versions.findData(project.active))
        self.versions.setVisible(bool(project.versions))
        self.versions.setEnabled(len(project.versions) > 1)
        self.other_txt.setToolTip(t("document.add") if project.source_key else
                                  t("editor.other_hint"))
        self.text_pane.setEnabled(bool(project.lines))
        self.replay.setEnabled(bool(project.lines))
        self.repeat.setEnabled(bool(project.lines))
        self.timeline.total = max(1, project.duration_ms, max((line.end for line in project.lines), default=0))
        self.timeline.range_limit = project.duration_ms or self.timeline.total
        self.timeline.range_drag = None
        self.timeline.set_range()
        self.timeline.peaks = None
        self.timeline.wave_key = None
        self.seekbar.setRange(0, self.timeline.total)
        self.repeat.setChecked(False)
        self.screen.ms = 0
        self.save_timer.stop()
        self.dirty = False
        self.timeline.left = 0
        self.player_available = False
        self.quality.setCurrentIndex(self.defaults.quality)
        self.rate.setCurrentIndex(self.rate.findData(self.defaults.rate))
        self.scale_timeline(self.defaults.zoom)
        self.follow.setChecked(self.defaults.follow)
        self.center_cursor()
        self.refresh(0)
        self.player_available = QMediaPlayer is not None
        override = os.getenv("VIDEO_TRANSCRIBER_NO_PREVIEW")
        preview = self.isVisible() and (self.defaults.preview if override is None else override != "1")
        self.seek(project.lines[0].start if project.lines else 0, preview=preview)
        if project.media.is_file():
            task = MediaTask()
            self.jobs["wave"] = (task, self.executor.submit(task.waveform, project.media))
            self.poller.start(100)
        else:
            self.timeline.peaks = bytearray()
            self.status.setText(t("document.missing"))

        if self.store and self.store.settings.history:
            self.change_history(add=project.path)
        self.loaded.emit(project)

    def switch_version(self, index):
        version = self.versions.itemData(index)
        if self.save_edit():
            self.pause()
            try:
                self.project.switch_version(version)
            except ERRORS as exc:
                message(self, str(exc))
            else:
                self.load(self.project)
                return
        self.versions.setCurrentIndex(self.versions.findData(self.project.active))

    def update_item(self, index):
        line = self.project.lines[index]
        item = self.items.item(index)
        name = line.speaker + "  ·  " if line.speaker else ""
        item.setText(f"{timestamp(line.start)}   {name}{line.text}")
        item.setForeground(self.timeline.colors[line.speaker])
        item.setToolTip(f"{timestamp(line.start)} — {timestamp(line.end)}")

    def refresh(self, index):
        colors = {}
        for line in self.project.lines:
            if line.speaker not in colors:
                colors[line.speaker] = QColor(COLORS[len(colors) % len(COLORS)])
        self.timeline.tracks(self.project.lines, colors)
        self.rebuild_captions(self.project.style)
        self.items.blockSignals(True)
        self.items.clear()
        for i in range(len(self.project.lines)):
            self.items.addItem(QListWidgetItem())
            self.update_item(i)
        self.items.blockSignals(False)
        self.speaker.blockSignals(True)
        self.speaker.clear()
        self.speaker.addItems(colors.keys())
        self.speaker.blockSignals(False)
        if self.project.lines:
            self.select(min(index, len(self.project.lines)-1))
        else:
            self.timeline.selected = self.index = -1
            self.doubtful.clear()
            self.start.clear()
            self.end.clear()
            self.phrase.clear()
            self.precision.clear()
            self.review_btn.setText(t("line.empty"))
        self.saved()

    def saved(self):
        self.update_doubtful()
        self.undo.setEnabled(bool(self.project.history))
        self.redo.setEnabled(bool(self.project.future))
        name = self.project.path.parent.name if self.project.source_key else self.project.path.name
        self.status.setToolTip(str(self.project.path))
        note = (t("document.saved", count=len(self.project.lines)) if self.project.lines else
                t("document.empty"))
        self.status.setText(f"{name}   ·   {note}")

    def rebuild_captions(self, style):
        self.captions = cues(self.project.lines, style)
        self.caption_ends = list(accumulate((cue.end for cue in self.captions), max))
        self.screen.style_data = style
        self.show_caption(self.screen.ms)

    def show_caption(self, ms):
        self.screen.ms = ms
        i = active_index(self.captions, ms, self.caption_ends)
        cue = self.captions[i] if i >= 0 else None
        active = cue.active_words(ms) if cue and self.screen.style_data.highlight else ()
        if cue is not self.screen.cue or active != self.screen.active_words:
            self.screen.cue = cue
            self.screen.active_words = active
            self.screen.update()

    def select(self, index):
        changed_line = self.index != index
        self.timeline.selected = self.index = index
        self.timeline.update()
        self.items.blockSignals(True)
        self.items.setCurrentRow(index)
        self.items.blockSignals(False)
        line = self.project.lines[index]
        self.start.setText(timestamp(line.start))
        self.end.setText(timestamp(line.end))
        self.speaker.blockSignals(True)
        self.speaker.setEditText(line.speaker)
        self.speaker.blockSignals(False)
        # Навіть однаковий текст у різних репліках повинен мати окрему історію Ctrl+Z.
        if changed_line or self.phrase.toPlainText() != line.text:
            self.phrase.blockSignals(True)
            self.phrase.setPlainText(line.text)
            self.phrase.blockSignals(False)
        self.merge_btn.setEnabled(index+1 < len(self.project.lines))
        self.note_precision()
        self.dirty = False

    def note_precision(self):
        line = self.project.lines[self.index]
        self.phrase.mark_untimed(line, self.threshold.value())
        self.update_navigation()

    def update_precision(self):
        if not self.project or not 0 <= self.index < len(self.project.lines):
            return
        line = self.project.lines[self.index]
        first, last = self.phrase.offsets()
        if not self.dirty and first != last:
            for word in line.words:
                if (word.first, word.last) == (first, last) and word.probability is not None:
                    self.precision.setText(
                        t("document.confidence", score=f"{word.probability:.1%}", time=timestamp(word.start)))
                    return
        if not line.words:
            note = t("document.no_time")
        elif self.phrase.untimed:
            note = t("document.partial")
        else:
            note = t("document.words", count=len(line.words))
        self.precision.setText(note)

    def modified(self):
        if self.index < 0:
            return
        self.pause()
        self.dirty = True
        self.undo.setEnabled(True)
        self.phrase.untimed = []
        self.phrase.warnings = []
        self.phrase.mark(None, force=True)
        self.status.setText(t("document.saving"))
        self.save_timer.start(600)

    def save_edit(self, warn=True):
        if not self.dirty:
            return True
        self.save_timer.stop()
        old = self.project.lines[self.index]
        try:
            index = self.project.edit(self.index, text=self.phrase.toPlainText(), speaker=self.speaker.currentText(),
                                      start=milliseconds(self.start.text()), end=milliseconds(self.end.text()))
        except ERRORS as exc:
            self.status.setText(t("document.unsaved", error=exc))
            if warn:
                message(self, t("document.correct", error=exc))
            return False
        self.dirty = False
        line = self.project.lines[index]
        if index != self.index or old.speaker != line.speaker:
            self.refresh(index)
        else:
            self.update_item(self.index)
            self.rebuild_captions(self.project.style)
            self.note_precision()
            self.timeline.tracks(self.project.lines, self.timeline.colors)
            self.saved()
        return True

    def choose(self, index):
        if index < 0:
            return
        if not self.save_edit():
            self.items.blockSignals(True)
            self.items.setCurrentRow(self.index)
            self.items.blockSignals(False)
            return
        self.select(index)
        self.seek(self.project.lines[index].start, keep_index=True)

    def click_line(self, item):
        index = self.items.row(item)
        restore = self.player is None and self.quality.currentData()[1]
        if index >= 0 and index == self.index and (restore or self.screen.ms != self.project.lines[index].start):
            self.choose(index)

    def word(self, offset):
        if not self.save_edit():
            return
        for word in self.project.lines[self.index].words:
            if word.first <= offset < word.last:
                self.seek(word.start)
                return
        self.precision.setText(t("document.select"))

    def update_doubtful(self):
        if not self.project or self.index < 0:
            return
        threshold = self.threshold.value()
        self.doubtful = self.project.doubtful_words(threshold)
        self.review_btn.setText(t("review.count", count=len(self.doubtful)))
        if not self.dirty:
            line = self.project.lines[self.index]
            self.phrase.highlight(w for w in line.words if w.doubtful(threshold))
        self.update_navigation()

    def navigation_bounds(self):
        first, last = self.phrase.offsets()
        def key(entry):
            return entry[0], entry[1].first
        return (bisect_left(self.doubtful, (self.index, first), key=key) - 1,
                bisect_left(self.doubtful, (self.index, last), key=key))

    def update_navigation(self):
        previous, following = self.navigation_bounds()
        self.previous_word.setEnabled(previous >= 0)
        self.next_word.setEnabled(following < len(self.doubtful))
        self.update_precision()

    def navigate_word(self, direction):
        if self.save_edit():
            previous, following = self.navigation_bounds()
            target = previous if direction < 0 else following
            if 0 <= target < len(self.doubtful):
                self.focus_word(*self.doubtful[target])

    def focus_word(self, index, word, *, preview=True):
        self.pause()
        self.select(index)
        self.seek(word.start, keep_index=True, preview=preview)
        self.center_cursor()
        speaker = self.project.lines[index].speaker
        track = list(self.timeline.colors).index(speaker)
        y = self.timeline.TOP + self.timeline.HEIGHT * track
        self.track_view.ensureVisible(round(self.timeline.x(word.start)), y + self.timeline.HEIGHT//2,
                                      0, self.timeline.HEIGHT//2)
        self.phrase.setTextCursor(self.phrase.word_cursor(word))
        self.phrase.ensureCursorVisible()

    def open_voices(self):
        if not self.save_edit():
            return
        self.pause()
        try:
            self.voices = VoiceDialog(self)
            self.voices.exec()
        except ERRORS as exc:
            message(self, t("document.library", error=exc))
        finally:
            if self.voices:
                self.voices.deleteLater()
                self.voices = None

    def open_review(self):
        if not self.save_edit():
            return
        self.pause()
        self.review = ReviewDialog(self)
        try:
            self.review.exec()
        finally:
            self.review.deleteLater()
            self.review = None

    def find_next(self):
        query = self.search.text().strip().casefold()
        if not query:
            return
        lines = self.project.lines
        for step in range(1, len(lines)+1):
            i = (self.index + step) % len(lines)
            if query in (lines[i].text + " " + lines[i].speaker).casefold():
                self.choose(i)
                return
        self.status.setText(t("document.no_matches"))

    def apply(self, method, *args, seek=True, **kwargs):
        if not self.save_edit():
            return
        self.pause()
        try:
            i = method(*args, **kwargs)
        except ERRORS as exc:
            message(self, str(exc))
            return
        if i is not None:
            self.refresh(i)
            if seek:
                self.seek(self.project.lines[self.index].start, keep_index=True)

    def update_range(self):
        self.pause()
        start, end = self.timeline.range_start, self.timeline.range_end
        missing = "−−:−−:−−.−−−"
        self.range_label.setText(f"{timestamp(start) if start is not None else missing} — "
                                 f"{timestamp(end) if end is not None else missing}")
        valid = start is not None and end is not None and 0 <= start < end <= self.timeline.range_limit
        self.range_reset.setEnabled(start is not None or end is not None)
        self.range_play.setEnabled(valid and QMediaPlayer is not None and self.project.media.is_file())
        self.range_recognize.setEnabled(valid and bool(self.project.active))
        reason = ""
        if not self.project.active:
            reason = t("document.required")
        elif not valid:
            reason = t("document.interval")
        self.range_recognize.setToolTip(reason)
        self.range_label.setStyleSheet("color: #ffad83" if not valid and None not in (start, end) else "")
        self.range_label.setToolTip(reason or t("document.adjust"))

    def play_range(self):
        if self.range_play.isEnabled() and self.save_edit():
            self.pause()
            start, end = self.timeline.range_start, self.timeline.range_end
            self.seek(start)
            self.interval = (start, end)
            self.start_playback()

    def recognize(self, *, manual=False):
        self.pause()
        if not self.save_edit():
            return
        project, index = self.project, self.index
        revision = project.revision
        try:
            if manual:
                fragment = project.time_range(self.timeline.range_start, self.timeline.range_end)
                partial = False
            else:
                first, last = self.phrase.offsets()
                line = project.lines[index]
                fragment = Fragment.select(line, first, last)
                partial = bool(line.text[first:last].strip() and line.text[first:last].strip() != line.text.strip())
            dialog = RecognitionDialog(self, fragment, partial)
        except ERRORS as exc:
            message(self, str(exc))
            return
        self.recognition = dialog
        try:
            if dialog.exec() == QDialog.Accepted and dialog.proposal is not None:
                if self.project is not project or self.dirty:
                    message(self, t("document.changed"))
                    return
                if manual:
                    self.apply(project.apply_range, fragment, dialog.proposal, dialog.target_indices(),
                               dialog.confirm_whole.isChecked())
                else:
                    self.apply(project.apply_fragment, index, revision, fragment, dialog.proposal)
        finally:
            self.recognition = None
            dialog.deleteLater()

    def split(self):
        self.apply(self.project.split, self.index, self.phrase.offsets()[0])

    def assign(self):
        first, last = self.phrase.offsets()
        if first == last:
            message(self, t("document.speaker"))
            return
        self.pause()
        name, ok = QInputDialog.getItem(self, t("line.selection"), t("fragment.speaker"),
                                        list(self.timeline.colors), editable=True)
        if ok:
            self.apply(self.project.assign, self.index, first, last, name)

    def merge(self):
        if not self.save_edit():
            return
        self.pause()
        left, right = self.project.lines[self.index:self.index+2]
        if left.speaker != right.speaker and not message(self, t("document.merge"), ask=True):
            return
        self.apply(self.project.merge, self.index)

    def start_edge(self, i, side):
        self.pause()
        if self.save_edit():
            # Не пересуваємо шкалу та точку відліку під курсором під час захоплення межі.
            self.select(i)
            self.timeline.drag = (i, side, getattr(self.project.lines[i], side))

    def move_edge(self, i, side, ms):
        self.apply(self.project.edit, i, seek=False, **{side: ms})

    def edge_here(self, side):
        if self.save_edit():
            self.move_edge(self.index, side, self.screen.ms)

    def history(self, redo):
        if self.dirty and not redo:
            self.save_timer.stop()
            self.select(self.index)
            self.saved()
            return
        self.apply(self.project.redo if redo else self.project.undo)

    def configure(self):
        if not self.save_edit():
            return
        self.pause()
        dialog = StyleDialog(self, self.project.style, self.rebuild_captions)
        try:
            if dialog.exec() == QDialog.Accepted:
                self.project.set_style(dialog.value())
                self.saved()
        except ERRORS as exc:
            message(self, str(exc))
        finally:
            self.rebuild_captions(self.project.style)
            dialog.deleteLater()

    def slide_zoom(self, value):
        total = self.timeline.total
        self.scale_timeline(total / max(1, total / 1000) ** (value / self.zoom_slider.maximum()))

    def zoom_by(self, steps, fraction=None):
        self.scale_timeline(self.timeline.span / 1.4 ** max(-40, min(40, steps)), fraction)

    def scale_timeline(self, span, fraction=None):
        track = self.timeline
        total = track.total
        span = min(total, max(1000, round(span or total)))
        if fraction is None:
            fraction = (self.screen.ms - track.left) / track.span
            if not 0 <= fraction <= 1:
                fraction = 0.5
        left = round(track.left + fraction * (track.span - span))
        track.span = span
        self.zoom.blockSignals(True)
        self.zoom.setPlaceholderText(t("document.duration", time=f"{span / 1000:.1f}"))
        self.zoom.setCurrentIndex(self.zoom.findData(0 if span == total else span))
        self.zoom.blockSignals(False)
        self.zoom_slider.blockSignals(True)
        level = math.log(total / span) / math.log(total / 1000) if total > 1000 else 0
        self.zoom_slider.setValue(round(level * self.zoom_slider.maximum()))
        self.zoom_slider.blockSignals(False)
        self.pan.blockSignals(True)
        self.pan.setRange(0, total-span)
        self.pan.setPageStep(span)
        self.pan.setSingleStep(max(1, span//10))
        self.pan.blockSignals(False)
        self.scroll_to(left)
        if not track.left <= self.screen.ms <= track.left + span:
            self.follow.setChecked(False)

    def center_cursor(self):
        self.scroll_to(self.screen.ms - self.timeline.span // 2)

    def scroll_to(self, left):
        self.pan.blockSignals(True)
        self.pan.setValue(left)
        self.pan.blockSignals(False)
        self.timeline.left = self.pan.value()
        self.timeline.update()

    def pan_timeline(self, value):
        self.follow.setChecked(False)
        self.timeline.left = value
        self.timeline.update()

    def slider_action(self, action):
        if not self.seekbar.isSliderDown():
            self.seek(self.seekbar.sliderPosition())

    def seek(self, ms, *, keep_index=False, preview=True):
        if not self.save_edit():
            return
        self.interval = None
        ms = max(0, min(self.timeline.total, ms))
        self.selected_ms = ms if keep_index else None
        self.position(ms)
        if self.player and not self.loading:
            self.set_position(ms)
            if preview and self.sink and self.player.playbackState() == QMediaPlayer.StoppedState:
                # Після кінця запису Qt декодує кадр перемотування лише на паузі.
                self.player.pause()
        elif preview and not self.player and self.quality.currentData()[1]:
            self.prepare_player()
        if self.repeat.isChecked():
            self.loop(True)

    def set_position(self, ms):
        if ms != self.player.position():
            if self.sink:
                self.screen.reset_frame()
                self.sink.setVideoFrame(QVideoFrame())
            self.player.setPosition(ms)

    def position(self, ms):
        if self.dirty or not self.project or self.timeline.drag or self.timeline.range_drag:
            return
        if self.interval and ms >= self.interval[1] and self.player:
            if self.repeat.isChecked():
                self.set_position(self.interval[0])
                return
            ms = self.interval[1]-1
            self.pause()
            self.set_position(ms)
        if not self.seekbar.isSliderDown():
            self.seekbar.setValue(ms)
        self.clock.setText(timestamp(ms) + "  /  " + timestamp(self.timeline.total))
        self.timeline.ms = ms
        if self.follow.isChecked() and not self.timeline.left <= ms < self.timeline.left+self.timeline.span:
            self.scroll_to(ms-self.timeline.span//4)
        self.timeline.update()
        if ms != self.selected_ms:
            self.selected_ms = None
            index = active_index(self.project.lines, ms, self.timeline.ends)
            if index >= 0 and self.index != index:
                # Дозволяємо встановити межу вибраного голосу у спільній частині запису.
                current = self.project.lines[self.index]
                if not current.start <= ms < current.end or current.speaker == self.project.lines[index].speaker:
                    self.select(index)
        words = self.project.lines[self.index].words if self.index >= 0 else ()
        active = next((w for w in words if w.start <= ms < w.end), None)
        self.phrase.mark(active)
        self.show_caption(ms)

    def prepare_player(self):
        if self.player or not self.player_available:
            return
        host.trace_shutdown("player creating")
        self.player_status.setText(t(PLAYER_HINT))
        self.player = QMediaPlayer(self)
        self.loading = True
        self.player.positionChanged.connect(self.player_position)
        self.player.playbackStateChanged.connect(self.play_state)
        self.player.mediaStatusChanged.connect(self.media_status)
        self.player.errorOccurred.connect(self.player_error)
        self.speed()
        self.player.setSource(QUrl.fromLocalFile(str(self.project.media)))

    def player_position(self, ms):
        if not self.loading:
            self.position(ms)

    def player_error(self):
        self.stop_playback()
        self.player_status.setText(t("player.playback_error"))

    def set_preview(self):
        height, fps = self.quality.currentData()
        if fps and not self.player:
            self.prepare_player()
            return
        if not self.player or self.loading:
            return
        if fps and self.player.videoTracks():
            if self.sink is None:
                self.sink = QVideoSink(self.player)
                self.player.setVideoSink(self.sink)
                if self.player.activeVideoTrack() == -1:
                    self.player.setActiveVideoTrack(0)
                    # Після повернення відео на паузі Qt чекає явного переходу до кадру.
                    if self.player.playbackState() == QMediaPlayer.PausedState:
                        self.player.setPosition(self.screen.ms)
            self.screen.preview(self.sink, height, fps)
        else:
            self.screen.preview()
            self.player.setVideoSink(None)
            if self.player.activeVideoTrack() != -1:
                self.player.setActiveVideoTrack(-1)
            if self.sink:
                self.sink.deleteLater()
                self.sink = None

    def stop_playback(self):
        self.interval = None
        self.autoplay = self.loading = False
        self.diagnostics.stop()
        self.screen.preview()
        if self.player:
            # stop() надсилає позицію 0. Зберігаємо позицію та виділення в редакторі.
            self.player.blockSignals(True)
            host.trace_shutdown("player stopping")
            self.player.stop()
            host.trace_shutdown("player detaching outputs")
            self.player.setVideoSink(None)
            self.player.setAudioOutput(None)
            # Зміна джерела перед видаленням може блокувати Qt Multimedia на Windows.
            delete_player(self.player, "player", self.pending_players)
            self.player = self.sink = self.audio = None
            self.play.setText(t("player.play"))
            self.player_status.setText(t("player.stopped"))

    def pause(self):
        self.interval = None
        self.autoplay = False
        self.play.setText(t("player.play"))
        if self.player and not self.loading:
            self.player.pause()

    def start_playback(self):
        self.prepare_player()
        if not self.player:
            return
        if self.loading:
            self.autoplay = True
            self.play.setText(t("review.pause"))
            return
        if self.audio is None and self.player.hasAudio():
            self.audio = QAudioOutput(self.player)
            self.player.setAudioOutput(self.audio)
        self.player.play()

    def toggle(self):
        if self.player_available and self.save_edit():
            if self.autoplay or (self.player and self.player.playbackState() == QMediaPlayer.PlayingState):
                self.pause()
            elif self.repeat.isChecked():
                self.loop(True)
                if self.interval and self.interval[0] <= self.screen.ms < self.interval[1]:
                    self.start_playback()
                else:
                    self.play_line()
            else:
                self.interval = None
                self.start_playback()

    def speed(self):
        if self.player:
            self.player.setPlaybackRate(self.rate.currentData())

    def loop(self, checked):
        self.interval = None
        if checked and self.index >= 0:
            line = self.project.lines[self.index]
            if line.start < line.end:
                self.interval = (line.start, line.end)

    def play_line(self):
        if self.player_available and self.save_edit():
            self.seek(self.project.lines[self.index].start, keep_index=True)
            self.loop(True)
            if self.interval:
                self.start_playback()

    def play_state(self, state):
        if state == QMediaPlayer.PlayingState:
            self.selected_ms = None
            self.last_tick = self.sample_start = monotonic()
            self.start_frames = self.screen.frames
            self.max_delay = 0
            self.diagnostics.start(100)
        else:
            self.diagnostics.stop()
            self.player_status.setText(t(PLAYER_HINT))
        self.play.setText(t("review.pause") if state == QMediaPlayer.PlayingState else t("player.play"))

    def show_diagnostics(self):
        now = monotonic()
        self.max_delay = max(self.max_delay, round((now - self.last_tick) * 1000) - self.diagnostics.interval())
        self.last_tick = now
        if now - self.sample_start >= 1:
            fps = (self.screen.frames - self.start_frames) / (now - self.sample_start)
            # Кодек потоку та тип пам'яті кадру не визначають, чи працює апаратний декодер.
            details = t("player.audio")
            if self.sink and self.player:
                codec = self.player.metaData().stringValue(QMediaMetaData.Key.VideoCodec)
                details = t("player.codec", codec=codec or t("player.video"))
            self.player_status.setText(t("player.diagnostics", memory=memory_usage(), fps=f"{fps:.1f}",
                                         delay=self.max_delay, details=details))
            self.sample_start = now
            self.start_frames = self.screen.frames
            self.max_delay = 0

    def media_status(self, status):
        if status == QMediaPlayer.LoadedMedia and self.loading:
            self.loading = False
            self.set_preview()
            self.set_position(self.screen.ms)
            if self.autoplay:
                self.autoplay = False
                self.start_playback()
            elif self.sink:
                self.player.pause()
        elif status == QMediaPlayer.EndOfMedia and self.interval and self.repeat.isChecked():
            self.set_position(self.interval[0])
            self.player.play()

    def export(self):
        if not self.save_edit():
            return
        self.pause()
        formats = {
            t("export.text"): ("txt", False), "SubRip (*.srt)": ("srt", False),
            "WebVTT (*.vtt)": ("vtt", False), t("export.ass"): ("ass", False),
            t("export.mp4"): ("mp4", False), t("export.mkv"): ("mkv", False),
            t("export.burn_mp4"): ("mp4", True), t("export.burn_mkv"): ("mkv", True),
        }
        try:
            self.project.exports.mkdir(exist_ok=True)
        except OSError as exc:
            message(self, str(exc))
            return
        stem = self.project.media.stem if self.project.source_key else self.project.path.stem
        path, selected = QFileDialog.getSaveFileName(
            self, t("export.title"), str(self.project.exports / (stem + ".edited")),
            ";;".join(formats), "SubRip (*.srt)", options=QFileDialog.DontConfirmOverwrite)
        if not path:
            return
        choice = formats.get(normalize_filter(selected))
        if choice is None:
            message(self, t("export.invalid_filter"))
            return
        extension, burn = choice
        suffix = "." + extension
        if suffix == ".txt" and any(line.speaker for line in self.project.lines):
            if path.lower().endswith(".txt"):
                path = path[:-4]
            if not path.lower().endswith(".speakers"):
                path += ".speakers"
        if not path.lower().endswith(suffix):
            path += suffix
        task = MediaTask()
        self.status.setText(t("export.progress", name=Path(path).name))
        self.busy(True)
        self.stop.show()
        self.jobs["export"] = (task, self.executor.submit(task.export, self.project, path,
                                                         burn=burn))
        self.poller.start(100)

    def cancel_export(self):
        if "export" in self.jobs:
            self.jobs["export"][0].cancel()

    def can_close(self):
        if self.review and not self.review.can_close():
            return False
        if self.installer:
            message(self, t("export.wait"))
            return False
        if not self.save_edit(False) and not message(self, t("export.discard"), ask=True):
            return False
        if "export" in self.jobs and not message(self, t("export.cancel"), ask=True):
            return False
        return True

    def begin_shutdown(self):
        if self.voices:
            self.voices.reject()
        if self.review:
            self.review.done(QDialog.Rejected)
        if self.recognition:
            self.recognition.reject()
        self.save_timer.stop()
        self.poller.stop()
        self.diagnostics.stop()
        self.player_available = False
        if self.player:
            self.player.blockSignals(True)
            if self.player.playbackState() == QMediaPlayer.PlayingState:
                self.player.pause()
        self.screen.preview()
        self.screen.timer.stop()
        pending = self.screen.pending
        host.trace_shutdown(f"preview pending={bool(pending and not pending.done())} "
                            f"editor tasks={len(self.jobs)}")
        for task, _ in self.jobs.values():
            if task:
                task.cancel()

    def release_playback(self):
        # Не скасовуємо навіть ще не розпочате завдання. Черга пулу зберігає кадр.
        if self.screen.pending is not None:
            if not self.screen.pending.done():
                return False
            self.screen.pending = None
            host.trace_shutdown("preview released")
        if self.player:
            self.stop_playback()
        return not self.pending_players

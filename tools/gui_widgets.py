"""Спільні елементи інтерфейсу."""

from i18n import t
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QVBoxLayout, QWidget,
)


def label(text="", kind="hint"):
    widget = QLabel()
    widget.setTextFormat(Qt.PlainText)
    widget.setObjectName(kind)
    widget.setText(text)
    widget.setWordWrap(True)
    return widget


def button(text, callback=None, kind=""):
    widget = QPushButton(text)
    widget.setObjectName(kind)
    widget.setCursor(Qt.PointingHandCursor)
    if callback is not None:
        widget.clicked.connect(callback)
    return widget


def row(*widgets):
    layout = QHBoxLayout()
    for widget in widgets:
        if widget is None:
            layout.addStretch()
        else:
            layout.addWidget(widget)
    return layout


def panel(title):
    frame = QFrame()
    frame.setObjectName("panel")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(18, 15, 18, 16)
    layout.setSpacing(10)
    layout.addWidget(label(title, "section"))
    return frame, layout


def combo(options):
    box = QComboBox()
    for name, value in options:
        box.addItem(name, value)
    return box


def message(parent, text, title="Video Transcriber", *, ask=False):
    box = QMessageBox(parent)
    box.setWindowTitle(title)
    box.setTextFormat(Qt.PlainText)
    box.setText(text)
    if ask:
        yes = box.addButton(t("common.yes"), QMessageBox.YesRole)
        box.setDefaultButton(box.addButton(t("common.no"), QMessageBox.NoRole))
    else:
        box.addButton(t("common.close"), QMessageBox.AcceptRole)
    try:
        box.exec()
        return ask and box.clickedButton() == yes
    finally:
        box.deleteLater()


class FileField(QWidget):
    chosen = Signal()

    def __init__(self, hint, *, folder=False):
        super().__init__()
        self.folder = folder
        self.edit = QLineEdit()
        self.edit.setPlaceholderText(hint)
        self.edit.setClearButtonEnabled(True)
        layout = row(self.edit, button(t("common.browse"), self.choose))
        layout.setContentsMargins(0, 0, 0, 0)
        self.setLayout(layout)

    def choose(self):
        if self.folder:
            path = QFileDialog.getExistingDirectory(self, t("common.folder"))
        else:
            path = QFileDialog.getOpenFileName(self, t("common.media"))[0]
        if path:
            self.edit.setText(path)
            self.chosen.emit()

    def value(self):
        return self.edit.text().strip()

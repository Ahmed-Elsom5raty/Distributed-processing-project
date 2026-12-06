"""Small reusable Qt widgets shared by the three screens."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QDialog, QFileDialog, QFrame, QHBoxLayout,
                               QLabel, QPushButton, QSizePolicy, QVBoxLayout,
                               QWidget)
from matplotlib.backends.backend_qtagg import (FigureCanvasQTAgg,
                                               NavigationToolbar2QT)
from matplotlib.figure import Figure


class KpiTile(QFrame):
    def __init__(self, label, value="-", parent=None):
        super().__init__(parent)
        self.setObjectName("Kpi")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 9, 12, 9)
        layout.setSpacing(1)
        self.value_label = QLabel(str(value))
        self.value_label.setObjectName("KpiValue")
        self.label_widget = QLabel(label)
        self.label_widget.setObjectName("KpiLabel")
        layout.addWidget(self.value_label)
        layout.addWidget(self.label_widget)

    def set_value(self, value, color=None):
        self.value_label.setText(str(value))
        if color:
            self.value_label.setStyleSheet(f"color: {color};")
        else:
            self.value_label.setStyleSheet("")


class Badge(QLabel):
    def __init__(self, text="", color="#6b7280", parent=None):
        super().__init__(text, parent)
        self.setObjectName("Badge")
        self.set_color(color)

    def set_color(self, color):
        self.setStyleSheet(
            f"background: {color}22; color: {color}; "
            f"border: 1px solid {color}55; padding: 3px 8px; "
            "border-radius: 8px; font-weight: 600;")


class ChartCard(QFrame):
    def __init__(self, title, theme, parent=None):
        super().__init__(parent)
        self.setObjectName("Card")
        self.theme = theme
        self._builder = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(4)
        header = QHBoxLayout()
        self.title_label = QLabel(title)
        self.title_label.setObjectName("SectionTitle")
        header.addWidget(self.title_label)
        header.addStretch(1)
        self.expand_button = QPushButton("Expand")
        self.expand_button.setFixedHeight(26)
        self.expand_button.clicked.connect(self._expand)
        self.save_button = QPushButton("Save PNG")
        self.save_button.setFixedHeight(26)
        self.save_button.clicked.connect(self._save)
        header.addWidget(self.expand_button)
        header.addWidget(self.save_button)
        layout.addLayout(header)
        self.subtitle = QLabel("")
        self.subtitle.setObjectName("Muted")
        self.subtitle.setWordWrap(True)
        layout.addWidget(self.subtitle)
        self.canvas = FigureCanvasQTAgg(Figure(figsize=(5, 3)))
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.canvas.setMinimumHeight(210)
        layout.addWidget(self.canvas, 1)

    def render(self, builder, subtitle=None):
        self._builder = builder
        if subtitle is not None:
            self.subtitle.setText(subtitle)
        self.refresh()

    def refresh(self):
        if self._builder is None:
            return
        figure = self._builder(self.theme)
        self.set_figure(figure)

    def set_figure(self, figure):
        self.canvas.figure = figure
        figure.set_canvas(self.canvas)
        self.canvas.draw_idle()

    def _save(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save chart", f"{self.title_label.text()}.png",
            "PNG images (*.png)")
        if not path:
            return
        if not path.lower().endswith(".png"):
            path += ".png"
        self.canvas.figure.savefig(path, dpi=160,
                                   facecolor=self.theme.panel)

    def _expand(self):
        if self._builder is None:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle(self.title_label.text())
        dialog.resize(900, 640)
        layout = QVBoxLayout(dialog)
        figure = self._builder(self.theme)
        canvas = FigureCanvasQTAgg(figure)
        toolbar = NavigationToolbar2QT(canvas, dialog)
        layout.addWidget(toolbar)
        layout.addWidget(canvas, 1)
        close = QPushButton("Close")
        close.clicked.connect(dialog.accept)
        layout.addWidget(close, 0, Qt.AlignRight)
        dialog.exec()


def section_title(text):
    label = QLabel(text)
    label.setObjectName("SectionTitle")
    return label


def title_label(text):
    label = QLabel(text)
    label.setObjectName("Title")
    return label


def muted(text=""):
    label = QLabel(text)
    label.setObjectName("Muted")
    label.setWordWrap(True)
    return label


def card(*widgets, spacing=8):
    frame = QFrame()
    frame.setObjectName("Card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(12, 10, 12, 10)
    layout.setSpacing(spacing)
    for widget in widgets:
        if isinstance(widget, QWidget):
            layout.addWidget(widget)
        else:
            layout.addLayout(widget)
    return frame

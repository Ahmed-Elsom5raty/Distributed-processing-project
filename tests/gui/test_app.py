from PySide6.QtCore import QCoreApplication, QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QScrollArea

import gui.app as app_module
from gui.history import ExperimentStore


def _window(qtbot, tmp_path, monkeypatch):
    store = ExperimentStore(tmp_path)
    monkeypatch.setattr(app_module, "ExperimentStore", lambda: store)
    window = app_module.MainWindow(demo=True)
    qtbot.addWidget(window)
    window.show()
    return window, store


def test_app_starts_and_all_screens_render(qtbot, tmp_path, monkeypatch):
    window, _ = _window(qtbot, tmp_path, monkeypatch)
    assert window.stack.count() == 3
    assert window.configure is not None
    assert window.monitor is not None
    assert window.results is not None
    for index in range(3):
        window.stack.setCurrentIndex(index)
        assert window.stack.currentIndex() == index
        assert window.stack.currentWidget() is not None
        assert window.stack.currentWidget().findChild(QScrollArea) is not None
    assert window.results.table.model().rowCount() == 0
    window.close()


def test_wheel_hover_does_not_change_inputs(qtbot, tmp_path, monkeypatch):
    window, _ = _window(qtbot, tmp_path, monkeypatch)
    before_k = window.configure.km_k.value()
    before_mode = window.configure.mode_combo.currentIndex()
    for widget in (window.configure.km_k, window.configure.mode_combo):
        pos = QPointF(5, 5)
        wheel = QWheelEvent(
            pos, pos, QPoint(0, 0), QPoint(0, 120),
            Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False,
        )
        QCoreApplication.sendEvent(widget, wheel)
    assert window.configure.km_k.value() == before_k
    assert window.configure.mode_combo.currentIndex() == before_mode
    window.close()

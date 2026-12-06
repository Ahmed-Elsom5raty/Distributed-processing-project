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
    assert window.results.table.model().rowCount() == 0
    window.close()

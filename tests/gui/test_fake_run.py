import gui.app as app_module
from gui.engine import registry
from gui.history import ExperimentStore


def _window(qtbot, tmp_path, monkeypatch):
    store = ExperimentStore(tmp_path)
    monkeypatch.setattr(app_module, "ExperimentStore", lambda: store)
    window = app_module.MainWindow(demo=True)
    qtbot.addWidget(window)
    window.show()
    return window, store


def _fake(mode="multicore", n=400, chunk=100, repeats=1, kill_after=None):
    config = registry.default_config("kmeans", mode)
    config["fake"] = True
    config["dataset"]["n"] = n
    config["execution"]["chunk_size"] = chunk
    config["execution"]["repeats"] = repeats
    config["execution"]["workers"] = 2
    config["execution"]["kill_after"] = kill_after
    return config


def test_fake_run_live_updates_and_counts(qtbot, tmp_path, monkeypatch):
    window, store = _window(qtbot, tmp_path, monkeypatch)
    received = []
    progress = []
    window.worker.task_received.connect(lambda record: received.append(record))
    window.worker.progress.connect(lambda info: progress.append(info))
    with qtbot.waitSignal(window.worker.study_finished, timeout=20000):
        window._run([_fake()])
    qtbot.waitUntil(lambda: len(store.all()) == 1, timeout=10000)
    records = store.all()
    assert len(records) == 1
    record = records[0]
    assert record["tasks"] == len(store.tasks(record["id"]))
    assert len(received) == record["tasks"]
    assert len(progress) > 0
    assert window.monitor.tasks
    assert window.monitor.preview is not None
    assert int(window.monitor.tiles["workers"].value_label.text()) >= 1
    assert "Final SSE:" in window.monitor.summary_label.text()
    window.close()


def test_stop_works_mid_run(qtbot, tmp_path, monkeypatch):
    window, store = _window(qtbot, tmp_path, monkeypatch)
    config = _fake(n=50_000, chunk=10)
    with qtbot.waitSignal(window.worker.study_finished, timeout=20000):
        window._run([config])
        qtbot.wait(150)
        window._stop()
    qtbot.waitUntil(lambda: len(store.all()) == 1, timeout=10000)
    record = store.all()[0]
    assert record["stopped"] is True
    assert record["tasks"] < 160 * 3
    window.close()

import gui.app as app_module
from gui.engine import registry
from gui.history import ExperimentStore


def test_fake_kill_produces_red_and_green_events(qtbot, tmp_path,
                                                 monkeypatch):
    store = ExperimentStore(tmp_path)
    monkeypatch.setattr(app_module, "ExperimentStore", lambda: store)
    window = app_module.MainWindow(demo=True)
    qtbot.addWidget(window)
    window.show()
    config = registry.default_config("kmeans", "distributed")
    config["fake"] = True
    config["dataset"]["n"] = 400
    config["execution"]["chunk_size"] = 100
    config["execution"]["repeats"] = 1
    config["execution"]["workers"] = 2
    config["execution"]["kill_after"] = 0.05
    with qtbot.waitSignal(window.worker.study_finished, timeout=20000):
        window._run([config])
    qtbot.waitUntil(lambda: len(store.all()) == 1, timeout=10000)
    record = store.all()[0]
    events = store.events(record["id"])
    names = [event["event"] for event in events]
    assert "worker_killed" in names
    assert "failure_detected" in names
    assert "task_rescheduled" in names
    colors = {}
    for index in range(window.monitor.event_list.count()):
        item = window.monitor.event_list.item(index)
        colors[item.text()] = item.foreground().color().name()
    failure = [text for text in colors if "worker_killed" in text]
    recovery = [text for text in colors if "task_rescheduled" in text]
    assert failure and colors[failure[0]] == window.theme.failure
    assert recovery and colors[recovery[0]] == window.theme.recovery
    window.close()

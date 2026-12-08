"""QThread worker: runs the engine and forwards callbacks as Qt signals."""
import threading
import traceback

from PySide6.QtCore import QObject, Signal, Slot

from . import registry
from .adapter import run_experiment


class _Callbacks:
    def __init__(self, worker, stop_event):
        self.worker = worker
        self.stop_event = stop_event

    def on_task(self, record):
        self.worker.task_received.emit(dict(record))

    def on_progress(self, *args):
        if len(args) == 1 and isinstance(args[0], dict):
            info = dict(args[0])
        elif len(args) == 3:
            info = {"iteration": args[0], "shift": args[1], "sse": args[2]}
        elif len(args) == 2:
            info = {"iteration": args[0], "delta": args[1]}
        else:
            info = {"iteration": args[0] if args else 0}
        self.worker.progress.emit(info)

    def on_event(self, event):
        self.worker.event_received.emit(dict(event))

    def on_repeat(self, index, total):
        self.worker.repeat_started.emit(int(index), int(total))

    def on_sample(self, sample):
        self.worker.resource_sampled.emit(dict(sample))

    def should_stop(self):
        return self.stop_event.is_set()


class EngineWorker(QObject):
    experiment_started = Signal(int, int, object)
    repeat_started = Signal(int, int)
    task_received = Signal(object)
    progress = Signal(object)
    event_received = Signal(object)
    resource_sampled = Signal(object)
    experiment_finished = Signal(object)
    study_finished = Signal()
    failed = Signal(str)

    def __init__(self, cluster_manager=None, parent=None):
        super().__init__(parent)
        self.cluster_manager = cluster_manager
        self.stop_event = threading.Event()
        self.controller = None

    @Slot(list)
    def run(self, configs):
        self.stop_event.clear()
        try:
            for index, config in enumerate(configs):
                if self.stop_event.is_set():
                    break
                self.experiment_started.emit(index + 1, len(configs), config)
                controller = self._make_controller(config)
                self.controller = controller
                client = self._make_client(config)
                callbacks = _Callbacks(self, self.stop_event)
                payload = run_experiment(config, callbacks,
                                         controller=controller, client=client)
                self.experiment_finished.emit(payload)
            self.study_finished.emit()
        except Exception:
            self.failed.emit(traceback.format_exc())
        finally:
            self.controller = None

    def _make_controller(self, config):
        if config.get("fake"):
            from .fake import FakeController
            return FakeController()
        if config["mode"] != "distributed":
            return None
        algorithm = (config["graph"]["algorithm"]
                     if config["problem"] == "graph" else None)
        if not registry.supports(config["problem"], "distributed", "controller",
                                 algorithm):
            return None
        from common.control import RunController
        return RunController()

    def _make_client(self, config):
        if config.get("fake") or config["mode"] != "distributed":
            return None
        if self.cluster_manager is None:
            return None
        return self.cluster_manager.get_client(
            int(config["execution"].get("workers", 1)))

    def stop(self):
        self.stop_event.set()

    def request_kill(self):
        controller = self.controller
        if controller is None:
            return False
        threading.Thread(target=controller.kill_worker,
                         kwargs={"timeout": 10.0}, daemon=True).start()
        return True

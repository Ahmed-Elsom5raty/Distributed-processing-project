import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("QT_API", "pyside6")

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import pytest  # noqa: E402

from gui.engine import adapter, registry  # noqa: E402
from gui.history import ExperimentStore  # noqa: E402


class Callbacks:
    def __init__(self):
        self.tasks = []
        self.events = []
        self.progress = []
        self.repeats = 0

    def on_task(self, record):
        self.tasks.append(record)

    def on_progress(self, *args):
        self.progress.append(args)

    def on_event(self, event):
        self.events.append(event)

    def on_repeat(self, index, total):
        self.repeats += 1

    def should_stop(self):
        return False


@pytest.fixture
def callbacks():
    return Callbacks()


@pytest.fixture
def make_fake_payload():
    def build(problem="kmeans", mode="multicore", n=400, chunk=100,
              repeats=1, kill_after=None):
        config = registry.default_config(problem, mode)
        config["fake"] = True
        config["dataset"]["n"] = n
        config["execution"]["chunk_size"] = chunk
        config["execution"]["repeats"] = repeats
        config["execution"]["workers"] = 2
        config["execution"]["kill_after"] = kill_after
        return adapter.run_experiment(config, Callbacks())
    return build


@pytest.fixture
def make_real_config():
    def build(problem, mode, algorithm=None, n=200, chunk=50):
        config = registry.default_config(problem, mode)
        config["dataset"]["n"] = n
        config["dataset"]["seed"] = 7
        config["execution"]["seed"] = 7
        config["execution"]["workers"] = 2
        config["execution"]["chunk_size"] = chunk
        config["execution"]["repeats"] = 1
        if problem == "kmeans":
            config["dataset"].update({"dim": 2, "true_k": 3})
            config["kmeans"].update({"k": 3, "max_iter": 10, "tol": 1e-6})
        else:
            config["dataset"].update({"avg_degree": 4, "kind": "random"})
            config["graph"].update({"algorithm": algorithm, "sources": 6,
                                    "max_iter": 10, "tol": 1e-10})
            if algorithm == "bfs":
                config["execution"]["chunk_size"] = 2
        return config
    return build


@pytest.fixture
def store(tmp_path):
    return ExperimentStore(tmp_path)

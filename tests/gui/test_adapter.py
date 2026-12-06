import numpy as np

from gui.engine import adapter, registry

MODES = ("sequential", "multicore", "distributed")


class Callbacks:
    def __init__(self):
        self.tasks = []
        self.events = []

    def on_task(self, record):
        self.tasks.append(record)

    def on_progress(self, *args):
        pass

    def on_event(self, event):
        self.events.append(event)

    def on_repeat(self, index, total):
        pass

    def should_stop(self):
        return False


def _run(config):
    return adapter.run_experiment(config, Callbacks())


def test_kmeans_all_modes_match_sequential(make_real_config):
    payloads = {mode: _run(make_real_config("kmeans", mode))
                for mode in MODES}
    sequential = payloads["sequential"]
    base = sequential["arrays"]["centers"]
    for mode, payload in payloads.items():
        assert np.array_equal(payload["arrays"]["centers"], base), mode
        assert (payload["record"]["iterations"]
                == sequential["record"]["iterations"]), mode
    datasets = [registry.build_dataset(make_real_config("kmeans", mode))
                for mode in MODES]
    for data in datasets[1:]:
        assert np.array_equal(data["init"], datasets[0]["init"])


def test_graph_all_algorithms_all_modes_match_sequential(make_real_config):
    key = {"bfs": "summary", "degree": "degree", "pagerank": "ranks"}
    for algorithm in ("bfs", "degree", "pagerank"):
        payloads = {mode: _run(make_real_config("graph", mode, algorithm))
                    for mode in MODES}
        base = payloads["sequential"]["arrays"][key[algorithm]]
        for mode, payload in payloads.items():
            result = payload["arrays"][key[algorithm]]
            if algorithm == "pagerank":
                assert np.allclose(result, base, atol=1e-6), mode
            else:
                assert np.array_equal(result, base), mode

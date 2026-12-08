from matplotlib.figure import Figure

from gui import charts
from gui.theme import LIGHT


def test_charts_return_figures_for_data_and_empty(make_fake_payload):
    payload = make_fake_payload()
    records = [payload["record"]]
    functions = [
        charts.execution_time, charts.speedup_efficiency,
        charts.chunk_size, charts.kmeans_quality, charts.density,
        charts.chunk_effects, charts.scalability,
    ]
    for function in functions:
        assert isinstance(function(records, LIGHT), Figure)
        assert isinstance(function([], LIGHT), Figure)


def test_worker_timeline_and_live_resources(make_fake_payload):
    payload = make_fake_payload()
    entries = [{"label": "run", "tasks": payload["tasks"],
                "events": payload["events"]}]
    assert isinstance(charts.worker_timeline(entries, LIGHT), Figure)
    assert isinstance(charts.worker_timeline(entries * 2, LIGHT), Figure)
    assert isinstance(charts.worker_timeline([], LIGHT), Figure)
    assert isinstance(charts.live_resources([], LIGHT), Figure)
    samples = [{"time": 0.0, "cpu_percent": 10.0, "ram_mb": 100.0},
               {"time": 1.0, "cpu_percent": 20.0, "ram_mb": 110.0}]
    assert isinstance(charts.live_resources(samples, LIGHT), Figure)


def test_algorithm_result_charts(make_fake_payload):
    km_payload = make_fake_payload("kmeans", "multicore")
    assert isinstance(charts.kmeans_scatter(km_payload["preview"], LIGHT), Figure)
    assert isinstance(charts.kmeans_scatter(None, LIGHT), Figure)
    assert isinstance(charts.algorithm_results(km_payload["preview"], LIGHT), Figure)
    assert isinstance(charts.algorithm_results(None, LIGHT), Figure)

    from gui.engine import adapter, registry
    from tests.gui.conftest import Callbacks
    for alg in ("bfs", "pagerank", "degree"):
        cfg = registry.default_config("graph", "multicore")
        cfg["fake"] = True
        cfg["graph"]["algorithm"] = alg
        cfg["dataset"]["n"] = 200
        cfg["execution"]["chunk_size"] = 10
        cfg["execution"]["repeats"] = 1
        payload = adapter.run_experiment(cfg, Callbacks())
        assert isinstance(charts.algorithm_results(payload["preview"], LIGHT), Figure)

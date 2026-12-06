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

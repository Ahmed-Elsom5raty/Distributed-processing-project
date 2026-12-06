import csv

import numpy as np

from gui import history


def test_derived_metrics_on_handmade_record():
    record = {"avg_time": 10.0, "workers": 4, "compute_time": 20.0}
    reference = {"avg_time": 20.0}
    history.derive(record, reference)
    assert record["utilization"] == 50.0
    assert record["overhead"] == 5.0
    assert record["speedup"] == 2.0
    assert record["efficiency"] == 0.5


def test_derived_metrics_from_tasks():
    record = {"avg_time": 4.0, "workers": 2}
    tasks = [
        {"start": 0.0, "end": 1.0},
        {"start": 1.0, "end": 3.0},
    ]
    history.derive(record, tasks=tasks)
    assert record["compute_time"] == 3.0
    assert record["avg_task_time"] == 1.5
    assert record["utilization"] == 37.5
    assert record["overhead"] == 2.5


def test_correctness_rules():
    kmeans = {"problem": "kmeans", "iterations": 3}
    kmeans_ref = {"problem": "kmeans", "iterations": 3}
    arrays = {"centers": np.array([[1.0, 2.0], [3.0, 4.0]])}
    label, diff = history.check_correctness(kmeans, kmeans_ref, arrays,
                                            arrays)
    assert label == "identical" and diff == 0.0
    kmeans["iterations"] = 4
    assert history.check_correctness(kmeans, kmeans_ref, arrays,
                                     arrays)[0] == "differs"

    for algorithm, key in (("bfs", "summary"), ("degree", "degree")):
        record = {"problem": "graph", "algorithm": algorithm}
        reference = {"problem": "graph", "algorithm": algorithm}
        a = {key: np.array([1, 2, 3])}
        b = {key: np.array([1, 2, 3])}
        assert history.check_correctness(record, reference, a, b)[0] == \
            "identical"
        c = {key: np.array([1, 2, 4])}
        assert history.check_correctness(record, reference, a, c)[0] == \
            "differs"

    pagerank = {"problem": "graph", "algorithm": "pagerank"}
    ref = {"problem": "graph", "algorithm": "pagerank"}
    a = {"ranks": np.array([0.5, 0.5])}
    close = {"ranks": np.array([0.5, 0.5000005])}
    label, diff = history.check_correctness(pagerank, ref, a, close)
    assert label == "within tolerance" and diff < 1e-6
    far = {"ranks": np.array([0.5, 0.6])}
    assert history.check_correctness(pagerank, ref, a, far)[0] == "differs"


def test_store_persistence_and_csv_roundtrip(tmp_path, make_fake_payload):
    store = history.ExperimentStore(tmp_path)
    payload = make_fake_payload()
    store.add(payload)
    reloaded = history.ExperimentStore(tmp_path)
    assert len(reloaded.all()) == 1
    assert reloaded.all()[0]["id"] == payload["record"]["id"]

    csv_path = tmp_path / "history.csv"
    store.export_csv(csv_path, store.all(), payload["record"])
    with open(csv_path, newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    assert rows[0] == [label for _, label in history.HISTORY_COLUMNS]
    assert len(rows) == 2
    task_path = tmp_path / "history_tasks.csv"
    assert task_path.exists()
    with open(task_path, newline="", encoding="utf-8") as handle:
        task_rows = list(csv.reader(handle))
    assert len(task_rows) == len(payload["tasks"]) + 1

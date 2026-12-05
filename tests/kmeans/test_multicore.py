import numpy as np
import pytest
from sklearn.cluster import KMeans

from kmeans.data import generate_data, init_centers
from kmeans.multicore import run_multicore
from kmeans.sequential import run_sequential


@pytest.mark.parametrize("scheduling", ["dynamic", "static"])
def test_matches_sequential(scheduling):
    X = generate_data(1_003)
    init = init_centers(X, 5)
    seq = run_sequential(X, init, 101)
    mc = run_multicore(X, init, 101, workers=2, scheduling=scheduling)
    assert mc["iterations"] == seq["iterations"]
    assert np.array_equal(mc["centers"], seq["centers"])
    assert mc["sse"] == seq["sse"]


@pytest.mark.parametrize("workers,chunk", [(1, 333), (4, 700), (3, 7), (2, 5_000)])
def test_edge_shapes_and_counts(workers, chunk):
    X = generate_data(1_000)
    init = init_centers(X, 5)
    result = run_multicore(X, init, chunk, workers=workers)
    chunks = (len(X) + chunk - 1) // chunk
    assert len(result["tasks"]) == chunks * result["iterations"]
    if result["iterations"]:
        assert sum(min(chunk, len(X) - i * chunk)
                   for i in range(chunks)) == len(X)


def test_matches_sklearn():
    X = generate_data(2_000)
    init = init_centers(X, 5)
    ours = run_multicore(X, init, 179, workers=2, tol=0, max_iter=300)
    ref = KMeans(5, init=init, n_init=1, tol=0, max_iter=300,
                 algorithm="lloyd").fit(X)
    assert np.allclose(ours["centers"], ref.cluster_centers_)


def test_task_log_and_setup_time():
    X = generate_data(1_000)
    result = run_multicore(X, init_centers(X, 5), 100, workers=2)
    assert result["setup_time"] > 0
    assert result["workers"] == 2
    assert result["scheduling"] == "dynamic"
    assert len(result["tasks"]) == 10 * result["iterations"]
    assert all(t["end"] >= t["start"] and t["status"] == "done"
               and "worker_id" in t for t in result["tasks"])


def test_stop_and_invalid_scheduling():
    X = generate_data(1_000)
    init = init_centers(X, 5)
    result = run_multicore(X, init, 100, workers=2,
                           should_stop=lambda: True)
    assert result["iterations"] == 0
    assert np.array_equal(result["centers"], init)
    with pytest.raises(ValueError):
        run_multicore(X, init, 100, workers=2, scheduling="random")


def test_static_assignment_is_fixed():
    X = generate_data(1_000)
    result = run_multicore(X, init_centers(X, 5), 100, workers=2,
                           scheduling="static")
    owners = {}
    for task in result["tasks"]:
        owners.setdefault(task["task_id"], set()).add(task["worker_id"])
    # every task stays on one worker, and each worker gets its own half
    assert all(len(ids) == 1 for ids in owners.values())
    first = set().union(*(owners[i] for i in range(5)))
    second = set().union(*(owners[i] for i in range(5, 10)))
    assert len(first) == len(second) == 1 and first != second

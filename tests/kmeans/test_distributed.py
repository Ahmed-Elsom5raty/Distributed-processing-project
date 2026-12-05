import numpy as np
import pytest

pytest.importorskip("distributed")

from common.control import start_cluster, stop_cluster  # noqa: E402
from kmeans.data import generate_data, init_centers  # noqa: E402
from kmeans.distributed import run_distributed  # noqa: E402
from kmeans.sequential import run_sequential  # noqa: E402


@pytest.fixture(scope="module")
def client():
    cluster, client = start_cluster(2)
    yield client
    stop_cluster(cluster, client)


@pytest.mark.parametrize("scheduling", ["dynamic", "static"])
def test_matches_sequential(client, scheduling):
    X = generate_data(1_003, k=3)
    init = init_centers(X, 3)
    seq = run_sequential(X, init, 101)
    dk = run_distributed(X, init, 101, client=client, scheduling=scheduling)
    assert dk["iterations"] == seq["iterations"]
    assert np.array_equal(dk["centers"], seq["centers"])
    assert dk["sse"] == seq["sse"]
    assert dk["workers"] == 2 and dk["alive_workers"] == 2
    assert dk["scheduling"] == scheduling


@pytest.mark.parametrize("workers,chunk", [(1, 333), (3, 7), (2, 5_000)])
def test_edge_shapes(workers, chunk):
    # one worker, more workers than chunks, a chunk bigger than the data
    X = generate_data(1_000, k=5)
    init = init_centers(X, 5)
    seq = run_sequential(X, init, chunk)
    dk = run_distributed(X, init, chunk, workers=workers)
    assert np.array_equal(dk["centers"], seq["centers"])
    assert dk["sse"] == seq["sse"]
    chunks = -(-len(X) // chunk)
    assert len(dk["tasks"]) == chunks * dk["iterations"]


def test_static_pins_tasks(client):
    X = generate_data(1_000, k=5)
    result = run_distributed(X, init_centers(X, 5), 100, client=client,
                             scheduling="static")
    owners = {}
    for task in result["tasks"]:
        owners.setdefault(task["task_id"], set()).add(task["worker_id"])
    # every task stays on one worker, and each worker gets its own half
    assert all(len(ids) == 1 for ids in owners.values())
    first = set().union(*(owners[i] for i in range(5)))
    second = set().union(*(owners[i] for i in range(5, 10)))
    assert len(first) == len(second) == 1 and first != second


def test_result_fields_and_stop(client):
    X = generate_data(1_000, k=5)
    init = init_centers(X, 5)
    result = run_distributed(X, init, 100, client=client)
    for key in ("centers", "sse", "iterations", "converged", "stopped",
                "tasks", "setup_time", "workers", "scheduling", "sse_time",
                "events", "alive_workers"):
        assert key in result
    assert result["setup_time"] >= 0 and result["sse_time"] >= 0
    assert len(result["tasks"]) == 10 * result["iterations"]
    assert all(t["status"] == "done" and "worker_id" in t
               for t in result["tasks"])
    stopped = run_distributed(X, init, 100, client=client,
                              should_stop=lambda: True)
    assert stopped["iterations"] == 0 and stopped["stopped"] is True
    with pytest.raises(ValueError):
        run_distributed(X, init, 100, client=client, scheduling="random")

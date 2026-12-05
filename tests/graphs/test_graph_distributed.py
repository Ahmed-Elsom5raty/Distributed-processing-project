import numpy as np
import pytest

pytest.importorskip("distributed")

from graph.data import generate_graph, pick_sources  # noqa: E402
from graph.distributed import (run_distributed, start_cluster,  # noqa: E402
                               stop_cluster)
from graph.sequential import run_sequential  # noqa: E402

KEY = {"bfs": "summary", "degree": "degree", "pagerank": "ranks"}


@pytest.fixture(scope="module")
def client():
    cluster, client = start_cluster(2)
    yield client
    stop_cluster(cluster, client)


def kwargs(g, algorithm):
    return {"sources": pick_sources(g, 9)} if algorithm == "bfs" else {}


@pytest.mark.parametrize("algorithm", ["bfs", "degree", "pagerank"])
@pytest.mark.parametrize("scheduling", ["dynamic", "static"])
def test_matches_sequential(client, algorithm, scheduling):
    g = generate_graph(1_003, 4)
    kw = kwargs(g, algorithm)
    chunk = 2 if algorithm == "bfs" else 101
    seq = run_sequential(g, algorithm, chunk, **kw)
    dk = run_distributed(g, algorithm, chunk, scheduling=scheduling,
                         client=client, **kw)
    assert dk["iterations"] == seq["iterations"]
    assert np.array_equal(dk[KEY[algorithm]], seq[KEY[algorithm]])
    assert dk["workers"] == 2 and dk["alive_workers"] == 2


def test_pagerank_workers_get_new_ranks_every_iteration(client):
    # stale ranks would change the number of iterations and the result
    g = generate_graph(2_000, 5)
    seq = run_sequential(g, "pagerank", 250)
    dk = run_distributed(g, "pagerank", 250, client=client)
    assert seq["iterations"] > 5
    assert dk["iterations"] == seq["iterations"]
    assert np.array_equal(dk["ranks"], seq["ranks"])


def test_bfs_distances_identical(client):
    g = generate_graph(1_500, 4)
    kw = {"sources": pick_sources(g, 6), "keep_distances": True}
    seq = run_sequential(g, "bfs", 1, **kw)
    dk = run_distributed(g, "bfs", 2, client=client, **kw)
    assert np.array_equal(dk["distances"], seq["distances"])


@pytest.mark.parametrize("workers,chunk", [(1, 333), (3, 7), (2, 5_000)])
def test_edge_shapes(workers, chunk):
    # one worker, more workers than chunks, a chunk bigger than the graph
    g = generate_graph(1_000, 4)
    seq = run_sequential(g, "pagerank", chunk)
    dk = run_distributed(g, "pagerank", chunk, workers=workers)
    assert np.array_equal(dk["ranks"], seq["ranks"])
    assert len(dk["tasks"]) == (-(-g.n // chunk)) * dk["iterations"]


def test_task_log_and_stop(client):
    g = generate_graph(1_000, 4)
    result = run_distributed(g, "degree", 100, client=client)
    assert result["setup_time"] >= 0
    assert len(result["tasks"]) == 10
    assert all(t["status"] == "done" and "worker_id" in t
               for t in result["tasks"])
    stopped = run_distributed(g, "pagerank", 100, client=client,
                              should_stop=lambda: True)
    assert stopped["iterations"] == 0
    with pytest.raises(ValueError):
        run_distributed(g, "pagerank", 100, client=client, scheduling="random")


def test_fault_tolerance_bfs():
    g = generate_graph(100_000, 5)
    kw = {"sources": pick_sources(g, 30)}
    seq = run_sequential(g, "bfs", 1, **kw)
    dk = run_distributed(g, "bfs", 1, workers=3, kill_after=0.05, **kw)
    events = [e["event"] for e in dk["events"]]
    assert events[:2] == ["worker_killed", "failure_detected"]
    failed = [t for t in dk["tasks"] if t["status"] == "failed"]
    assert failed  # the dead worker was running something
    assert dk["alive_workers"] == 2
    # the lost tasks ran again, on a worker that is still alive
    dead = {t["worker_id"] for t in failed}
    assert "task_rescheduled" in events
    assert all(e["new_worker"] not in dead
               for e in dk["events"] if e["event"] == "task_rescheduled")
    # nothing lost, nothing counted twice
    done = [t["task_id"] for t in dk["tasks"] if t["status"] == "done"]
    assert sorted(done) == list(range(30))
    assert np.array_equal(dk["summary"], seq["summary"])


def test_fault_tolerance_pagerank():
    # the failure happens between two iterations of a running PageRank
    g = generate_graph(100_000, 5)
    seq = run_sequential(g, "pagerank", 5_000, max_iter=30, tol=0)
    dk = run_distributed(g, "pagerank", 5_000, workers=3, kill_after=0.05,
                         max_iter=30, tol=0)
    assert dk["alive_workers"] == 2
    assert dk["iterations"] == seq["iterations"] == 30
    assert np.array_equal(dk["ranks"], seq["ranks"])


def test_static_pins_tasks(client):
    g = generate_graph(1_000, 4)
    result = run_distributed(g, "degree", 100, client=client,
                             scheduling="static")
    owners = {t["task_id"]: t["worker_id"] for t in result["tasks"]}
    # each worker gets its own contiguous half of the tasks
    assert len({owners[i] for i in range(5)}) == 1
    assert len({owners[i] for i in range(5, 10)}) == 1
    assert owners[0] != owners[5]


def test_on_task_is_live_bfs(client):
    g = generate_graph(50_000, 5)
    calls = []
    result = run_distributed(g, "bfs", 1, client=client,
                             sources=pick_sources(g, 20),
                             on_task=lambda record: calls.append(
                                 record["end"]))
    assert len(calls) == len(result["tasks"])
    assert calls[0] < max(t["end"] for t in result["tasks"])

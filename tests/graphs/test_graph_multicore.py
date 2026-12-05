import numpy as np
import pytest

from graph.data import generate_graph, pick_sources
from graph.multicore import run_multicore
from graph.sequential import run_sequential

KEY = {"bfs": "summary", "degree": "degree", "pagerank": "ranks"}


def kwargs(g, algorithm):
    return {"sources": pick_sources(g, 9)} if algorithm == "bfs" else {}


@pytest.mark.parametrize("algorithm", ["bfs", "degree", "pagerank"])
@pytest.mark.parametrize("scheduling", ["dynamic", "static"])
def test_matches_sequential(algorithm, scheduling):
    g = generate_graph(1_003, 4)
    kw = kwargs(g, algorithm)
    chunk = 2 if algorithm == "bfs" else 101
    seq = run_sequential(g, algorithm, chunk, **kw)
    mc = run_multicore(g, algorithm, chunk, workers=2,
                       scheduling=scheduling, **kw)
    assert mc["iterations"] == seq["iterations"]
    assert np.array_equal(mc[KEY[algorithm]], seq[KEY[algorithm]])


def test_bfs_distances_identical():
    g = generate_graph(1_500, 4)
    kw = {"sources": pick_sources(g, 6), "keep_distances": True}
    seq = run_sequential(g, "bfs", 1, **kw)
    mc = run_multicore(g, "bfs", 2, workers=2, **kw)
    assert np.array_equal(mc["distances"], seq["distances"])


def test_balanced_chunks_same_ranks():
    g = generate_graph(2_000, 5, kind="powerlaw")
    seq = run_sequential(g, "pagerank", 250)
    mc = run_multicore(g, "pagerank", 250, workers=2, balance=True)
    assert np.array_equal(mc["ranks"], seq["ranks"])


@pytest.mark.parametrize("workers,chunk", [(1, 333), (4, 700), (3, 7), (2, 5_000)])
def test_edge_shapes_and_counts(workers, chunk):
    # one worker, more workers than chunks, uneven and huge chunks
    g = generate_graph(1_000, 4)
    seq = run_sequential(g, "pagerank", chunk)
    result = run_multicore(g, "pagerank", chunk, workers=workers)
    chunks = (g.n + chunk - 1) // chunk
    assert len(result["tasks"]) == chunks * result["iterations"]
    assert np.array_equal(result["ranks"], seq["ranks"])


def test_task_log_and_setup_time():
    g = generate_graph(1_000, 4)
    result = run_multicore(g, "degree", 100, workers=2)
    assert result["setup_time"] > 0
    assert result["workers"] == 2
    assert result["scheduling"] == "dynamic"
    assert len(result["tasks"]) == 10
    assert all(t["end"] >= t["start"] and t["status"] == "done"
               and "worker_id" in t for t in result["tasks"])


def test_stop_and_invalid_arguments():
    g = generate_graph(1_000, 4)
    result = run_multicore(g, "pagerank", 100, workers=2,
                           should_stop=lambda: True)
    assert result["iterations"] == 0
    with pytest.raises(ValueError):
        run_multicore(g, "pagerank", 100, workers=2, scheduling="random")
    with pytest.raises(ValueError):
        run_multicore(g, "pagerank", 100, workers=0)
    with pytest.raises(ValueError):
        run_multicore(g, "triangles", 100, workers=2)


def test_static_assignment_is_fixed():
    g = generate_graph(1_000, 4)
    result = run_multicore(g, "degree", 100, workers=2, scheduling="static")
    owners = {t["task_id"]: t["worker_id"] for t in result["tasks"]}
    # each worker gets its own half of the tasks
    assert len({owners[i] for i in range(5)}) == 1
    assert len({owners[i] for i in range(5, 10)}) == 1
    assert owners[0] != owners[5]

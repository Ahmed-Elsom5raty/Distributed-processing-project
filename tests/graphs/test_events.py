import threading
import time

import numpy as np
import pytest

from graph.data import generate_graph, pick_sources
from graph.multicore import run_multicore
from graph.sequential import run_sequential


def test_on_task_is_live_bfs():
    g = generate_graph(100_000, 5)
    calls = []
    result = run_sequential(g, "bfs", 1, sources=pick_sources(g, 20),
                            on_task=lambda record: calls.append(time.time()))
    assert len(calls) == len(result["tasks"])
    assert calls[0] < max(t["end"] for t in result["tasks"])


def test_on_task_is_live_degree():
    g = generate_graph(300_000, 5)
    calls = []
    result = run_sequential(g, "degree", 3_000,
                            on_task=lambda record: calls.append(record),
                            should_stop=lambda: len(calls) >= 1)
    # the first task is reported before the algorithm's next stop check
    assert result["stopped"] is True
    assert len(calls) == 1
    assert result["tasks"] == calls


def test_on_task_is_live_multicore():
    g = generate_graph(100_000, 5)
    calls = []
    result = run_multicore(g, "pagerank", 5_000, workers=2, max_iter=2,
                           on_task=lambda record: calls.append(time.time()))
    assert len(calls) == len(result["tasks"])
    assert calls[0] < max(t["end"] for t in result["tasks"])


def test_stop_after_k_tasks_multicore():
    g = generate_graph(100_000, 5)
    count = {"done": 0}

    def on_task(record):
        if record["status"] == "done":
            count["done"] += 1

    def should_stop():
        return count["done"] >= 3

    start = time.time()
    result = run_multicore(g, "pagerank", 1_000, workers=2,
                           should_stop=should_stop, on_task=on_task,
                           tol=0, max_iter=20)
    elapsed = time.time() - start
    assert result["stopped"] is True
    assert result["iterations"] == 0
    assert count["done"] >= 3
    assert elapsed < 15


pytest.importorskip("distributed")
from common.control import RunController  # noqa: E402
from graph.distributed import run_distributed  # noqa: E402


def test_fault_tolerance_controller():
    g = generate_graph(100_000, 5)
    seq = run_sequential(g, "pagerank", 5_000, tol=0, max_iter=20)
    ctrl = RunController()
    events, first_task = [], threading.Event()

    def trigger():
        first_task.wait(30)
        time.sleep(0.05)
        ctrl.kill_worker(timeout=30)

    thread = threading.Thread(target=trigger, daemon=True)
    thread.start()
    result = run_distributed(g, "pagerank", 5_000, workers=3,
                             scheduling="dynamic", tol=0, max_iter=20,
                             controller=ctrl,
                             on_task=lambda record: first_task.set(),
                             on_event=events.append)
    thread.join(timeout=5)
    names = [e["event"] for e in events]
    assert "worker_killed" in names
    assert "task_rescheduled" in names
    assert any(t["status"] == "failed" for t in result["tasks"])
    assert result["alive_workers"] == 2
    assert result["iterations"] == seq["iterations"]
    assert np.array_equal(result["ranks"], seq["ranks"])

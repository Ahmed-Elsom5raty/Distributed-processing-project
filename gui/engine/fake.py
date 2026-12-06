"""Fake runner used by ``--demo`` and by the GUI tests.

It has the same live-callback contract as the real engine (on_task,
on_progress, on_event, should_stop) and supports a kill request, but it never
imports ``kmeans`` or ``graph``.
"""
import math
import threading
import time

import numpy as np

from . import registry


class FakeController:
    """Minimal stand-in for common.control.RunController (no Dask import)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._kill = threading.Event()
        self._active = False

    def register(self, killer=None):
        with self._lock:
            self._active = True
            self._kill.clear()

    def unregister(self):
        with self._lock:
            self._active = False
            self._kill.clear()

    def kill_worker(self, timeout=10.0):
        with self._lock:
            if not self._active:
                return False
            self._kill.set()
            return True

    def poll(self):
        with self._lock:
            if self._kill.is_set():
                self._kill.clear()
                return True
        return False


def _sleep(seconds):
    time.sleep(max(0.0005, seconds))


def run_fake(config, callbacks, should_stop, controller=None):
    problem = config["problem"]
    mode = config["mode"]
    ex = config["execution"]
    ds = config["dataset"]
    algorithm = config["graph"]["algorithm"] if problem == "graph" else ""
    parallel = mode != "sequential"
    workers = int(ex.get("workers", 1)) if parallel else 1
    chunk = max(1, int(ex["chunk_size"]))
    if problem == "graph" and algorithm == "bfs":
        total = max(1, math.ceil(int(config["graph"]["sources"]) / chunk))
    else:
        total = max(1, math.ceil(int(ds.get("n", 10_000)) / chunk))
    total = min(total, 160)
    iterations = 3 if (problem == "kmeans" or algorithm == "pagerank") else 1
    per_task = min(0.03, max(0.002, 0.6 / max(1, total * iterations)))

    tasks, events = [], []
    completed = 0
    failed = 0
    stopped = False
    killed = False
    kill_time = ex.get("kill_after")
    started = time.time()
    rng = np.random.default_rng(int(ex.get("seed", 42)))
    if controller is not None:
        controller.register(lambda: True)

    def emit(event):
        event = {"time": time.time(), **event}
        events.append(event)
        callbacks.on_event(event)

    def pick_worker(task_id):
        if not parallel:
            return 1000
        if ex.get("scheduling") == "static":
            return 1000 + (task_id * workers // max(1, total)) % workers
        return 1000 + int(rng.integers(0, workers))

    def do_kill(iteration, task_id):
        nonlocal killed, failed, completed
        killed = True
        victim = 1000 + (workers - 1 if parallel else 0)
        now = time.time()
        emit({"event": "worker_killed", "worker": victim, "pid": victim,
              "running_tasks": 1})
        record = {"task_id": task_id, "worker_id": victim, "start": now,
                  "end": now, "status": "failed", "iteration": iteration}
        tasks.append(record)
        failed += 1
        callbacks.on_task(record)
        emit({"event": "failure_detected", "worker": victim,
              "alive": max(0, workers - 1)})
        new_worker = 1000 + ((victim - 1000 + 1) % max(1, workers))
        done = {"task_id": task_id, "worker_id": new_worker, "start": now,
                "end": time.time(), "status": "done", "iteration": iteration}
        tasks.append(done)
        completed += 1
        callbacks.on_task(done)
        emit({"event": "task_rescheduled", "task_id": task_id,
              "iteration": iteration, "new_worker": new_worker})

    it = 0
    for it in range(1, iterations + 1):
        if should_stop():
            it -= 1
            stopped = True
            break
        for t in range(total):
            if should_stop():
                stopped = True
                break
            if controller is not None and controller.poll() and not killed:
                do_kill(it, t)
            if (kill_time and not killed
                    and time.time() - started >= float(kill_time)):
                do_kill(it, t)
            worker = pick_worker(t)
            begin = time.time()
            _sleep(per_task * (0.5 + float(rng.random())))
            end = time.time()
            record = {"task_id": t, "worker_id": worker, "start": begin,
                      "end": end, "status": "done", "iteration": it}
            tasks.append(record)
            completed += 1
            callbacks.on_task(record)
        if stopped:
            break
        if problem == "kmeans":
            callbacks.on_progress({"iteration": it, "shift": 0.01,
                                   "sse": 1000.0 / it, "max_iter":
                                   int(config["kmeans"]["max_iter"])})
        else:
            callbacks.on_progress({"iteration": it, "delta": 0.01,
                                   "max_iter": int(config["graph"].get(
                                       "max_iter", 1))})

    if controller is not None:
        controller.unregister()
    if stopped:
        emit({"event": "stopped"})

    result = {
        "tasks": tasks,
        "events": events,
        "iterations": max(0, it if not stopped else it),
        "converged": bool(not stopped and not killed),
        "stopped": stopped,
        "setup_time": 0.01 if parallel else 0.0,
        "workers": workers,
        "scheduling": (ex.get("scheduling") if parallel else "sequential"),
    }
    if problem == "kmeans":
        k = int(config["kmeans"]["k"])
        dim = int(ds.get("dim", 2))
        result["centers"] = np.round(rng.normal(size=(k, dim)), 3)
        result["sse"] = float(1000.0 / max(1, result["iterations"]))
    else:
        n = int(ds.get("n", 100))
        result["algorithm"] = algorithm
        if algorithm == "bfs":
            result["summary"] = np.ones((int(config["graph"]["sources"]), 3),
                                        dtype=np.int64)
        elif algorithm == "degree":
            result["degree"] = rng.integers(0, 20, size=n)
            result["centrality"] = result["degree"] / max(1, n - 1)
        else:
            ranks = rng.random(n)
            result["ranks"] = ranks / ranks.sum()
    return result

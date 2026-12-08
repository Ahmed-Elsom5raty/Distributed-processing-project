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
                                   "sse": 1000.0 / it,
                                   "max_iter": iterations})
        else:
            callbacks.on_progress({"iteration": it, "delta": 0.01,
                                   "max_iter": iterations})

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
        n = int(ds.get("n", 400))
        centers = np.round(rng.uniform(-8, 8, size=(k, dim)), 3)
        result["centers"] = centers
        result["sse"] = float(1000.0 / max(1, result["iterations"]))
        m = min(n, 600)
        labels = rng.integers(0, k, size=m)
        sample_X = centers[labels] + rng.normal(scale=0.9, size=(m, dim))
        if dim == 1:
            sample_2d = np.column_stack([sample_X[:, 0], np.zeros(m)])
            centers_2d = np.column_stack([centers[:, 0], np.zeros(k)])
        else:
            sample_2d = sample_X[:, :2]
            centers_2d = centers[:, :2]
        counts = np.bincount(labels, minlength=k)
        if n > m:
            counts = np.round(counts * (n / m)).astype(np.int64)
        result["preview"] = {
            "problem": "kmeans",
            "n": n,
            "dim": dim,
            "k": k,
            "sample_X": sample_2d,
            "sample_labels": labels,
            "centers_2d": centers_2d,
            "centers": centers,
            "cluster_counts": counts,
            "projected": dim > 2,
            "sampled": n > m,
            "final_shift": 0.01,
            "history": [],
        }
    else:
        n = int(ds.get("n", 100))
        avg_deg = float(ds.get("avg_degree", 5.0))
        result["algorithm"] = algorithm
        result["edges"] = int(n * avg_deg)
        if algorithm == "bfs":
            sources_n = int(config["graph"]["sources"])
            reached = rng.integers(max(1, int(n * 0.5)), n + 1, size=sources_n)
            max_d = rng.integers(3, 12, size=sources_n)
            avg_d = rng.uniform(1.5, 4.5, size=sources_n)
            sum_d = np.round(reached * avg_d).astype(np.int64)
            summary = np.column_stack([reached, sum_d, max_d]).astype(np.int64)
            result["summary"] = summary
            result["preview"] = {
                "problem": "graph",
                "algorithm": "bfs",
                "n": n,
                "edges": result["edges"],
                "avg_degree": avg_deg,
                "summary": summary,
                "sources_count": sources_n,
                "history": [],
            }
        elif algorithm == "degree":
            deg = rng.integers(0, max(2, int(avg_deg * 4)), size=n)
            cent = deg / max(1, n - 1)
            result["degree"] = deg
            result["centrality"] = cent
            result["preview"] = {
                "problem": "graph",
                "algorithm": "degree",
                "n": n,
                "edges": result["edges"],
                "avg_degree": avg_deg,
                "degree": deg,
                "centrality": cent,
                "history": [],
            }
        else:
            ranks = rng.random(n)
            ranks = ranks / ranks.sum()
            result["ranks"] = ranks
            result["delta"] = 0.01
            result["preview"] = {
                "problem": "graph",
                "algorithm": "pagerank",
                "n": n,
                "edges": result["edges"],
                "avg_degree": avg_deg,
                "ranks": ranks,
                "delta": 0.01,
                "damping": float(config["graph"]["damping"]),
                "history": [],
            }
    return result

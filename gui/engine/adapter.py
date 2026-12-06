"""Run experiments: dataset preparation, repetitions, metrics and results."""
import time
import uuid
from datetime import datetime

import numpy as np

from . import registry

_DATA_CACHE = {}


class _NoopMonitor:
    def start(self):
        pass

    def stop(self):
        pass

    def snapshot(self):
        return {}


class NullCallbacks:
    def on_task(self, record):
        pass

    def on_progress(self, *args):
        pass

    def on_event(self, event):
        pass

    def on_repeat(self, index, total):
        pass

    def should_stop(self):
        return False


def _get_dataset(config):
    key = registry.dataset_key(config)
    if key not in _DATA_CACHE:
        _DATA_CACHE.clear()
        _DATA_CACHE[key] = registry.build_dataset(config)
    return _DATA_CACHE[key]


def clear_cache():
    _DATA_CACHE.clear()


def _task_metrics(tasks, workers, avg_time):
    durations = [max(0.0, t["end"] - t["start"]) for t in tasks]
    compute = float(sum(durations))
    avg_task = compute / len(durations) if durations else 0.0
    utilization = (compute / (workers * avg_time) * 100.0
                   if workers > 0 and avg_time > 0 else 0.0)
    overhead = max(0.0, avg_time - compute / workers) if workers else avg_time
    failed = sum(1 for t in tasks if t.get("status") == "failed")
    return {
        "tasks": len(tasks),
        "compute_time": compute,
        "avg_task_time": avg_task,
        "utilization": utilization,
        "overhead": overhead,
        "failed_tasks": failed,
    }


def _arrays(problem, result):
    if problem == "kmeans":
        return {"centers": np.asarray(result["centers"])}
    algorithm = result.get("algorithm")
    out = {}
    if algorithm == "bfs":
        out["summary"] = np.asarray(result.get("summary", []))
    elif algorithm == "degree":
        out["degree"] = np.asarray(result.get("degree", []))
        out["centrality"] = np.asarray(result.get("centrality", []))
    elif algorithm == "pagerank":
        out["ranks"] = np.asarray(result.get("ranks", []))
    return out


def run_experiment(config, callbacks=None, controller=None, client=None):
    """Run one experiment (all repetitions) and return a payload.

    ``callbacks`` must provide on_task / on_progress / on_event / on_repeat /
    should_stop.  The result is a dict with the history record, the final
    result arrays, the task log and the event log.
    """
    callbacks = callbacks or NullCallbacks()
    fake = bool(config.get("fake"))
    data = None if fake else _get_dataset(config)
    problem = config["problem"]
    ex = config["execution"]
    repeats = max(1, int(ex.get("repeats", 3)))
    workers = int(ex.get("workers", 1)) if config["mode"] != "sequential" else 1

    times, setups = [], []
    last = None
    stopped_early = False
    if fake:
        monitor = _NoopMonitor()
    else:
        from kmeans.monitor import Monitor
        monitor = Monitor(interval=0.05)
    monitor.start()
    try:
        for index in range(repeats):
            if callbacks.should_stop():
                stopped_early = True
                break
            callbacks.on_repeat(index, repeats)
            start = time.perf_counter()
            if fake:
                from .fake import run_fake
                last = run_fake(config, callbacks, callbacks.should_stop,
                                controller=controller)
            else:
                last = registry.run_once(config, data, callbacks,
                                         callbacks.should_stop,
                                         controller=controller, client=client)
            wall = time.perf_counter() - start
            setup = float(last.get("setup_time", 0.0) or 0.0)
            times.append(max(0.0, wall - setup))
            setups.append(setup)
    finally:
        monitor.stop()

    stats = monitor.snapshot()
    if last is None:
        record = _empty_record(config, stats, stopped_early)
        return {"record": record, "arrays": {}, "tasks": [], "events": [],
                "config": registry.clone(config)}

    tasks = list(last.get("tasks", []))
    events = list(last.get("events", []))
    avg_time = sum(times) / len(times) if times else 0.0
    metrics = _task_metrics(tasks, workers, avg_time)
    arrays = _arrays(problem, last)

    ds = config["dataset"]
    if fake:
        n = int(ds.get("n", 0))
        edges = None
        k = int(config["kmeans"]["k"]) if problem == "kmeans" else None
        quality = (float(last.get("sse", 0.0))
                   if problem == "kmeans" else None)
        algorithm = config["graph"]["algorithm"] if problem == "graph" else ""
    elif problem == "kmeans":
        n = int(data["X"].shape[0])
        edges = None
        k = int(config["kmeans"]["k"])
        quality = float(last.get("sse", 0.0))
        algorithm = ""
    else:
        g = data["graph"]
        n, edges = int(g.n), int(g.edges)
        k = None
        quality = None
        algorithm = config["graph"]["algorithm"]

    record = {
        "id": uuid.uuid4().hex[:12],
        "time": datetime.now().isoformat(timespec="seconds"),
        "problem": problem,
        "algorithm": algorithm,
        "mode": config["mode"],
        "scheduling": (last.get("scheduling", ex.get("scheduling", "-"))
                       if config["mode"] != "sequential" else "sequential"),
        "load_balance": bool(ex.get("balance")),
        "workers": int(last.get("workers", workers)),
        "chunk_size": int(ex["chunk_size"]),
        "n": n,
        "edges": edges,
        "dim": int(ds.get("dim", 0)) if problem == "kmeans" else None,
        "k": k,
        "true_k": int(ds.get("true_k", 0)) if problem == "kmeans" else None,
        "avg_degree": (float(ds.get("avg_degree", 0))
                       if problem == "graph" else None),
        "kind": ds.get("kind") if problem == "graph" else None,
        "sources": (int(config["graph"]["sources"])
                    if fake and problem == "graph" and algorithm == "bfs"
                    else int(len(data["sources"]))
                    if problem == "graph" and algorithm == "bfs" else None),
        "damping": (float(config["graph"]["damping"])
                    if algorithm == "pagerank" else None),
        "max_iter": (int(config["kmeans"]["max_iter"]) if problem == "kmeans"
                     else int(config["graph"].get("max_iter", 0))
                     if algorithm == "pagerank" else None),
        "tol": (float(config["kmeans"]["tol"]) if problem == "kmeans"
                else float(config["graph"].get("tol", 0))
                if algorithm == "pagerank" else None),
        "repeats": len(times),
        "seed": int(ex.get("seed", 42)),
        "avg_time": avg_time,
        "min_time": min(times) if times else 0.0,
        "max_time": max(times) if times else 0.0,
        "setup_time": sum(setups) / len(setups) if setups else 0.0,
        "iterations": int(last.get("iterations", 0)),
        "converged": bool(last.get("converged", False)),
        "stopped": bool(last.get("stopped", False) or stopped_early),
        "quality": quality,
        "peak_ram_mb": float(stats.get("peak_ram_mb", 0.0)),
        "speedup": None,
        "efficiency": None,
        "correct": None,
        "max_diff": None,
        "study": config.get("study", ""),
        "config": registry.clone(config),
        **metrics,
    }
    return {"record": record, "arrays": arrays, "tasks": tasks,
            "events": events, "config": registry.clone(config)}


def _empty_record(config, stats, stopped):
    ds = config["dataset"]
    problem = config["problem"]
    return {
        "id": uuid.uuid4().hex[:12],
        "time": datetime.now().isoformat(timespec="seconds"),
        "problem": problem,
        "algorithm": (config["graph"]["algorithm"]
                      if problem == "graph" else ""),
        "mode": config["mode"],
        "scheduling": config["execution"].get("scheduling", "-"),
        "load_balance": bool(config["execution"].get("balance")),
        "workers": int(config["execution"].get("workers", 1)),
        "chunk_size": int(config["execution"]["chunk_size"]),
        "n": int(ds.get("n", 0)),
        "edges": None,
        "dim": int(ds.get("dim", 0)) if problem == "kmeans" else None,
        "k": int(config["kmeans"]["k"]) if problem == "kmeans" else None,
        "true_k": int(ds.get("true_k", 0)) if problem == "kmeans" else None,
        "avg_degree": (float(ds.get("avg_degree", 0))
                       if problem == "graph" else None),
        "kind": ds.get("kind") if problem == "graph" else None,
        "sources": None,
        "damping": None,
        "max_iter": None,
        "tol": None,
        "repeats": 0,
        "seed": int(config["execution"].get("seed", 42)),
        "avg_time": 0.0,
        "min_time": 0.0,
        "max_time": 0.0,
        "setup_time": 0.0,
        "iterations": 0,
        "converged": False,
        "stopped": bool(stopped),
        "quality": None,
        "peak_ram_mb": float(stats.get("peak_ram_mb", 0.0)),
        "speedup": None,
        "efficiency": None,
        "correct": None,
        "max_diff": None,
        "study": config.get("study", ""),
        "tasks": 0,
        "compute_time": 0.0,
        "avg_task_time": 0.0,
        "utilization": 0.0,
        "overhead": 0.0,
        "failed_tasks": 0,
        "config": registry.clone(config),
    }

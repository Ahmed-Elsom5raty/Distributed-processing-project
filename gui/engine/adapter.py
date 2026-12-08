"""Run experiments: dataset preparation, repetitions, metrics and results."""
import math
import threading
import time
import uuid
from datetime import datetime

import numpy as np
import psutil

from . import registry

_DATA_CACHE = {}
_MAX_SCATTER_POINTS = 3000


class _SampleMonitor:
    """Lightweight psutil sampler used in fake/--demo mode without kmeans."""

    def __init__(self, interval=0.25, on_sample=None):
        self.interval = interval
        self.on_sample = on_sample
        self.samples = []
        self._stop = threading.Event()
        self._thread = None
        self._start = None

    def _ram_mb(self):
        me = psutil.Process()
        total = 0
        for proc in [me] + me.children(recursive=True):
            try:
                total += proc.memory_info().rss
            except psutil.NoSuchProcess:
                pass
        return total / 1024 ** 2

    def _sample(self):
        sample = {"time": time.time() - (self._start or time.time()),
                  "cpu_percent": psutil.cpu_percent(),
                  "ram_mb": self._ram_mb()}
        self.samples.append(sample)
        if self.on_sample is not None:
            try:
                self.on_sample(sample)
            except Exception:
                pass

    def _loop(self):
        while not self._stop.wait(self.interval):
            self._sample()

    def start(self):
        self._start = time.time()
        psutil.cpu_percent()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._sample()

    def snapshot(self):
        return {
            "peak_ram_mb": max((s["ram_mb"] for s in self.samples), default=0.0),
        }


class NullCallbacks:
    def on_task(self, record):
        pass

    def on_progress(self, *args):
        pass

    def on_event(self, event):
        pass

    def on_repeat(self, index, total):
        pass

    def on_sample(self, sample):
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


def _parse_progress(args):
    if len(args) == 1 and isinstance(args[0], dict):
        return dict(args[0])
    if len(args) == 3:
        return {"iteration": args[0], "shift": args[1], "sse": args[2]}
    if len(args) == 2:
        return {"iteration": args[0], "delta": args[1]}
    return {"iteration": args[0] if args else 0}


def _nearest_labels(X, centers):
    if len(X) == 0 or len(centers) == 0:
        return np.zeros(len(X), dtype=np.int64)
    c2 = (centers ** 2).sum(1)
    labels = np.empty(len(X), dtype=np.int64)
    step = 50_000
    for start in range(0, len(X), step):
        chunk = X[start:start + step]
        d = (chunk ** 2).sum(1)[:, None] - 2.0 * (chunk @ centers.T) + c2
        labels[start:start + step] = d.argmin(1)
    return labels


def _project_2d(sample_X, centers):
    dim = sample_X.shape[1]
    if dim == 1:
        sx = np.column_stack([sample_X[:, 0], np.zeros(len(sample_X))])
        cx = np.column_stack([centers[:, 0], np.zeros(len(centers))])
        return sx, cx, False
    if dim == 2:
        return sample_X, centers, False
    mu = sample_X.mean(axis=0)
    centered = sample_X - mu
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    basis = vt[:2].T
    return centered @ basis, (centers - mu) @ basis, True


def _kmeans_preview(X, centers, progress_history, seed=42):
    centers = np.asarray(centers)
    n = int(len(X))
    k = int(len(centers))
    all_labels = _nearest_labels(X, centers)
    counts = np.bincount(all_labels, minlength=k)
    if n > _MAX_SCATTER_POINTS:
        rng = np.random.default_rng(int(seed))
        idx = rng.choice(n, size=_MAX_SCATTER_POINTS, replace=False)
        sample_X = X[idx]
        sample_labels = all_labels[idx]
    else:
        sample_X = X
        sample_labels = all_labels
    sample_2d, centers_2d, projected = _project_2d(sample_X, centers)
    return {
        "problem": "kmeans",
        "n": n,
        "dim": int(X.shape[1]),
        "k": k,
        "sample_X": sample_2d,
        "sample_labels": sample_labels,
        "centers_2d": centers_2d,
        "centers": centers,
        "cluster_counts": counts,
        "projected": projected,
        "sampled": n > _MAX_SCATTER_POINTS,
        "final_shift": (progress_history[-1].get("shift")
                        if progress_history else None),
        "history": list(progress_history),
    }


def _graph_preview(algorithm, g, last, config, progress_history):
    preview = {
        "problem": "graph",
        "algorithm": algorithm,
        "n": int(g.n),
        "edges": int(g.edges),
        "avg_degree": float(g.edges / g.n) if g.n else 0.0,
        "history": list(progress_history),
    }
    if algorithm == "bfs":
        summary = np.asarray(last.get("summary", []))
        preview["summary"] = summary
        preview["sources_count"] = int(len(summary))
    elif algorithm == "pagerank":
        preview["ranks"] = np.asarray(last.get("ranks", []))
        preview["delta"] = last.get("delta")
        preview["damping"] = float(config["graph"]["damping"])
    elif algorithm == "degree":
        preview["degree"] = np.asarray(last.get("degree", []))
        preview["centrality"] = np.asarray(last.get("centrality", []))
    return preview


def _actual_total_tasks(config, data):
    chunk = max(1, int(config["execution"]["chunk_size"]))
    if config["problem"] == "kmeans":
        return max(1, math.ceil(len(data["X"]) / chunk))
    if config["graph"]["algorithm"] == "bfs":
        return max(1, math.ceil(len(data["sources"]) / chunk))
    return max(1, math.ceil(int(data["graph"].n) / chunk))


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

    progress_history = []

    class _TrackingCallbacks:
        def on_task(self, record):
            callbacks.on_task(record)

        def on_progress(self, *args):
            info = _parse_progress(args)
            if "iteration" in info and info["iteration"] > 0:
                progress_history.append(info)
            callbacks.on_progress(*args)

        def on_event(self, event):
            callbacks.on_event(event)

        def on_repeat(self, index, total):
            callbacks.on_repeat(index, total)

        def should_stop(self):
            return callbacks.should_stop()

    tracked = _TrackingCallbacks()
    on_sample = getattr(callbacks, "on_sample", None)

    times, setups = [], []
    last = None
    stopped_early = False
    if fake:
        monitor = _SampleMonitor(interval=0.25, on_sample=on_sample)
    else:
        from kmeans.monitor import Monitor
        monitor = Monitor(interval=0.25, on_sample=on_sample)
    monitor.start()
    try:
        if not fake and data is not None:
            callbacks.on_progress({
                "iteration": 0,
                "total_tasks": _actual_total_tasks(config, data),
            })
        for index in range(repeats):
            if callbacks.should_stop():
                stopped_early = True
                break
            progress_history.clear()
            callbacks.on_repeat(index, repeats)
            start = time.perf_counter()
            if fake:
                from .fake import run_fake
                last = run_fake(config, tracked, callbacks.should_stop,
                                controller=controller)
            else:
                last = registry.run_once(config, data, tracked,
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
                "preview": None, "config": registry.clone(config)}

    tasks = list(last.get("tasks", []))
    events = list(last.get("events", []))
    avg_time = sum(times) / len(times) if times else 0.0
    metrics = _task_metrics(tasks, workers, avg_time)
    arrays = _arrays(problem, last)

    ds = config["dataset"]
    if fake:
        n = int(ds.get("n", 0))
        edges = last.get("edges")
        k = int(config["kmeans"]["k"]) if problem == "kmeans" else None
        quality = (float(last.get("sse", 0.0))
                   if problem == "kmeans" else None)
        algorithm = config["graph"]["algorithm"] if problem == "graph" else ""
        preview = last.get("preview")
        if preview is not None:
            preview["history"] = list(progress_history)
    elif problem == "kmeans":
        n = int(data["X"].shape[0])
        edges = None
        k = int(config["kmeans"]["k"])
        quality = float(last.get("sse", 0.0))
        algorithm = ""
        preview = _kmeans_preview(
            data["X"], last["centers"], progress_history,
            seed=int(ex.get("seed", 42)))
    else:
        g = data["graph"]
        n, edges = int(g.n), int(g.edges)
        k = None
        quality = None
        algorithm = config["graph"]["algorithm"]
        preview = _graph_preview(algorithm, g, last, config, progress_history)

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
            "events": events, "preview": preview,
            "config": registry.clone(config)}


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

"""Experiment history: JSON persistence, result arrays, derived metrics, CSV."""
import csv
import json
import os
import tempfile
from pathlib import Path

import numpy as np

HISTORY_COLUMNS = [
    ("id", "ID"), ("time", "Time"), ("problem", "Problem"),
    ("algorithm", "Algorithm"), ("mode", "Mode"), ("scheduling", "Scheduling"),
    ("load_balance", "Balance"), ("workers", "Workers"),
    ("chunk_size", "Chunk"), ("n", "N"), ("edges", "Edges"), ("k", "K"),
    ("repeats", "Reps"), ("avg_time", "Avg time (s)"),
    ("min_time", "Min time (s)"), ("max_time", "Max time (s)"),
    ("setup_time", "Setup (s)"), ("speedup", "Speedup"),
    ("efficiency", "Efficiency"), ("tasks", "Tasks"),
    ("avg_task_time", "Avg task (s)"), ("utilization", "Utilization %"),
    ("overhead", "Overhead (s)"), ("iterations", "Iterations"),
    ("converged", "Converged"), ("quality", "Quality (SSE)"),
    ("peak_ram_mb", "Peak RAM (MB)"), ("failed_tasks", "Failed tasks"),
    ("correct", "Correct vs seq"),
]


def project_root():
    return Path(__file__).resolve().parents[1]


def _result_key(record):
    cfg = record.get("config") or {}
    ds = cfg.get("dataset", {})
    km = cfg.get("kmeans", {})
    gr = cfg.get("graph", {})
    ex = cfg.get("execution", {})
    return (
        record.get("problem"),
        ds.get("source"), ds.get("path"), ds.get("n"), ds.get("dim"),
        ds.get("true_k"), ds.get("avg_degree"), ds.get("kind"),
        ds.get("seed"),
        km.get("k"), km.get("max_iter"), km.get("tol"),
        gr.get("algorithm"), gr.get("sources"), gr.get("damping"),
        gr.get("max_iter"), gr.get("tol"),
        ex.get("chunk_size"), ex.get("seed"),
    )


result_key = _result_key


def config_key(config):
    return _result_key({"config": config, "problem": config.get("problem")})


def derive(record, reference=None, tasks=None):
    """Compute speedup, efficiency, utilization, overhead and task time."""
    workers = max(1, int(record.get("workers") or 1))
    avg_time = float(record.get("avg_time") or 0.0)
    if tasks is not None:
        durations = [max(0.0, t["end"] - t["start"]) for t in tasks]
        compute = float(sum(durations))
        avg_task = compute / len(durations) if durations else 0.0
    else:
        compute = float(record.get("compute_time") or 0.0)
        avg_task = float(record.get("avg_task_time") or 0.0)
    record["compute_time"] = compute
    record["avg_task_time"] = avg_task
    record["utilization"] = (compute / (workers * avg_time) * 100.0
                             if avg_time > 0 else 0.0)
    record["overhead"] = max(0.0, avg_time - compute / workers)
    speedup = None
    efficiency = None
    if reference is not None:
        ref_time = float(reference.get("avg_time") or 0.0)
        if ref_time > 0 and avg_time > 0:
            speedup = ref_time / avg_time
            efficiency = speedup / workers
    record["speedup"] = speedup
    record["efficiency"] = efficiency
    return record


def check_correctness(record, reference, arrays, ref_arrays):
    """Section 8 rules. Returns (label, max_diff)."""
    if reference is None or not arrays or not ref_arrays:
        return "no reference", None
    problem = record.get("problem")
    if problem == "kmeans":
        a, b = arrays.get("centers"), ref_arrays.get("centers")
        if a is None or b is None or a.shape != b.shape:
            return "differs", None
        same = (np.array_equal(a, b)
                and record.get("iterations") == reference.get("iterations"))
        diff = float(np.abs(a - b).max()) if a.size else 0.0
        return ("identical" if same else "differs"), diff
    algorithm = record.get("algorithm")
    key = {"bfs": "summary", "degree": "degree",
           "pagerank": "ranks"}.get(algorithm)
    if key is None:
        return "no reference", None
    a, b = arrays.get(key), ref_arrays.get(key)
    if a is None or b is None or a.shape != b.shape:
        return "differs", None
    if algorithm == "pagerank":
        diff = float(np.abs(a - b).max()) if a.size else 0.0
        return ("within tolerance" if np.allclose(a, b, atol=1e-6)
                else "differs"), diff
    return ("identical" if np.array_equal(a, b) else "differs"), 0.0


def correctness_text(record):
    label = record.get("correct") or "no reference"
    if label == "identical":
        return "\u2713 identical to sequential"
    if label == "within tolerance":
        return "\u2713 within 1e-6 of sequential"
    if label == "differs":
        return "\u2717 differs from sequential"
    return "no sequential reference yet"


class ExperimentStore:
    def __init__(self, base_dir=None):
        self.base = Path(base_dir) if base_dir else project_root() / "results"
        self.runs = self.base / "runs"
        self.path = self.base / "history.json"
        self.records = []
        self.runs.mkdir(parents=True, exist_ok=True)
        self.load()

    def load(self):
        if self.path.exists():
            try:
                with open(self.path, "r", encoding="utf-8") as handle:
                    self.records = json.load(handle)
            except (json.JSONDecodeError, OSError):
                self.records = []
        else:
            self.records = []
        self._recompute_missing()
        return self.records

    def save(self):
        self.base.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.base, suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(self.records, handle, indent=1)
            os.replace(tmp, self.path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)

    def all(self):
        return list(self.records)

    def get(self, run_id):
        for record in self.records:
            if record.get("id") == run_id:
                return record
        return None

    def add(self, payload):
        record = payload["record"]
        run_id = record["id"]
        arrays = payload.get("arrays") or {}
        if arrays:
            np.savez_compressed(self.runs / f"{run_id}.npz", **arrays)
        sidecar = {"tasks": payload.get("tasks", []),
                   "events": payload.get("events", [])}
        with open(self.runs / f"{run_id}.json", "w", encoding="utf-8") as handle:
            json.dump(sidecar, handle)
        self.records.append(record)
        self._recompute_missing()
        self.save()
        return record

    def delete(self, ids):
        ids = set(ids)
        self.records = [r for r in self.records if r.get("id") not in ids]
        for run_id in ids:
            for suffix in (".npz", ".json"):
                path = self.runs / f"{run_id}{suffix}"
                if path.exists():
                    path.unlink()
        self.save()

    def clear(self):
        self.records = []
        if self.path.exists():
            self.path.unlink()
        if self.runs.exists():
            for path in self.runs.iterdir():
                path.unlink()
        self.save()

    def arrays(self, run_id):
        path = self.runs / f"{run_id}.npz"
        if not path.exists():
            return {}
        with np.load(path) as data:
            return {key: data[key] for key in data.files}

    def sidecar(self, run_id):
        path = self.runs / f"{run_id}.json"
        if not path.exists():
            return {"tasks": [], "events": []}
        try:
            with open(path, "r", encoding="utf-8") as handle:
                return json.load(handle)
        except (json.JSONDecodeError, OSError):
            return {"tasks": [], "events": []}

    def tasks(self, run_id):
        return self.sidecar(run_id).get("tasks", [])

    def events(self, run_id):
        return self.sidecar(run_id).get("events", [])

    def find_reference(self, record, key=None):
        key = key or _result_key(record)
        for other in reversed(self.records):
            if other is record or other.get("id") == record.get("id"):
                continue
            if other.get("mode") != "sequential":
                continue
            if _result_key(other) == key:
                return other
        return None

    def enrich(self, record):
        reference = self.find_reference(record)
        derive(record, reference)
        arrays = self.arrays(record["id"])
        ref_arrays = self.arrays(reference["id"]) if reference else {}
        label, diff = check_correctness(record, reference, arrays, ref_arrays)
        record["correct"] = label
        record["max_diff"] = diff
        return record

    def _recompute_missing(self):
        for record in self.records:
            if record.get("speedup") is None or record.get("correct") is None:
                try:
                    self.enrich(record)
                except (OSError, KeyError):
                    continue

    def has_reference(self, config):
        probe = {"config": config, "problem": config["problem"]}
        key = _result_key(probe)
        return any(r.get("mode") == "sequential" and _result_key(r) == key
                   for r in self.records)

    def export_csv(self, path, records=None, task_record=None):
        records = self.records if records is None else records
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow([label for _, label in HISTORY_COLUMNS])
            for record in records:
                writer.writerow([_csv_value(record.get(key))
                                 for key, _ in HISTORY_COLUMNS])
        if task_record is not None:
            task_path = str(Path(path).with_name(
                Path(path).stem + "_tasks.csv"))
            with open(task_path, "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["task_id", "worker_id", "start", "end",
                                 "duration", "status", "iteration"])
                for task in self.tasks(task_record["id"]):
                    writer.writerow([task.get("task_id"),
                                     task.get("worker_id"), task.get("start"),
                                     task.get("end"),
                                     task.get("end", 0) - task.get("start", 0),
                                     task.get("status"),
                                     task.get("iteration")])
        return path


def _csv_value(value):
    if value is None:
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    return value

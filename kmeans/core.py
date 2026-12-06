import os
import time

import numpy as np

from common.events import stopped_event


def make_chunks(n, chunk_size):
    # split n rows into (start, end) ranges
    return [(s, min(s + chunk_size, n)) for s in range(0, n, chunk_size)]


def static_plan(n_tasks, workers):
    # task ids of each worker, fixed before execution (contiguous blocks)
    return [list(map(int, block))
            for block in np.array_split(np.arange(n_tasks), workers)]


def assign_chunk(X, centers):
    # squared distance from every point to every center
    d = (X**2).sum(1)[:, None] - 2 * X @ centers.T + (centers**2).sum(1)
    labels = d.argmin(1)
    k = len(centers)
    counts = np.bincount(labels, minlength=k)
    sums = np.stack([np.bincount(labels, weights=X[:, j], minlength=k)
                     for j in range(X.shape[1])], axis=1)
    sse = np.maximum(d[np.arange(len(X)), labels], 0).sum()
    return sums, counts, sse


def run_task(task_id, X_chunk, centers):
    # run one chunk and record who did it and when
    start = time.time()
    sums, counts, sse = assign_chunk(X_chunk, centers)
    record = {"task_id": task_id, "worker_id": os.getpid(),
              "start": start, "end": time.time(), "status": "done"}
    return sums, counts, sse, record


def combine(parts, old_centers):
    # merge chunk results into new centers
    sums = sum(p[0] for p in parts)
    counts = sum(p[1] for p in parts)
    sse = sum(p[2] for p in parts)
    new = old_centers.copy()  # empty cluster keeps its old center
    mask = counts > 0
    new[mask] = sums[mask] / counts[mask][:, None]
    return new, sse


def run_kmeans(X, init, chunk_size, map_fn, max_iter=100, tol=1e-6,
               on_progress=None, should_stop=None, on_task=None,
               on_event=None):
    centers = init.copy()
    chunks = make_chunks(len(X), chunk_size)
    tasks, events = [], []
    it, stopped, converged, last_sse = 0, False, False, 0.0
    for it in range(1, max_iter + 1):
        if should_stop and should_stop():
            it -= 1
            stopped = True
            break
        parts = [None] * len(chunks)

        def emit(task_id, part):
            parts[task_id] = part
            record = {**part[3], "iteration": it}
            tasks.append(record)
            if on_task:
                on_task(record)

        if map_fn(X, chunks, centers, emit, should_stop):
            it -= 1
            stopped = True
            break
        new, sse = combine(parts, centers)
        last_sse = sse
        shift = np.linalg.norm(new - centers)
        centers = new
        if on_progress:
            on_progress(it, shift, sse)
        if shift <= tol:
            converged = True
            break
    if stopped:
        stopped_event(events, on_event)
        final_sse, sse_time = last_sse, 0.0
    else:
        # final SSE pass: same chunks, same order, but not logged as tasks
        final_parts = [None] * len(chunks)
        sse_start = time.perf_counter()
        map_fn(X, chunks, centers,
               lambda task_id, part: final_parts.__setitem__(task_id, part),
               None, log=False)
        sse_time = time.perf_counter() - sse_start
        final_sse = sum(p[2] for p in final_parts)
    return {"centers": centers, "iterations": it, "sse": final_sse,
            "converged": converged, "stopped": stopped, "tasks": tasks,
            "sse_time": sse_time, "events": events}

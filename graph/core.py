import os
import time

import numpy as np

from common.events import stopped_event


def make_chunks(n, chunk_size):
    # split n items (nodes or BFS sources) into (start, end) ranges
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    return [(s, min(s + chunk_size, n)) for s in range(0, n, chunk_size)]


def balanced_chunks(graph, chunk_size):
    # same number of chunks as make_chunks, but every chunk holds about the
    # same number of in-edges (the PageRank cost) instead of the same nodes
    parts = len(make_chunks(graph.n, chunk_size))
    cum = np.cumsum(np.diff(graph.rindptr) + 1)  # 1 per node + 1 per edge
    cuts = np.searchsorted(cum, cum[-1] * np.arange(1, parts) / parts) + 1
    bounds = np.unique(np.concatenate(([0], cuts, [graph.n])))
    return [(int(s), int(e)) for s, e in zip(bounds[:-1], bounds[1:])]


def static_plan(n_tasks, workers):
    # task ids of each worker, fixed before execution (contiguous blocks)
    return [list(map(int, block))
            for block in np.array_split(np.arange(n_tasks), workers)]


def expand(indptr, indices, frontier):
    # all neighbours of the frontier nodes, in one array
    starts = indptr[frontier]
    counts = indptr[frontier + 1] - starts
    total = int(counts.sum())
    if total == 0:
        return indices[:0]
    first = np.cumsum(counts) - counts
    return indices[np.arange(total) + np.repeat(starts - first, counts)]


def bfs(graph, source):
    # level by level: level k+1 cannot start before level k is finished
    if not 0 <= source < graph.n:
        raise ValueError("source is not a node of the graph")
    dist = np.full(graph.n, -1, dtype=np.int32)
    dist[source] = 0
    frontier = np.array([source], dtype=np.int64)
    level = 0
    while len(frontier):
        level += 1
        found = expand(graph.indptr, graph.indices, frontier)
        found = np.unique(found[dist[found] < 0])
        dist[found] = level
        frontier = found
    return dist


def bfs_task(graph, start, end, payload):
    # BFS from sources[start:end]: (reached, sum of distances, farthest)
    sources, keep = payload
    summary = np.zeros((end - start, 3), dtype=np.int64)
    kept = []
    for j, source in enumerate(sources[start:end]):
        dist = bfs(graph, int(source))
        seen = dist >= 0
        summary[j] = (seen.sum(), dist[seen].sum(dtype=np.int64), dist.max())
        if keep:
            kept.append(dist)
    return summary, (np.array(kept) if keep else None)


def degree_task(graph, start, end, payload):
    # in-degree + out-degree of nodes start..end-1
    return (np.diff(graph.indptr[start:end + 1])
            + np.diff(graph.rindptr[start:end + 1]))


def pagerank_task(graph, start, end, share):
    # rank received by nodes start..end-1; share[u] = rank[u] / out_degree[u]
    ptr = graph.rindptr[start:end + 1]
    edges = graph.rindices[ptr[0]:ptr[-1]]
    owners = np.repeat(np.arange(end - start), np.diff(ptr))
    return np.bincount(owners, weights=share[edges], minlength=end - start)


TASKS = {"bfs": bfs_task, "degree": degree_task, "pagerank": pagerank_task}


def run_task(task_id, kind, graph, start, end, payload):
    # run one chunk and record who did it and when
    t0 = time.time()
    result = TASKS[kind](graph, start, end, payload)
    record = {"task_id": task_id, "worker_id": os.getpid(),
              "start": t0, "end": time.time(), "status": "done"}
    return result, record


def _emitter(chunks, tasks, on_task, iteration):
    # results indexed by task id, records delivered as soon as they finish
    parts = [None] * len(chunks)

    def emit(task_id, part):
        parts[task_id] = part
        record = {**part[1], "iteration": iteration}
        tasks.append(record)
        if on_task:
            on_task(record)

    return parts, emit


def run_bfs(graph, chunk_size, map_fn, sources=None, keep_distances=False,
            on_progress=None, should_stop=None, on_task=None,
            on_event=None):
    # chunk_size = number of sources per task
    sources = np.asarray(sources, dtype=np.int64)
    if sources.size == 0:
        raise ValueError("BFS needs at least one source")
    tasks, events = [], []
    summary, distances, it, stopped = np.zeros((0, 3), dtype=np.int64), None, 0, False
    if should_stop and should_stop():
        stopped = True
    else:
        chunks = make_chunks(len(sources), chunk_size)
        parts, emit = _emitter(chunks, tasks, on_task, 1)
        stopped = map_fn("bfs", graph, chunks, (sources, keep_distances),
                         emit, should_stop)
        if not stopped:
            out = [p[0] for p in parts]
            summary = np.concatenate([o[0] for o in out])
            if keep_distances:
                distances = np.concatenate([o[1] for o in out])
            it = 1
            if on_progress:
                on_progress(1, 0.0)
    if stopped:
        stopped_event(events, on_event)
    return {"algorithm": "bfs", "summary": summary, "distances": distances,
            "sources": sources, "iterations": it, "tasks": tasks,
            "converged": bool(it == 1 and not stopped), "stopped": stopped,
            "events": events}


def run_degree(graph, chunk_size, map_fn, balance=False,
               on_progress=None, should_stop=None, on_task=None,
               on_event=None):
    tasks, events = [], []
    degree, it, stopped = np.zeros(0, dtype=np.int64), 0, False
    if should_stop and should_stop():
        stopped = True
    else:
        chunks = (balanced_chunks(graph, chunk_size) if balance
                  else make_chunks(graph.n, chunk_size))
        parts, emit = _emitter(chunks, tasks, on_task, 1)
        stopped = map_fn("degree", graph, chunks, None, emit, should_stop)
        if not stopped:
            degree = np.concatenate([p[0] for p in parts])
            it = 1
            if on_progress:
                on_progress(1, 0.0)
    if stopped:
        stopped_event(events, on_event)
    # same definition as networkx: (in + out) / (n - 1)
    centrality = degree / (graph.n - 1) if graph.n > 1 else np.ones(len(degree))
    return {"algorithm": "degree", "degree": degree, "centrality": centrality,
            "iterations": it, "tasks": tasks,
            "converged": bool(it == 1 and not stopped), "stopped": stopped,
            "events": events}


def run_pagerank(graph, chunk_size, map_fn, damping=0.85, tol=1e-10,
                 max_iter=100, balance=False,
                 on_progress=None, should_stop=None, on_task=None,
                 on_event=None):
    n = graph.n
    chunks = (balanced_chunks(graph, chunk_size) if balance
              else make_chunks(n, chunk_size))
    out_deg = graph.out_deg
    dangling = out_deg == 0
    inv = np.zeros(n)
    inv[~dangling] = 1.0 / out_deg[~dangling]
    rank = np.full(n, 1.0 / n)
    tasks, events = [], []
    it, delta, stopped, converged = 0, float("inf"), False, False
    for it in range(1, max_iter + 1):
        if should_stop and should_stop():
            it -= 1
            stopped = True
            break
        # every iteration needs the full rank vector of the one before
        lost = rank[dangling].sum()  # rank of nodes without out-edges
        parts, emit = _emitter(chunks, tasks, on_task, it)
        if map_fn("pagerank", graph, chunks, rank * inv, emit, should_stop):
            it -= 1
            stopped = True
            break
        new = (1 - damping) / n + damping * (
            np.concatenate([p[0] for p in parts]) + lost / n)
        delta = float(np.abs(new - rank).sum())
        rank = new
        if on_progress:
            on_progress(it, delta)
        if delta <= tol:
            converged = True
            break
    if stopped:
        stopped_event(events, on_event)
    return {"algorithm": "pagerank", "ranks": rank, "iterations": it,
            "delta": delta, "tasks": tasks, "converged": converged,
            "stopped": stopped, "events": events}


ALGORITHMS = {"bfs": run_bfs, "degree": run_degree, "pagerank": run_pagerank}


def run_algorithm(algorithm, graph, chunk_size, map_fn, **kw):
    if algorithm not in ALGORITHMS:
        raise ValueError(f"unknown algorithm: {algorithm}")
    return ALGORITHMS[algorithm](graph, chunk_size, map_fn, **kw)

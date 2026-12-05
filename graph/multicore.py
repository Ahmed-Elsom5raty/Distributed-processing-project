"""Multiprocessing graph mapper backed by shared memory."""
import os
import queue
import time
from multiprocessing import Pool, shared_memory

import numpy as np

from .core import ALGORITHMS, run_algorithm, run_task, static_plan
from .data import Graph

_SHM = []
_G = None
_SHARE = None


def _attach(spec):
    shm = shared_memory.SharedMemory(name=spec[0])
    _SHM.append(shm)
    return np.ndarray(spec[1], dtype=np.dtype(spec[2]), buffer=shm.buf)


def _init_worker(n, specs, share_spec):
    """Attach each spawned worker to the one shared copy of the graph."""
    global _G, _SHARE
    _G = Graph(n, *[_attach(s) for s in specs])
    _SHARE = _attach(share_spec) if share_spec else None


def _worker_task(job):
    task_id, kind, start, end, payload = job
    if kind == "pagerank":
        payload = _SHARE  # ranks of this iteration, written by the main process
    return run_task(task_id, kind, _G, start, end, payload)


def _to_shared(array, blocks):
    array = np.ascontiguousarray(array)
    shm = shared_memory.SharedMemory(create=True, size=max(array.nbytes, 1))
    view = np.ndarray(array.shape, dtype=array.dtype, buffer=shm.buf)
    view[...] = array
    blocks.append((shm, view))
    return view, (shm.name, array.shape, array.dtype.str)


def run_multicore(graph, algorithm, chunk_size, workers=None,
                  scheduling="dynamic", **kw):
    if scheduling not in ("dynamic", "static"):
        raise ValueError("scheduling must be 'dynamic' or 'static'")
    workers = (os.cpu_count() or 1) if workers is None else workers
    if not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    if algorithm not in ALGORITHMS:
        raise ValueError(f"unknown algorithm: {algorithm}")

    setup_start = time.perf_counter()
    blocks = []  # (shared memory, numpy view) pairs
    pools = []
    try:
        specs = [_to_shared(a, blocks)[1] for a in
                 (graph.indptr, graph.indices, graph.rindptr, graph.rindices)]
        share, share_spec = None, None
        if algorithm == "pagerank":
            share, share_spec = _to_shared(np.zeros(graph.n), blocks)
        # static: one single-process pool per worker, so we choose who runs what
        # dynamic: one shared pool, a free worker takes the next task
        count, size = (workers, 1) if scheduling == "static" else (1, workers)
        for _ in range(count):
            pools.append(Pool(size, initializer=_init_worker,
                              initargs=(graph.n, specs, share_spec)))
        setup_time = time.perf_counter() - setup_start

        def map_fn(kind, _graph, chunks, payload, emit, should_stop):
            if kind == "pagerank":
                share[:] = payload  # one write, all workers read it
                payload = None
            jobs = [(i, kind, start, end, payload)
                    for i, (start, end) in enumerate(chunks)]
            if scheduling == "dynamic":
                for part in pools[0].imap_unordered(_worker_task, jobs,
                                                    chunksize=1):
                    emit(part[1]["task_id"], part)
                    if should_stop and should_stop():
                        for pool in pools:
                            pool.terminate()
                        return True
                return False
            # static: fixed contiguous assignment, drained in completion order
            completed = queue.Queue()
            for pool, ids in zip(pools, static_plan(len(jobs), workers)):
                for i in ids:
                    pool.apply_async(
                        _worker_task, (jobs[i],),
                        callback=lambda part: completed.put(("ok", part)),
                        error_callback=lambda exc: completed.put(("error", exc)))
            remaining = len(jobs)
            while remaining:
                status, value = completed.get()
                if status == "error":
                    raise value
                remaining -= 1
                emit(value[1]["task_id"], value)
                if should_stop and should_stop():
                    for pool in pools:
                        pool.terminate()
                    return True
            return False

        result = run_algorithm(algorithm, graph, chunk_size, map_fn, **kw)
        result.update(setup_time=setup_time, workers=workers,
                      scheduling=scheduling)
        return result
    finally:
        for pool in pools:
            pool.terminate()
        for pool in pools:
            pool.join()
        for shm, view in blocks:
            del view
            shm.close()
            shm.unlink()

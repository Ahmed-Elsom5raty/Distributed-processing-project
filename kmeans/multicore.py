"""Multiprocessing K-Means mapper backed by shared memory."""
import os
import time
from multiprocessing import Pool, shared_memory

import numpy as np

from .core import run_kmeans, run_task

_SHM = None
_X = None


def _init_worker(name, shape, dtype):
    """Attach each spawned worker to the one shared copy of X."""
    global _SHM, _X
    _SHM = shared_memory.SharedMemory(name=name)
    _X = np.ndarray(shape, dtype=np.dtype(dtype), buffer=_SHM.buf)


def _worker_task(job):
    task_id, start, end, centers = job
    return run_task(task_id, _X[start:end], centers)


def static_plan(n_tasks, workers):
    """Task ids of each worker, fixed before execution (contiguous blocks)."""
    return [list(map(int, block))
            for block in np.array_split(np.arange(n_tasks), workers)]


def run_multicore(X, init, chunk_size, workers=None, scheduling="dynamic", **kw):
    if scheduling not in ("dynamic", "static"):
        raise ValueError("scheduling must be 'dynamic' or 'static'")
    workers = os.cpu_count() or 1 if workers is None else workers
    if not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")

    source = np.ascontiguousarray(X)
    setup_start = time.perf_counter()
    shm = None
    shared = None
    pools = []
    try:
        shm = shared_memory.SharedMemory(create=True, size=max(source.nbytes, 1))
        shared = np.ndarray(source.shape, dtype=source.dtype, buffer=shm.buf)
        shared[...] = source
        # static: one single-process pool per worker, so we choose who runs what
        # dynamic: one shared pool, a free worker takes the next task
        count, size = (workers, 1) if scheduling == "static" else (1, workers)
        for _ in range(count):
            pools.append(Pool(size, initializer=_init_worker,
                              initargs=(shm.name, source.shape,
                                        source.dtype.str)))
        setup_time = time.perf_counter() - setup_start

        def map_fn(_unused_X, chunks, centers):
            jobs = [(i, start, end, centers)
                    for i, (start, end) in enumerate(chunks)]
            if scheduling == "dynamic":
                return pools[0].map(_worker_task, jobs, chunksize=1)
            pending = [(ids, pool.map_async(_worker_task,
                                            [jobs[i] for i in ids],
                                            chunksize=len(ids)))
                       for pool, ids in zip(pools,
                                            static_plan(len(jobs), workers))
                       if ids]
            parts = [None] * len(jobs)
            for ids, handle in pending:
                for i, part in zip(ids, handle.get()):
                    parts[i] = part
            return parts

        result = run_kmeans(X, init, chunk_size, map_fn, **kw)
        result.update(setup_time=setup_time, workers=workers,
                      scheduling=scheduling)
        return result
    finally:
        for pool in pools:
            pool.close()
        for pool in pools:
            pool.join()
        if shared is not None:
            del shared
        if shm is not None:
            shm.close()
            shm.unlink()

"""Multiprocessing K-Means mapper backed by shared memory."""
import math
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
    try:
        shm = shared_memory.SharedMemory(create=True, size=max(source.nbytes, 1))
        shared = np.ndarray(source.shape, dtype=source.dtype, buffer=shm.buf)
        shared[...] = source
        pool = Pool(workers, initializer=_init_worker,
                    initargs=(shm.name, source.shape, source.dtype.str))
        setup_time = time.perf_counter() - setup_start

        def map_fn(_unused_X, chunks, centers):
            jobs = [(i, start, end, centers)
                    for i, (start, end) in enumerate(chunks)]
            if scheduling == "dynamic":
                pool_chunksize = 1
            else:
                # Approximate static scheduling: Pool.map still assigns each
                # contiguous block to whichever worker becomes free first.
                pool_chunksize = max(1, math.ceil(len(jobs) / workers))
            return pool.map(_worker_task, jobs, chunksize=pool_chunksize)

        try:
            result = run_kmeans(X, init, chunk_size, map_fn, **kw)
        finally:
            pool.close()
            pool.join()
        result.update(setup_time=setup_time, workers=workers,
                      scheduling=scheduling)
        return result
    finally:
        if shared is not None:
            del shared
        if shm is not None:
            shm.close()
            shm.unlink()

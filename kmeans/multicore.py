"""Multiprocessing K-Means mapper backed by shared memory."""
import os
import queue
import time
from multiprocessing import Pool, shared_memory

import numpy as np

from .core import run_kmeans, run_task, static_plan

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

        def map_fn(_unused_X, chunks, centers, emit, should_stop, log=True):
            jobs = [(i, start, end, centers)
                    for i, (start, end) in enumerate(chunks)]
            if scheduling == "dynamic":
                for part in pools[0].imap_unordered(_worker_task, jobs,
                                                    chunksize=1):
                    if emit:
                        emit(part[3]["task_id"], part)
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
                if emit:
                    emit(value[3]["task_id"], value)
                if should_stop and should_stop():
                    for pool in pools:
                        pool.terminate()
                    return True
            return False

        result = run_kmeans(X, init, chunk_size, map_fn, **kw)
        result.update(setup_time=setup_time, workers=workers,
                      scheduling=scheduling)
        return result
    finally:
        for pool in pools:
            pool.terminate()
        for pool in pools:
            pool.join()
        if shared is not None:
            del shared
        if shm is not None:
            shm.close()
            shm.unlink()

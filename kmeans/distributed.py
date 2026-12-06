"""Dask Distributed K-Means mapper (LocalCluster on one machine)."""
import os
import threading
import time
import uuid

from distributed import as_completed

from common.control import (RunController, kill_busiest_worker,
                            start_cluster, stop_cluster, worker_info)
from common.events import emit_event

from .core import run_kmeans, run_task, static_plan


def _kmeans_task(task_id, X, start, end, centers):
    # X is the one scattered copy of the dataset; only the slice is used
    return run_task(task_id, X[start:end], centers)


def kill_worker(client, pids, state, events, on_task=None, wait=10.0):
    """Backwards-compatible single-attempt kill helper."""
    state.setdefault("failed_keys", set())
    return kill_busiest_worker(client, pids, state, events, on_task)


def run_distributed(
    X,
    init,
    chunk_size,
    workers=None,
    scheduling="dynamic",
    max_iter=100,
    tol=1e-6,
    on_progress=None,
    should_stop=None,
    on_task=None,
    on_event=None,
    client=None,
    kill_after=None,
    controller=None,
):
    """Run K-Means using Dask Distributed.

    scheduling:
        - "static": contiguous blocks pinned to workers (allow_other_workers
          is False, so a task always runs on its planned worker).
        - "dynamic": let the Dask scheduler distribute tasks freely.
    client: reuse a running cluster (it is not closed); otherwise one is
    started and stopped here.
    kill_after: seconds after the start of the computation at which one busy
    worker is killed (fault tolerance scenario).
    controller: optional RunController for an on-demand kill from another
    thread; kill_after is implemented on top of it.
    """
    if scheduling not in ("static", "dynamic"):
        raise ValueError("scheduling must be 'static' or 'dynamic'")
    workers = (os.cpu_count() or 1) if workers is None else workers
    if not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")

    own = client is None
    cluster = None
    setup_start = time.perf_counter()
    if own:
        cluster, client = start_cluster(workers)
    X_future = timer = None
    ctrl = controller if controller is not None else RunController()
    try:
        pids = client.run(worker_info)  # worker address -> pid
        addrs = list(pids)
        # one copy of the dataset on every worker, sent once per run
        X_future = client.scatter(X, broadcast=True, hash=False)
        setup_time = time.perf_counter() - setup_start
        state = {"iteration": 0, "failed": [], "failed_keys": set()}
        events = []

        def killer():
            return kill_busiest_worker(client, pids, state, events, on_task,
                                       on_event)

        ctrl.register(killer)
        if kill_after is not None:
            timer = threading.Timer(kill_after, ctrl.kill_worker)
            timer.daemon = True
            timer.start()

        def map_fn(_X, chunks, centers, emit, should_stop, log=True):
            token = uuid.uuid4().hex[:8]
            where = [{}] * len(chunks)
            if scheduling == "static":
                where = [None] * len(chunks)
                for addr, ids in zip(addrs, static_plan(len(chunks), len(addrs))):
                    for i in ids:
                        where[i] = {"workers": [addr],
                                    "allow_other_workers": False}
            futures = [client.submit(_kmeans_task, i, X_future, s, e, centers,
                                     key=f"kmeans-{token}-{i}", pure=False,
                                     **where[i])
                       for i, (s, e) in enumerate(chunks)]
            if not log:
                # final SSE pass: no live events, one batched gather
                for i, part in enumerate(client.gather(futures)):
                    if emit:
                        emit(i, part)
                return False
            state["iteration"] += 1
            by_key = {future.key: i for i, future in enumerate(futures)}
            stopped = False
            for future, part in as_completed(futures, with_results=True):
                ctrl.poll()
                task_id = by_key[future.key]
                if emit:
                    emit(task_id, part)
                key = (state["iteration"], task_id)
                if key in state["failed_keys"]:
                    state["failed_keys"].discard(key)
                    emit_event(events, on_event,
                               {"time": part[3]["end"],
                                "event": "task_rescheduled",
                                "task_id": task_id,
                                "iteration": state["iteration"],
                                "new_worker": part[3]["worker_id"]})
                if should_stop and should_stop():
                    stopped = True
                    client.cancel(futures)
                    break
            return stopped

        result = run_kmeans(X, init, chunk_size, map_fn, max_iter=max_iter,
                            tol=tol, on_progress=on_progress,
                            should_stop=should_stop, on_task=on_task,
                            on_event=on_event)
        if timer is not None:
            timer.join()  # make sure the failure was logged completely
        result["tasks"] += state["failed"]
        result["tasks"].sort(key=lambda t: (t["iteration"], t["task_id"]))
        result["events"] = sorted(events + result.get("events", []),
                                  key=lambda e: e["time"])
        result.update(setup_time=setup_time, workers=len(addrs),
                      scheduling=scheduling,
                      alive_workers=len(client.scheduler_info()["workers"]))
        return result
    finally:
        if timer is not None:
            timer.cancel()
        ctrl.unregister()
        if X_future is not None:
            X_future.release()
        if own:
            stop_cluster(cluster, client)


# old name, kept so existing scripts keep working
run_dask = run_distributed

"""Dask Distributed graph mapper (LocalCluster on one machine)."""
import os
import threading
import time
import uuid

from distributed import as_completed

from common.control import (RunController, kill_busiest_worker,
                            start_cluster, stop_cluster, worker_info)
from common.events import emit_event

from .core import ALGORITHMS, run_algorithm, run_task, static_plan

__all__ = ["run_distributed", "start_cluster", "stop_cluster", "kill_worker"]


def kill_worker(client, pids, state, events, on_task=None, wait=10.0):
    """Backwards-compatible single-attempt kill helper."""
    state.setdefault("failed_keys", set())
    return kill_busiest_worker(client, pids, state, events, on_task)


def run_distributed(graph, algorithm, chunk_size, workers=None,
                    scheduling="dynamic", client=None, kill_after=None,
                    controller=None, on_event=None, **kw):
    """Run on Dask workers.

    client: reuse a running cluster (it is not closed); otherwise one is
    started and stopped here.
    kill_after: seconds after the start of the computation at which one busy
    worker is killed (fault tolerance scenario).
    controller: optional RunController for an on-demand kill from another
    thread; kill_after is implemented on top of it.
    """
    if scheduling not in ("dynamic", "static"):
        raise ValueError("scheduling must be 'dynamic' or 'static'")
    workers = (os.cpu_count() or 1) if workers is None else workers
    if not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    if algorithm not in ALGORITHMS:
        raise ValueError(f"unknown algorithm: {algorithm}")

    own = client is None
    cluster = None
    setup_start = time.perf_counter()
    if own:
        cluster, client = start_cluster(workers)
    graph_future = timer = None
    ctrl = controller if controller is not None else RunController()
    try:
        pids = client.run(worker_info)  # worker address -> pid
        addrs = list(pids)
        # one copy of the graph on every worker, sent once
        graph_future = client.scatter(graph, broadcast=True, hash=False)
        setup_time = time.perf_counter() - setup_start
        state = {"iteration": 0, "failed": [], "failed_keys": set()}
        events = []
        on_task = kw.get("on_task")

        def killer():
            return kill_busiest_worker(client, pids, state, events, on_task,
                                       on_event)

        ctrl.register(killer)
        if kill_after is not None:
            timer = threading.Timer(kill_after, ctrl.kill_worker)
            timer.daemon = True
            timer.start()

        def map_fn(kind, _graph, chunks, payload, emit, should_stop):
            state["iteration"] += 1
            token = uuid.uuid4().hex[:8]
            # PageRank: the updated ranks are sent to every worker, every iteration
            arg = (client.scatter(payload, broadcast=True, hash=False)
                   if kind == "pagerank" else payload)
            where = [{}] * len(chunks)
            if scheduling == "static":
                where = [None] * len(chunks)
                for addr, ids in zip(addrs, static_plan(len(chunks), len(addrs))):
                    for i in ids:
                        where[i] = {"workers": [addr],
                                    "allow_other_workers": False}
            futures = [client.submit(run_task, i, kind, graph_future, s, e,
                                     arg, key=f"{kind}-{token}-{i}",
                                     pure=False, **where[i])
                       for i, (s, e) in enumerate(chunks)]
            by_key = {future.key: i for i, future in enumerate(futures)}
            stopped = False
            for future in as_completed(futures):
                ctrl.poll()
                task_id = by_key[future.key]
                part = future.result()
                emit(task_id, part)
                key = (state["iteration"], task_id)
                if key in state["failed_keys"]:
                    state["failed_keys"].discard(key)
                    emit_event(events, on_event,
                               {"time": part[1]["end"],
                                "event": "task_rescheduled",
                                "task_id": task_id,
                                "iteration": state["iteration"],
                                "new_worker": part[1]["worker_id"]})
                if should_stop and should_stop():
                    stopped = True
                    client.cancel(futures)
                    break
            return stopped

        result = run_algorithm(algorithm, graph, chunk_size, map_fn,
                               on_event=on_event, **kw)
        if timer is not None:
            timer.join()  # make sure the failure was logged completely
        result["tasks"] += state["failed"]
        result["tasks"].sort(key=lambda t: (t["iteration"], t["task_id"]))
        result["events"] = sorted(events + result.get("events", []),
                                  key=lambda e: e["time"])
        result.update(setup_time=setup_time,
                      workers=len(addrs), scheduling=scheduling,
                      alive_workers=len(client.scheduler_info()["workers"]))
        return result
    finally:
        if timer is not None:
            timer.cancel()
        ctrl.unregister()
        if graph_future is not None:
            graph_future.release()
        if own:
            stop_cluster(cluster, client)

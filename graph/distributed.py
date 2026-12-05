"""Dask Distributed graph mapper (LocalCluster on one machine)."""
import logging
import os
import threading
import time
import uuid

import numpy as np
import psutil
from dask.distributed import Client, LocalCluster
from distributed.core import Status

from .core import ALGORITHMS, run_algorithm, run_task, static_plan


def worker_info():
    # runs on every worker: loads this module there and returns its pid
    return os.getpid()


def start_cluster(workers):
    cluster = LocalCluster(n_workers=workers, threads_per_worker=1,
                           processes=True, dashboard_address=None,
                           worker_dashboard_address=None,
                           silence_logs=logging.CRITICAL)
    client = Client(cluster)
    client.run(worker_info)  # warm up: every worker imports the graph code
    return cluster, client


def stop_cluster(cluster, client):
    client.close()
    cluster.close()


def kill_worker(client, pids, state, events, on_task=None, wait=10.0):
    """Kill the busiest worker process while a computation is running.

    The tasks it was running are logged as failed. Dask notices that the
    worker is gone and runs them again on the remaining workers. The nanny
    that would restart the worker is switched off, so the worker stays dead.
    """
    end = time.time() + wait
    while time.time() < end:
        busy = {a: k for a, k in client.processing().items() if k and a in pids}
        if busy:
            break
        time.sleep(0.01)
    else:
        busy = {}
    victim = max(busy, key=lambda a: len(busy[a])) if busy else next(iter(pids))
    lost = list(busy.get(victim, ()))
    cluster = getattr(client, "cluster", None)
    for nanny in getattr(cluster, "workers", {}).values():
        if nanny.worker_address == victim:
            nanny.status = Status.closing_gracefully  # no restart
    killed = time.time()
    psutil.Process(pids[victim]).kill()
    events.append({"time": killed, "event": "worker_killed",
                   "worker": victim, "pid": pids[victim],
                   "running_tasks": len(lost)})
    for key in lost:
        record = {"task_id": int(key.rsplit("-", 1)[1]),
                  "worker_id": pids[victim], "start": killed, "end": killed,
                  "status": "failed", "iteration": state["iteration"]}
        state["failed"].append(record)
        if on_task:
            on_task(record)
    while victim in client.scheduler_info()["workers"] and \
            time.time() < killed + wait:
        time.sleep(0.01)
    events.append({"time": time.time(), "event": "failure_detected",
                   "worker": victim,
                   "alive": len(client.scheduler_info()["workers"])})


def run_distributed(graph, algorithm, chunk_size, workers=None,
                    scheduling="dynamic", client=None, kill_after=None, **kw):
    """Run on Dask workers.

    client: reuse a running cluster (it is not closed); otherwise one is
    started and stopped here.
    kill_after: seconds after the start of the computation at which one busy
    worker is killed (fault tolerance scenario).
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
    try:
        pids = client.run(worker_info)  # worker address -> pid
        addrs = list(pids)
        # one copy of the graph on every worker, sent once
        graph_future = client.scatter(graph, broadcast=True, hash=False)
        setup_time = time.perf_counter() - setup_start
        state = {"iteration": 0, "failed": []}
        events = []
        on_task = kw.get("on_task")

        def map_fn(kind, _graph, chunks, payload):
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
            return client.gather(futures)

        if kill_after is not None:
            timer = threading.Timer(
                kill_after, kill_worker,
                (client, pids, state, events, on_task))
            timer.daemon = True
            timer.start()
        result = run_algorithm(algorithm, graph, chunk_size, map_fn, **kw)
        if timer is not None:
            timer.join()  # make sure the failure was logged completely
        result["tasks"] += state["failed"]
        done = {(t["iteration"], t["task_id"]): t for t in result["tasks"]
                if t["status"] == "done"}
        rerun = [(f["iteration"], f["task_id"]) for f in state["failed"]]
        events += [{"time": done[key]["end"], "event": "task_rescheduled",
                    "task_id": key[1], "iteration": key[0],
                    "new_worker": done[key]["worker_id"]}
                   for key in rerun if key in done]
        result.update(setup_time=setup_time,
                      workers=len(addrs), scheduling=scheduling,
                      events=sorted(events, key=lambda e: e["time"]),
                      alive_workers=len(client.scheduler_info()["workers"]))
        return result
    finally:
        if timer is not None:
            timer.cancel()
        if graph_future is not None:
            graph_future.release()
        if own:
            stop_cluster(cluster, client)

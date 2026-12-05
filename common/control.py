"""Shared Dask cluster helpers and run control (kill a worker on demand)."""
import logging
import os
import threading
import time

import psutil
from dask.distributed import Client, LocalCluster
from distributed.core import Status

from .events import emit_event


def worker_info():
    # runs on every worker: loads this module there and returns its pid
    return os.getpid()


def start_cluster(workers):
    cluster = LocalCluster(n_workers=workers, threads_per_worker=1,
                           processes=True, dashboard_address=None,
                           worker_dashboard_address=None,
                           silence_logs=logging.CRITICAL)
    client = Client(cluster)
    client.run(worker_info)  # warm up: every worker imports this module
    return cluster, client


def stop_cluster(cluster, client):
    client.close()
    cluster.close()


def kill_busiest_worker(client, pids, state, events, on_task=None,
                        on_event=None):
    """Kill the worker that has the most running tasks, once.

    Returns False without killing anything when no worker is busy; the
    caller retries while a kill request is pending, so an idle worker is
    never killed. Returns True when a worker was killed.
    """
    busy = {a: k for a, k in client.processing().items() if k and a in pids}
    if not busy:
        return False
    victim = max(busy, key=lambda a: len(busy[a]))
    lost = list(busy[victim])
    cluster = getattr(client, "cluster", None)
    for nanny in getattr(cluster, "workers", {}).values():
        if nanny.worker_address == victim:
            nanny.status = Status.closing_gracefully  # no restart
    killed = time.time()
    psutil.Process(pids[victim]).kill()
    emit_event(events, on_event,
               {"time": killed, "event": "worker_killed", "worker": victim,
                "pid": pids[victim], "running_tasks": len(lost)})
    for key in lost:
        task_id = int(key.rsplit("-", 1)[1])
        record = {"task_id": task_id, "worker_id": pids[victim],
                  "start": killed, "end": killed, "status": "failed",
                  "iteration": state["iteration"]}
        state["failed"].append(record)
        state["failed_keys"].add((state["iteration"], task_id))
        if on_task:
            on_task(record)
    end = killed + 10.0
    while victim in client.scheduler_info()["workers"] and time.time() < end:
        time.sleep(0.01)
    emit_event(events, on_event,
               {"time": time.time(), "event": "failure_detected",
                "worker": victim,
                "alive": len(client.scheduler_info()["workers"])})
    return True


class RunController:
    """Thread-safe handle used by the GUI to kill a worker mid-run.

    The running computation registers a killer function. kill_worker() may be
    called from any thread; the actual kill happens on the thread that called
    run_* (inside poll), so callbacks stay on one thread. The kill is retried
    until a worker is busy or the timeout expires.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._request = threading.Event()
        self._done = threading.Event()
        self._killer = None
        self._active = False
        self._killed = False
        self._deadline = None

    def register(self, killer):
        with self._lock:
            self._killer = killer
            self._active = True
            self._killed = False
            self._deadline = None
            self._request.clear()
            self._done.clear()

    def unregister(self):
        with self._lock:
            self._active = False
            self._killer = None
        self._request.clear()
        self._done.set()

    def kill_worker(self, timeout=10.0):
        """Ask the run to kill its busiest worker; blocks until it happens."""
        with self._lock:
            if not self._active or self._killer is None:
                return False
            self._killed = False
            self._deadline = time.time() + timeout
            self._done.clear()
        self._request.set()
        self._done.wait(timeout + 1.0)
        with self._lock:
            return self._killed

    def poll(self):
        """Called on the run thread after every finished task."""
        with self._lock:
            if not (self._active and self._request.is_set()):
                return False
            killer = self._killer
            deadline = self._deadline
        killed = bool(killer and killer())
        with self._lock:
            if killed:
                self._killed = True
                self._request.clear()
                self._done.set()
            elif deadline is not None and time.time() >= deadline:
                self._killed = False
                self._request.clear()
                self._done.set()
        return killed

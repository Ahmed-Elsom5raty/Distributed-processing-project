"""One shared Dask LocalCluster for every distributed run in the GUI."""
import threading


class ClusterManager:
    def __init__(self):
        self._lock = threading.RLock()
        self._cluster = None
        self._client = None
        self._workers = None

    def get_client(self, workers):
        """Return a client, restarting the cluster if the size or health changed."""
        workers = max(1, int(workers))
        with self._lock:
            if self._client is not None and self._workers == workers:
                try:
                    alive = len(self._client.scheduler_info().get("workers", {}))
                    if alive == workers:
                        return self._client
                except Exception:
                    pass
            self._stop_locked()
            from common.control import start_cluster
            self._cluster, self._client = start_cluster(workers)
            self._workers = workers
            return self._client

    def close(self):
        with self._lock:
            self._stop_locked()

    def _stop_locked(self):
        if self._client is not None:
            try:
                from common.control import stop_cluster
                stop_cluster(self._cluster, self._client)
            except Exception:
                pass
        self._cluster = None
        self._client = None
        self._workers = None

    @property
    def running(self):
        return self._client is not None

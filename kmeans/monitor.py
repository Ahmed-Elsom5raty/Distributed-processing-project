import threading
import time

import psutil


class Monitor:
    # collects CPU, RAM, workers and task counts while a run is going

    def __init__(self, interval=0.2, on_sample=None):
        self.interval = interval
        self.on_sample = on_sample
        self.samples = []
        self.completed = 0
        self.failed = 0
        self.workers = {}  # iteration -> set of worker ids
        self._stop = threading.Event()
        self._thread = None
        self._start = self._end = None

    def _ram_mb(self):
        # this process plus its worker processes
        me = psutil.Process()
        total = 0
        for p in [me] + me.children(recursive=True):
            try:
                total += p.memory_info().rss
            except psutil.NoSuchProcess:
                pass
        return total / 1024**2

    def _sample(self):
        sample = {"time": time.time() - self._start,
                  "cpu_percent": psutil.cpu_percent(),
                  "ram_mb": self._ram_mb()}
        self.samples.append(sample)
        if self.on_sample is not None:
            try:
                self.on_sample(sample)
            except Exception:
                pass

    def _loop(self):
        while not self._stop.wait(self.interval):
            self._sample()

    def start(self):
        self._start = time.time()
        psutil.cpu_percent()  # first call only sets the reference point
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join()
        self._sample()  # at least one sample, even for very short runs
        self._end = time.time()

    def add_task(self, record):
        if record["status"] == "done":
            self.completed += 1
        else:
            self.failed += 1
        ids = self.workers.setdefault(record.get("iteration", 0), set())
        ids.add(record["worker_id"])

    def snapshot(self):
        last = self.samples[-1] if self.samples else {}
        latest = self.workers[max(self.workers)] if self.workers else set()
        return {"total_time": (self._end or time.time()) - self._start,
                "cpu_percent": last.get("cpu_percent", 0.0),
                "ram_mb": last.get("ram_mb", 0.0),
                "peak_ram_mb": max((s["ram_mb"] for s in self.samples),
                                   default=0.0),
                "active_workers": len(latest),
                "completed_tasks": self.completed,
                "failed_tasks": self.failed}
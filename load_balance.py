"""Load balancing: measure each worker, before and after the strategy.

Before: static scheduling with large chunks (uneven number of tasks).
After:  dynamic scheduling with small chunks.
"""
import os
import time

from kmeans.data import generate_data, init_centers
from kmeans.multicore import run_multicore

N = 1_000_000
K = 5
ITERATIONS = 20
REPEATS = 3


def worker_report(tasks, workers):
    """Busy seconds per worker, and the share of worker time spent idle."""
    busy = {}
    spans = {}
    for t in tasks:
        busy[t["worker_id"]] = busy.get(t["worker_id"], 0) + t["end"] - t["start"]
        first, last = spans.get(t["iteration"], (t["start"], t["end"]))
        spans[t["iteration"]] = (min(first, t["start"]), max(last, t["end"]))
    times = sorted(busy.values(), reverse=True)
    times += [0.0] * (workers - len(times))  # workers that got no task
    available = workers * sum(last - first for first, last in spans.values())
    mean = sum(times) / workers
    return {"busy": times,
            "imbalance": max(times) / mean - 1 if mean else 0.0,
            "idle": max(0.0, 1 - sum(times) / available) if available else 0.0}


def main():
    workers = min(4, os.cpu_count() or 1)
    X = generate_data(N, k=K)
    init = init_centers(X, K)
    # one large chunk more than the number of workers
    large = -(-N // (workers + 1))
    cases = [("before: static, large chunks", "static", large),
             ("after: dynamic, small chunks", "dynamic", 25_000)]
    for name, scheduling, chunk_size in cases:
        total = idle = imbalance = 0.0
        for _ in range(REPEATS):
            start = time.perf_counter()
            result = run_multicore(X, init, chunk_size, workers=workers,
                                   scheduling=scheduling, max_iter=ITERATIONS)
            total += time.perf_counter() - start
            report = worker_report(result["tasks"], workers)
            idle += report["idle"]
            imbalance += report["imbalance"]
        print(f"\n{name} (workers={workers}, chunk={chunk_size:,})")
        print(f"  average time : {total / REPEATS:.3f} s")
        print(f"  idle time    : {idle / REPEATS:.1%}")
        print(f"  imbalance    : {imbalance / REPEATS:.1%}")
        print("  busy per worker (last run):",
              ", ".join(f"{b:.3f}s" for b in report["busy"]))


if __name__ == "__main__":
    main()

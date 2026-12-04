import argparse
import csv
import os
import time

import psutil

from kmeans.data import generate_data, init_centers
from kmeans.monitor import Monitor
from kmeans.multicore import run_multicore
from kmeans.sequential import run_sequential

REPEATS = 3
CSV_COLUMNS = ["mode", "n", "k", "chunk_size", "workers", "scheduling",
               "time_sec", "setup_sec", "iterations", "sse", "peak_mem_mb"]


def run_mode(mode, X, init, chunk_size, workers=None, scheduling="dynamic"):
    """Dispatch a benchmark run; add future execution modes here."""
    if mode == "sequential":
        return run_sequential(X, init, chunk_size)
    if mode == "multicore":
        return run_multicore(X, init, chunk_size, workers=workers,
                             scheduling=scheduling)
    raise ValueError(f"unknown mode: {mode}")


def measure(n, k, chunk_size, mode="sequential", workers=None,
            scheduling="dynamic", repeats=REPEATS, X=None, init=None):
    """Average wall time, then measure memory in a separate Monitor run."""
    X = generate_data(n, k=k) if X is None else X
    init = init_centers(X, k) if init is None else init
    times = []
    result = None
    for _ in range(repeats):
        start = time.perf_counter()
        result = run_mode(mode, X, init, chunk_size, workers, scheduling)
        times.append(time.perf_counter() - start)

    # Monitor is separate from the timed repeats and sees child-process RSS.
    monitor = Monitor(interval=0.01)
    monitor.start()
    run_mode(mode, X, init, chunk_size, workers, scheduling)
    monitor.stop()
    peak = monitor.snapshot()["peak_ram_mb"]

    return {"mode": mode, "n": n, "k": k, "chunk_size": chunk_size,
            "workers": workers if mode == "multicore" else 1,
            "scheduling": scheduling if mode == "multicore" else "-",
            "time_sec": round(sum(times) / len(times), 4),
            "setup_sec": round(float(result.get("setup_time", 0.0)), 6),
            "iterations": result["iterations"],
            "sse": round(float(result["sse"]), 2),
            "peak_mem_mb": round(peak, 1)}


def _experiments(args):
    if args.quick:
        n, k, chunk_size = 1_000, 3, 200
        yield n, k, chunk_size, "sequential", None, "-"
        for workers in sorted({1, min(args.workers, os.cpu_count() or 1)}):
            yield n, k, chunk_size, "multicore", workers, "dynamic"
        yield n, k, chunk_size, "multicore", min(args.workers, os.cpu_count() or 1), "static"
        return

    max_workers = min(args.workers, os.cpu_count() or 1)
    physical_cores = psutil.cpu_count(logical=False) or max_workers
    worker_counts = sorted({min(w, max_workers) for w in
                            (1, 2, 4, physical_cores)})
    cases = [(n, k, 10_000) for n in (10_000, 100_000, 1_000_000)
             for k in (3, 5, 10)]
    for n, k, chunk_size in cases:
        yield n, k, chunk_size, "sequential", None, "-"
        for workers in worker_counts:
            yield n, k, chunk_size, "multicore", workers, "dynamic"

    # Keep the original chunk-size experiment and compare all three modes.
    for chunk_size in (100, 1_000, 10_000, 50_000):
        yield 100_000, 5, chunk_size, "sequential", None, "-"
        yield 100_000, 5, chunk_size, "multicore", max_workers, "dynamic"
        yield 100_000, 5, chunk_size, "multicore", max_workers, "static"


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="run a small one-repeat benchmark")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--out", default="results.csv")
    args = parser.parse_args(argv)
    if args.workers < 1 or args.repeats < 1:
        parser.error("--workers and --repeats must be positive")
    repeats = 1 if args.quick else args.repeats

    seen = set()
    with open(args.out, "w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        output.flush()
        for n, k, chunk_size, mode, workers, scheduling in _experiments(args):
            key = (n, k, chunk_size, mode, workers, scheduling)
            if key in seen:
                continue
            seen.add(key)
            # Reuse one generated dataset and initialization across modes for
            # each benchmark shape, so their results are directly comparable.
            X = generate_data(n, k=k)
            init = init_centers(X, k)
            row = measure(n, k, chunk_size, mode, workers, scheduling,
                          repeats=repeats, X=X, init=init)
            writer.writerow(row)
            output.flush()
            print(row, flush=True)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()

import argparse
import csv
import os
import time

import numpy as np
import psutil

from graph.data import generate_graph, pick_sources
from graph.distributed import run_distributed, start_cluster, stop_cluster
from graph.monitor import Monitor
from graph.multicore import run_multicore
from graph.sequential import run_sequential

REPEATS = 3
SOURCES = 50
ALGORITHMS = ("bfs", "pagerank", "degree")
RESULT_KEY = {"bfs": "summary", "pagerank": "ranks", "degree": "degree"}
CSV_COLUMNS = ["study", "algorithm", "mode", "n", "edges", "avg_degree",
               "chunk_size", "workers", "scheduling", "sources", "time_sec",
               "setup_sec", "compute_sec", "overhead_sec", "iterations",
               "max_diff", "peak_mem_mb"]


def default_chunk(algorithm, n):
    # BFS: sources per task. Others: nodes per task, at least ~16 tasks
    return 5 if algorithm == "bfs" else max(1_000, n // 16)


def run_mode(mode, graph, algorithm, chunk_size, workers=None,
             scheduling="dynamic", sources=None, client=None):
    """Dispatch a benchmark run."""
    kw = {"sources": sources} if algorithm == "bfs" else {}
    if mode == "sequential":
        return run_sequential(graph, algorithm, chunk_size, **kw)
    if mode == "multicore":
        return run_multicore(graph, algorithm, chunk_size, workers=workers,
                             scheduling=scheduling, **kw)
    if mode == "distributed":
        return run_distributed(graph, algorithm, chunk_size, workers=workers,
                               scheduling=scheduling, client=client, **kw)
    raise ValueError(f"unknown mode: {mode}")


def measure(study, algorithm, mode, graph, avg_degree, chunk_size,
            workers=None, scheduling="dynamic", sources=None,
            repeats=REPEATS, reference=None):
    """Average time of the run itself (pool/cluster startup is setup_sec),
    then peak memory in a separate Monitor run."""
    parallel = mode != "sequential"
    cluster = client = None
    startup = 0.0
    if mode == "distributed":
        # one cluster for the repeats and the memory run, started here
        t0 = time.perf_counter()
        cluster, client = start_cluster(workers)
        startup = time.perf_counter() - t0
    try:
        times, setups = [], []
        result = None
        for _ in range(repeats):
            start = time.perf_counter()
            result = run_mode(mode, graph, algorithm, chunk_size, workers,
                              scheduling, sources, client)
            wall = time.perf_counter() - start
            setup = float(result.get("setup_time", 0.0))
            setups.append(setup)
            times.append(wall - setup)

        monitor = Monitor(interval=0.01)
        monitor.start()
        run_mode(mode, graph, algorithm, chunk_size, workers, scheduling,
                 sources, client)
        monitor.stop()
        peak = monitor.snapshot()["peak_ram_mb"]
    finally:
        if cluster is not None:
            stop_cluster(cluster, client)

    n_workers = workers if parallel else 1
    time_sec = sum(times) / len(times)
    # compute = all task time of the last run (PageRank: every iteration)
    compute = sum(t["end"] - t["start"] for t in result["tasks"])
    vector = result[RESULT_KEY[algorithm]]
    diff = (0.0 if reference is None
            else float(np.abs(vector - reference).max()))
    row = {"study": study, "algorithm": algorithm, "mode": mode,
           "n": graph.n, "edges": graph.edges, "avg_degree": avg_degree,
           "chunk_size": chunk_size, "workers": n_workers,
           "scheduling": scheduling if parallel else "-",
           "sources": len(sources) if algorithm == "bfs" else 0,
           "time_sec": round(time_sec, 4),
           "setup_sec": round(startup + sum(setups) / len(setups), 6),
           "compute_sec": round(compute, 4),
           "overhead_sec": round(max(0.0, time_sec - compute / n_workers), 4),
           "iterations": result["iterations"],
           "max_diff": diff, "peak_mem_mb": round(peak, 1)}
    return row, vector


def _experiments(args):
    """Yield (study, n, avg_degree, algorithm, chunk, mode, workers, sched)."""
    max_workers = min(args.workers, os.cpu_count() or 1)
    if args.quick:
        n = 2_000
        for algorithm in ALGORITHMS:
            chunk = 2 if algorithm == "bfs" else 200
            yield "size", n, 5, algorithm, chunk, "sequential", None, "-"
            for w in sorted({1, max_workers}):
                yield "size", n, 5, algorithm, chunk, "multicore", w, "dynamic"
            yield "size", n, 5, algorithm, chunk, "multicore", max_workers, "static"
            yield "size", n, 5, algorithm, chunk, "distributed", max_workers, "dynamic"
        return

    physical = psutil.cpu_count(logical=False) or max_workers
    counts = sorted({min(w, max_workers) for w in (1, 2, 4, physical)})
    # 1. graphs of different sizes (nodes and edges), all modes and workers
    for algorithm in ALGORITHMS:
        for n in (10_000, 100_000, 1_000_000):
            chunk = default_chunk(algorithm, n)
            yield "size", n, 5, algorithm, chunk, "sequential", None, "-"
            for mode in ("multicore", "distributed"):
                for w in counts:
                    yield "size", n, 5, algorithm, chunk, mode, w, "dynamic"
    # 2. graph density: same nodes, more and more edges
    for algorithm in ALGORITHMS:
        for degree in (2, 5, 10, 20, 50):
            chunk = default_chunk(algorithm, 100_000)
            yield "density", 100_000, degree, algorithm, chunk, "sequential", None, "-"
            for mode in ("multicore", "distributed"):
                yield "density", 100_000, degree, algorithm, chunk, mode, max_workers, "dynamic"
    # 3. chunk size, dynamic and static scheduling
    for algorithm in ALGORITHMS:
        chunks = (1, 5, 10, 25) if algorithm == "bfs" else (100, 1_000, 10_000, 50_000)
        for chunk in chunks:
            yield "chunk", 100_000, 5, algorithm, chunk, "sequential", None, "-"
            for mode in ("multicore", "distributed"):
                for scheduling in ("dynamic", "static"):
                    yield "chunk", 100_000, 5, algorithm, chunk, mode, max_workers, scheduling


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="run a small one-repeat benchmark")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--sources", type=int, default=SOURCES,
                        help="number of BFS start nodes")
    parser.add_argument("--out", default="results_graph.csv")
    args = parser.parse_args(argv)
    if args.workers < 1 or args.repeats < 1 or args.sources < 1:
        parser.error("--workers, --repeats and --sources must be positive")
    repeats = 1 if args.quick else args.repeats
    sources_count = 8 if args.quick else args.sources

    seen = set()
    graphs = {}      # (n, degree) -> graph, shared by all modes of a shape
    references = {}  # (study, n, degree, algorithm, chunk) -> sequential result
    with open(args.out, "w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        output.flush()
        for case in _experiments(args):
            study, n, degree, algorithm, chunk, mode, workers, scheduling = case
            if case in seen:
                continue
            seen.add(case)
            if (n, degree) not in graphs:
                graphs.clear()  # keep one graph in memory at a time
                graphs[(n, degree)] = generate_graph(n, degree)
            graph = graphs[(n, degree)]
            sources = (pick_sources(graph, sources_count)
                       if algorithm == "bfs" else None)
            ref_key = (study, n, degree, algorithm, chunk)
            row, vector = measure(
                study, algorithm, mode, graph, degree, chunk, workers,
                scheduling, sources, repeats, references.get(ref_key))
            if mode == "sequential":
                references[ref_key] = vector  # modes must match this
            writer.writerow(row)
            output.flush()
            print(row, flush=True)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()

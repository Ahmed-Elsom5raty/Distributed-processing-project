"""Load balancing for graphs: measure each worker, before and after.

The graph has hub nodes with low ids, so chunks with the same number of
nodes hold very different numbers of edges. PageRank is run with:
  before:  static scheduling, equal-node chunks, one chunk per worker
  step 1:  static scheduling, chunks with equal work (balanced_chunks)
  step 2:  dynamic scheduling, many small equal-node chunks
  after:   dynamic scheduling, many small chunks with equal work
"""
import argparse
import os
import time

from graph.data import generate_graph
from graph.multicore import run_multicore
from graph_charts import plot_timeline
from load_balance import worker_report

REPEATS = 3


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=200_000)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--iterations", type=int, default=20)
    args = parser.parse_args(argv)

    graph = generate_graph(args.n, avg_degree=10, kind="powerlaw")
    w = args.workers
    big = -(-args.n // w)  # one chunk per worker
    small = max(1, args.n // (8 * w))
    cases = [("before: static, equal-node chunks", "static", big, False),
             ("step 1: static, equal-work chunks", "static", big, True),
             ("step 2: dynamic, small chunks", "dynamic", small, False),
             ("after:  dynamic, small equal-work chunks", "dynamic", small, True)]
    print(f"graph: {graph.n:,} nodes, {graph.edges:,} edges, workers={w}")
    for index, (name, scheduling, chunk, balance) in enumerate(cases):
        total = idle = imbalance = 0.0
        for _ in range(REPEATS):
            start = time.perf_counter()
            result = run_multicore(graph, "pagerank", chunk, workers=w,
                                   scheduling=scheduling, balance=balance,
                                   tol=0, max_iter=args.iterations)
            total += time.perf_counter() - start - result["setup_time"]
            report = worker_report(result["tasks"], w)
            idle += report["idle"]
            imbalance += report["imbalance"]
        print(f"\n{name} (chunk={chunk:,})")
        print(f"  average time : {total / REPEATS:.3f} s")
        print(f"  idle time    : {idle / REPEATS:.1%}")
        print(f"  imbalance    : {imbalance / REPEATS:.1%}")
        print("  busy per worker (last run):",
              ", ".join(f"{b:.3f}s" for b in report["busy"]))
        if index in (0, len(cases) - 1):  # timelines before and after
            tag = "before" if index == 0 else "after"
            first = [t for t in result["tasks"] if t["iteration"] <= 3]
            plot_timeline(first, f"graph_timeline_{tag}.png",
                          f"PageRank worker timeline, {tag} (first 3 iterations)")
    print("\nsaved graph_timeline_before.png, graph_timeline_after.png")


if __name__ == "__main__":
    main()

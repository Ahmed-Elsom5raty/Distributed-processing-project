"""Fault tolerance demo (Dask mode).

1. start a distributed computation   2. kill one worker while it runs
3. detect the failure                4. unfinished tasks run on the others
5. check the final result            6. show it as the Live Monitor would
"""
import argparse
import time

import numpy as np

from graph.data import generate_graph, pick_sources
from graph.distributed import run_distributed
from graph.monitor import Monitor
from graph.sequential import run_sequential

RESULT_KEY = {"bfs": "summary", "pagerank": "ranks", "degree": "degree"}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--algorithm", default="bfs", choices=RESULT_KEY)
    parser.add_argument("--n", type=int, default=300_000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--sources", type=int, default=200)
    parser.add_argument("--chunk", type=int, default=1,
                        help="BFS sources per task, or nodes per task")
    parser.add_argument("--kill-after", type=float, default=1.0,
                        help="seconds after the start at which a worker dies")
    parser.add_argument("--out", default="graph_fault_timeline.png")
    args = parser.parse_args(argv)

    graph = generate_graph(args.n, avg_degree=5)
    kw = ({"sources": pick_sources(graph, args.sources)}
          if args.algorithm == "bfs" else {})
    print(f"graph: {graph.n:,} nodes, {graph.edges:,} edges")
    reference = run_sequential(graph, args.algorithm, args.chunk, **kw)

    monitor = Monitor(interval=0.1)
    monitor.start()
    result = run_distributed(graph, args.algorithm, args.chunk,
                             workers=args.workers, kill_after=args.kill_after,
                             on_task=monitor.add_task, **kw)
    monitor.stop()
    stats = monitor.snapshot()

    t0 = min((e["time"] for e in result["events"]), default=time.time())
    print("\nevents:")
    for e in result["events"]:
        detail = {k: v for k, v in e.items() if k not in ("time", "event")}
        print(f"  +{e['time'] - t0:6.2f}s  {e['event']:<17} {detail}")

    failed = [t for t in result["tasks"] if t["status"] == "failed"]
    rerun = [e for e in result["events"] if e["event"] == "task_rescheduled"]
    dead = {t["worker_id"] for t in failed}
    print("\nLive Monitor at the end:")
    print(f"  workers started   : {result['workers']}")
    print(f"  workers alive     : {result['alive_workers']}")
    print(f"  completed tasks   : {stats['completed_tasks']}")
    print(f"  failed tasks      : {stats['failed_tasks']}")
    print(f"  rescheduled tasks : {len(rerun)} "
          f"(none ran again on the dead worker: "
          f"{all(e['new_worker'] not in dead for e in rerun)})")

    key = RESULT_KEY[args.algorithm]
    same = np.array_equal(result[key], reference[key]) \
        and result["iterations"] == reference["iterations"]
    print(f"\nresult identical to the sequential run: {same}")

    from graph_charts import plot_timeline
    plot_timeline(result["tasks"], args.out,
                  "Dask worker timeline: one worker killed (red x)")
    print(f"saved {args.out}")
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())

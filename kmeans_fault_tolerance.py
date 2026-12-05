"""Fault tolerance demo for K-Means (Dask mode).

1. start a distributed computation   2. kill one worker while it runs
3. detect the failure                4. unfinished tasks run on the others
5. check the final result            6. show it as the Live Monitor would
"""
import argparse
import time

import numpy as np

from charts import plot_timeline
from kmeans.data import generate_data, init_centers
from kmeans.distributed import run_distributed
from kmeans.monitor import Monitor
from kmeans.sequential import run_sequential


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=500_000)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--chunk", type=int, default=10_000)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--kill-after", type=float, default=1.0,
                        help="seconds after the start at which a worker dies")
    parser.add_argument("--out", default="kmeans_fault_timeline.png")
    args = parser.parse_args(argv)

    X = generate_data(args.n, k=args.k)
    init = init_centers(X, args.k)
    print(f"data: {args.n:,} points, k={args.k}")
    reference = run_sequential(X, init, args.chunk, tol=0,
                               max_iter=args.iterations)

    monitor = Monitor(interval=0.1)
    monitor.start()
    result = run_distributed(X, init, args.chunk, workers=args.workers,
                             scheduling="dynamic", tol=0,
                             max_iter=args.iterations,
                             kill_after=args.kill_after,
                             on_task=monitor.add_task)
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

    same = (np.array_equal(result["centers"], reference["centers"])
            and result["iterations"] == reference["iterations"]
            and result["sse"] == reference["sse"])
    print(f"\nresult identical to the sequential run: {same}")

    plot_timeline(result["tasks"], args.out,
                  "Dask worker timeline: one worker killed (red x)")
    print(f"saved {args.out}")
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())

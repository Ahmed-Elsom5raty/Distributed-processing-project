"""Charts for the graph problem: the four required plots plus density."""
import csv
import os

import matplotlib.pyplot as plt

from graph.data import generate_graph, pick_sources
from graph.distributed import run_distributed
from graph.multicore import run_multicore
from graph.sequential import run_sequential

ALGORITHMS = ("bfs", "pagerank", "degree")
BASE_DEGREE = 5


def _read_rows(csv_path):
    with open(csv_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _label(row):
    label = row["mode"]
    if row["mode"] != "sequential":
        label += f" ({row['scheduling']})"
    return label


def _size_rows(rows, algorithm):
    # the graph-size experiment: dynamic scheduling, base density
    return [r for r in rows if r["algorithm"] == algorithm
            and r["study"] == "size" and r["scheduling"] != "static"]


def plot_timeline(tasks, path="graph_timeline.png", title="Worker task timeline"):
    # which worker ran which task, and when; failed tasks are red crosses
    if not tasks:
        raise ValueError("tasks must contain at least one task")
    workers = sorted({t["worker_id"] for t in tasks})
    t0 = min(t["start"] for t in tasks)
    fig, ax = plt.subplots(figsize=(10, 1.5 + 0.6 * len(workers)))
    for task in tasks:
        row = workers.index(task["worker_id"])
        if task["status"] != "done":
            ax.plot(task["start"] - t0, row, "rx", markersize=10, mew=2)
            continue
        ax.barh(row, task["end"] - task["start"], left=task["start"] - t0,
                color="tab:blue" if task["iteration"] % 2 else "tab:orange",
                edgecolor="black", linewidth=0.3)
    ax.set_yticks(range(len(workers)), [f"worker {pid}" for pid in workers])
    ax.set_xlabel("time (seconds)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_execution_time(csv_path="results_graph.csv", algorithm="pagerank",
                        path=None):
    rows = _size_rows(_read_rows(csv_path), algorithm)
    sizes = sorted({int(r["n"]) for r in rows})
    modes = list(dict.fromkeys(r["mode"] for r in rows))
    # for each mode and size, the fastest configuration measured
    values = {(m, n): min(float(r["time_sec"]) for r in rows
                          if r["mode"] == m and int(r["n"]) == n)
              for m in modes for n in sizes
              if any(r["mode"] == m and int(r["n"]) == n for r in rows)}
    width = 0.8 / max(1, len(modes))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for idx, mode in enumerate(modes):
        present = [(i, values[(mode, n)]) for i, n in enumerate(sizes)
                   if (mode, n) in values]
        ax.bar([i + (idx - (len(modes) - 1) / 2) * width for i, _ in present],
               [v for _, v in present], width, label=mode)
    ax.set_xticks(range(len(sizes)), [f"{n:,}" for n in sizes])
    ax.set_xlabel("number of nodes")
    ax.set_ylabel("time (seconds)")
    ax.set_yscale("log")
    ax.set_title(f"Execution time by mode: {algorithm}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path or f"graph_{algorithm}_execution_time.png", dpi=150)
    plt.close(fig)


def plot_speedup(csv_path="results_graph.csv", algorithm="pagerank", path=None):
    rows = _size_rows(_read_rows(csv_path), algorithm)
    sizes = sorted({int(r["n"]) for r in rows})
    modes = [m for m in dict.fromkeys(r["mode"] for r in rows)
             if m != "sequential"]
    fig, (ax_speed, ax_eff) = plt.subplots(1, 2, figsize=(12, 4.5))
    for mode in modes:
        for n in sizes:
            seq = [float(r["time_sec"]) for r in rows
                   if r["mode"] == "sequential" and int(r["n"]) == n]
            groups = {}
            for r in rows:
                if r["mode"] == mode and int(r["n"]) == n:
                    groups.setdefault(int(r["workers"]), []).append(
                        float(r["time_sec"]))
            if not seq or not groups:
                continue
            counts = sorted(groups)
            speed = [min(seq) / min(groups[w]) for w in counts]
            ax_speed.plot(counts, speed, marker="o", label=f"{mode}, n={n:,}")
            ax_eff.plot(counts, [s / w for s, w in zip(speed, counts)],
                        marker="o", label=f"{mode}, n={n:,}")
    xs = sorted({int(r["workers"]) for r in rows if r["mode"] != "sequential"})
    if xs:
        ax_speed.plot(xs, xs, "k--", label="ideal")
        ax_eff.axhline(1, color="black", linestyle="--", label="ideal")
    for ax, ylabel, title in ((ax_speed, "speedup", "Speedup S(n)=T(1)/T(n)"),
                              (ax_eff, "efficiency", "Efficiency E(n)=S(n)/n")):
        ax.set_xlabel("workers")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xticks(xs)
        ax.legend(fontsize="small")
    fig.suptitle(f"{algorithm}")
    fig.tight_layout()
    fig.savefig(path or f"graph_{algorithm}_speedup.png", dpi=150)
    plt.close(fig)


def plot_chunk_size(csv_path="results_graph.csv", algorithm="pagerank",
                    path=None):
    rows = [r for r in _read_rows(csv_path)
            if r["algorithm"] == algorithm and r["study"] == "chunk"]
    most = max((int(r["workers"]) for r in rows), default=1)
    series = {}
    for r in rows:
        if r["mode"] == "sequential" or int(r["workers"]) == most:
            series.setdefault(_label(r), {})[int(r["chunk_size"])] = \
                float(r["time_sec"])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, points in series.items():
        sizes = sorted(points)
        ax.plot(sizes, [points[s] for s in sizes], marker="o", label=label)
    sizes = sorted({int(r["chunk_size"]) for r in rows})
    if series:
        ax.set_xscale("log")
        ax.set_xticks(sizes, [f"{s:,}" for s in sizes])
        ax.legend()
    else:
        ax.text(0.5, 0.5, "no chunk-size rows in the CSV", ha="center",
                va="center", transform=ax.transAxes)
    unit = "sources" if algorithm == "bfs" else "nodes"
    ax.set_xlabel(f"chunk size ({unit} per task)")
    ax.set_ylabel("time (seconds)")
    ax.set_title(f"Execution time by chunk size: {algorithm}")
    fig.tight_layout()
    fig.savefig(path or f"graph_{algorithm}_chunk_size.png", dpi=150)
    plt.close(fig)


def plot_density(csv_path="results_graph.csv", path="graph_density.png"):
    rows = [r for r in _read_rows(csv_path) if r["study"] == "density"]
    most = max((int(r["workers"]) for r in rows), default=1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for algorithm in ALGORITHMS:
        series = {}
        for r in rows:
            if r["algorithm"] == algorithm and (
                    r["mode"] == "sequential" or int(r["workers"]) == most):
                series.setdefault(r["mode"], {})[float(r["avg_degree"])] = r
        for mode, points in series.items():
            degs = sorted(points)
            axes[0].plot(degs, [float(points[d]["time_sec"]) for d in degs],
                         marker="o", label=f"{algorithm}, {mode}")
        if "sequential" in series and "multicore" in series:
            degs = sorted(set(series["sequential"]) & set(series["multicore"]))
            axes[1].plot(degs, [float(series["sequential"][d]["time_sec"])
                                / float(series["multicore"][d]["time_sec"])
                                for d in degs], marker="o", label=algorithm)
    axes[0].set_ylabel("time (seconds)")
    axes[0].set_title("Time vs graph density")
    axes[1].set_ylabel("multicore speedup")
    axes[1].set_title(f"Speedup vs graph density ({most} workers)")
    for ax in axes:
        ax.set_xlabel("average out-degree (edges per node)")
        ax.set_xscale("log")
        ax.legend(fontsize="small")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_overhead(csv_path="results_graph.csv", path="graph_overhead.png"):
    # estimated overhead = wall time - compute time / workers
    rows = [r for r in _read_rows(csv_path)
            if r["study"] == "size" and r["scheduling"] != "static"
            and r["mode"] != "sequential"]
    largest = max((int(r["n"]) for r in rows), default=0)
    most = max((int(r["workers"]) for r in rows), default=1)
    rows = [r for r in rows if int(r["n"]) == largest
            and int(r["workers"]) == most]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = [f"{r['algorithm']}\n{r['mode']}" for r in rows]
    compute = [float(r["compute_sec"]) / int(r["workers"]) for r in rows]
    overhead = [float(r["overhead_sec"]) for r in rows]
    ax.bar(labels, compute, label="computing (per worker)")
    ax.bar(labels, overhead, bottom=compute, label="overhead (estimate)")
    ax.set_ylabel("time (seconds)")
    ax.set_title(f"Computing vs overhead (n={largest:,}, {most} workers)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(csv_path="results_graph.csv"):
    graph = generate_graph(100_000, BASE_DEGREE)
    kw = {"sources": pick_sources(graph, 16)}
    seq = run_sequential(graph, "bfs", 2, **kw)
    mc = run_multicore(graph, "bfs", 2, workers=4, **kw)
    plot_timeline(seq["tasks"], "graph_timeline_sequential.png",
                  "BFS sequential task timeline")
    plot_timeline(mc["tasks"], "graph_timeline_multicore.png",
                  "BFS multicore task timeline (4 workers)")
    dk = run_distributed(graph, "bfs", 2, workers=4, **kw)
    plot_timeline(dk["tasks"], "graph_timeline_distributed.png",
                  "BFS Dask task timeline (4 workers)")
    outputs = ["graph_timeline_sequential.png", "graph_timeline_multicore.png",
               "graph_timeline_distributed.png"]
    if os.path.exists(csv_path):
        present = {r["algorithm"] for r in _read_rows(csv_path)}
        for algorithm in ALGORITHMS:
            if algorithm in present:
                plot_execution_time(csv_path, algorithm)
                plot_speedup(csv_path, algorithm)
                plot_chunk_size(csv_path, algorithm)
                outputs += [f"graph_{algorithm}_{name}.png" for name in
                            ("execution_time", "speedup", "chunk_size")]
        plot_density(csv_path)
        plot_overhead(csv_path)
        outputs += ["graph_density.png", "graph_overhead.png"]
    print("saved " + ", ".join(outputs))


if __name__ == "__main__":
    main()

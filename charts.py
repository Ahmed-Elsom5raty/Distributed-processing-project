"""Create task timelines and benchmark comparison charts."""
import csv
import os

import matplotlib.pyplot as plt

from kmeans.data import generate_data, init_centers
from kmeans.multicore import run_multicore
from kmeans.sequential import run_sequential


def _read_rows(csv_path):
    with open(csv_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# fixed settings, so that only the thing being compared changes
BASE_K = 5
BASE_CHUNK = 10_000


def _base_rows(csv_path):
    """Rows sharing one (K, chunk size), without static scheduling runs."""
    rows = [r for r in _read_rows(csv_path) if r["scheduling"] != "static"]
    pairs = [(int(r["k"]), int(r["chunk_size"])) for r in rows]
    base = (BASE_K, BASE_CHUNK)
    if base not in pairs:  # e.g. --quick runs: use the most common pair
        base = max(set(pairs), key=pairs.count)
    return [r for r, pair in zip(rows, pairs) if pair == base]


def _settings(rows):
    return f"K={rows[0]['k']}, chunk size={int(rows[0]['chunk_size']):,}"


def plot_timeline(tasks, path="timeline.png", title="Worker task timeline"):
    workers = sorted({t["worker_id"] for t in tasks})
    if not tasks:
        raise ValueError("tasks must contain at least one task")
    t0 = min(t["start"] for t in tasks)
    fig, ax = plt.subplots(figsize=(10, 1.5 + 0.6 * len(workers)))
    for task in tasks:
        color = "red" if task["status"] != "done" else (
            "tab:blue" if task["iteration"] % 2 else "tab:orange")
        ax.barh(workers.index(task["worker_id"]), task["end"] - task["start"],
                left=task["start"] - t0, color=color,
                edgecolor="black", linewidth=0.3)
    ax.set_yticks(range(len(workers)), [f"worker {pid}" for pid in workers])
    ax.set_xlabel("time (seconds)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_execution_time(csv_path="results.csv", path="execution_time.png"):
    rows = _base_rows(csv_path)
    sizes = sorted({int(r["n"]) for r in rows})
    modes = list(dict.fromkeys(r["mode"] for r in rows))
    # For each mode and size, show its fastest measured configuration.
    values = {(mode, n): min(float(r["time_sec"]) for r in rows
                             if r["mode"] == mode and int(r["n"]) == n)
              for mode in modes for n in sizes
              if any(r["mode"] == mode and int(r["n"]) == n for r in rows)}
    width = 0.8 / max(1, len(modes))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for idx, mode in enumerate(modes):
        present = [(i, values[(mode, n)]) for i, n in enumerate(sizes)
                   if (mode, n) in values]
        ax.bar([i + (idx - (len(modes)-1)/2) * width for i, _ in present],
               [v for _, v in present], width, label=mode)
    ax.set_xticks(range(len(sizes)), [f"{n:,}" for n in sizes])
    ax.set_xlabel("dataset size (points)")
    ax.set_ylabel("time (seconds)")
    ax.set_yscale("log")
    ax.set_title(f"Execution time by mode ({_settings(rows)})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_speedup(csv_path="results.csv", path="speedup.png"):
    rows = _base_rows(csv_path)
    sizes = sorted({int(r["n"]) for r in rows})
    modes = [mode for mode in dict.fromkeys(r["mode"] for r in rows)
             if mode != "sequential"]
    fig, (ax_speed, ax_eff) = plt.subplots(1, 2, figsize=(12, 4.5))
    for mode in modes:
        for n in sizes:
            seqs = [float(r["time_sec"]) for r in rows
                    if r["mode"] == "sequential" and int(r["n"]) == n]
            candidates = [r for r in rows if r["mode"] == mode and int(r["n"]) == n]
            if not seqs or not candidates:
                continue
            baseline = min(seqs)
            groups = {}
            for row in candidates:
                workers = int(row["workers"])
                groups.setdefault(workers, []).append(float(row["time_sec"]))
            worker_counts = sorted(groups)
            speed = [baseline / min(groups[w]) for w in worker_counts]
            efficiency = [s / w for s, w in zip(speed, worker_counts)]
            label = f"{mode}, n={n:,}"
            ax_speed.plot(worker_counts, speed, marker="o", label=label)
            ax_eff.plot(worker_counts, efficiency, marker="o", label=label)
    xs = sorted({int(r["workers"]) for r in rows if r["mode"] != "sequential"})
    if xs:
        ax_speed.plot(xs, xs, "k--", label="ideal")
        ax_eff.axhline(1, color="black", linestyle="--", label="ideal")
    for ax, ylabel, title in ((ax_speed, "speedup", "Speedup S(n)=T_seq/T(n)"),
                              (ax_eff, "efficiency", "Efficiency E(n)=S(n)/workers")):
        ax.set_xlabel("workers")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xticks(xs)
        ax.legend(fontsize="small")
    fig.suptitle(_settings(rows))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_chunk_size(csv_path="results.csv", path="chunk_size.png"):
    rows = [r for r in _read_rows(csv_path)
            if int(r["n"]) == 100_000 and int(r["k"]) == 5]
    # compare parallel runs at one worker count only (the largest)
    most = max((int(r["workers"]) for r in rows), default=1)
    rows = [r for r in rows
            if r["mode"] == "sequential" or int(r["workers"]) == most]
    series = {}
    for row in rows:
        label = row["mode"]
        if row["mode"] != "sequential":
            label += f" ({row['scheduling']})"
        series.setdefault(label, {})[int(row["chunk_size"])] = float(row["time_sec"])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, points in series.items():
        sizes = sorted(points)
        ax.plot(sizes, [points[s] for s in sizes], marker="o", label=label)
    sizes = sorted({int(r["chunk_size"]) for r in rows})
    ax.set_xscale("log")
    ax.set_xticks(sizes, [f"{size:,}" for size in sizes])
    ax.set_xlabel("chunk size")
    ax.set_ylabel("time (seconds)")
    ax.set_title("Execution time by chunk size (n=100,000, K=5)")
    if series:
        ax.legend()
    else:
        ax.text(0.5, 0.5, "No n=100,000, K=5 chunk-size rows in results.csv",
                ha="center", va="center", transform=ax.transAxes)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    X = generate_data(100_000)
    init = init_centers(X, 5)
    seq = run_sequential(X, init, 10_000, max_iter=3)
    mc = run_multicore(X, init, 10_000, workers=4, max_iter=3)
    plot_timeline(seq["tasks"], "timeline_sequential.png", "Sequential task timeline")
    plot_timeline(mc["tasks"], "timeline_multicore.png", "Multicore task timeline (4 workers)")
    outputs = ["timeline_sequential.png", "timeline_multicore.png"]
    if os.path.exists("results.csv"):
        plot_execution_time()
        plot_speedup()
        plot_chunk_size()
        outputs += ["execution_time.png", "speedup.png", "chunk_size.png"]
    print("saved " + ", ".join(outputs))


if __name__ == "__main__":
    main()

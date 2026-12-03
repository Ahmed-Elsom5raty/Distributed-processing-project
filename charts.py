import csv

import matplotlib.pyplot as plt

from kmeans.data import generate_data, init_centers
from kmeans.sequential import run_sequential


def plot_timeline(tasks, path="timeline.png"):
    # one row per worker, one bar per task
    workers = sorted({t["worker_id"] for t in tasks})
    t0 = min(t["start"] for t in tasks)
    fig, ax = plt.subplots(figsize=(10, 1.5 + 0.6 * len(workers)))
    for t in tasks:
        if t["status"] != "done":
            color = "red"
        else:
            color = "tab:blue" if t["iteration"] % 2 else "tab:orange"
        ax.barh(workers.index(t["worker_id"]), t["end"] - t["start"],
                left=t["start"] - t0, color=color,
                edgecolor="black", linewidth=0.3)
    ax.set_yticks(range(len(workers)), [f"worker {w}" for w in workers])
    ax.set_xlabel("time (seconds)")
    ax.set_title("Worker timeline (colors alternate by iteration)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_chunk_size(csv_path="results.csv", path="chunk_size.png"):
    # uses the chunk size experiment rows (n=100000, k=5)
    with open(csv_path) as f:
        rows = [r for r in csv.DictReader(f)
                if r["n"] == "100000" and r["k"] == "5"]
    times = {}
    for r in rows:
        times[int(r["chunk_size"])] = float(r["time_sec"])
    sizes = sorted(times)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(sizes, [times[s] for s in sizes], marker="o", label="sequential")
    ax.set_xscale("log")
    ax.set_xticks(sizes, [f"{s:,}" for s in sizes])
    ax.set_xlabel("chunk size")
    ax.set_ylabel("time (seconds)")
    ax.set_title("Effect of chunk size (n=100,000, K=5)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    X = generate_data(100_000)
    result = run_sequential(X, init_centers(X, 5), 10_000, max_iter=3)
    plot_timeline(result["tasks"])
    plot_chunk_size()
    print("saved timeline.png and chunk_size.png")


if __name__ == "__main__":
    main()
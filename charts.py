
"""Create task timelines and benchmark comparison charts."""
import csv
import os

import matplotlib.pyplot as plt

from kmeans.data import generate_data, init_centers
from kmeans.multicore import run_multicore
from kmeans.sequential import run_sequential
from kmeans.distributed import run_distributed


def _read_rows(csv_path):
    with open(csv_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# Fixed settings, so that only the thing being compared changes
BASE_K = 5
BASE_CHUNK = 10_000


def _base_rows(csv_path):
    """Select rows sharing the same K and chunk size."""
    rows = _read_rows(csv_path)

    if not rows:
        raise ValueError(f"No benchmark data found in {csv_path}")

    pairs = [(int(r["k"]), int(r["chunk_size"])) for r in rows]
    base = (BASE_K, BASE_CHUNK)

    if base not in pairs:
        base = max(set(pairs), key=pairs.count)

    return [
        r for r, pair in zip(rows, pairs)
        if pair == base
    ]


def _settings(rows):
    return (
        f"K={rows[0]['k']}, "
        f"chunk size={int(rows[0]['chunk_size']):,}"
    )


def _mode_label(row):
    """Create a readable label for each execution configuration."""
    mode = row["mode"]

    if mode == "sequential":
        return "Sequential"

    scheduling = row["scheduling"]

    if mode == "multicore":
        return f"Multi-core ({scheduling})"

    if mode == "dask":
        return f"Dask ({scheduling})"

    return mode


def plot_timeline(tasks, path="timeline.png",
                  title="Worker task timeline"):
    if not tasks:
        raise ValueError("tasks must contain at least one task")

    workers = sorted({t["worker_id"] for t in tasks})
    t0 = min(t["start"] for t in tasks)

    fig, ax = plt.subplots(
        figsize=(10, 1.5 + 0.6 * len(workers))
    )

    for task in tasks:
        color = (
            "red" if task["status"] != "done"
            else (
                "tab:blue"
                if task["iteration"] % 2
                else "tab:orange"
            )
        )

        ax.barh(
            workers.index(task["worker_id"]),
            task["end"] - task["start"],
            left=task["start"] - t0,
            color=color,
            edgecolor="black",
            linewidth=0.3
        )

    ax.set_yticks(
        range(len(workers)),
        [f"worker {pid}" for pid in workers]
    )

    ax.set_xlabel("time (seconds)")
    ax.set_ylabel("Worker")
    ax.set_title(title)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_execution_time(
    csv_path="results.csv",
    path="execution_time.png"
):
    rows = _base_rows(csv_path)

    sizes = sorted({int(r["n"]) for r in rows})

    labels = list(dict.fromkeys(
        _mode_label(r) for r in rows
    ))

    # Select the fastest measured configuration
    values = {}

    for label in labels:
        for n in sizes:
            candidates = [
                float(r["time_sec"])
                for r in rows
                if _mode_label(r) == label
                and int(r["n"]) == n
            ]

            if candidates:
                values[(label, n)] = min(candidates)

    width = 0.8 / max(1, len(labels))

    fig, ax = plt.subplots(figsize=(10, 5))

    for idx, label in enumerate(labels):
        present = [
            (i, values[(label, n)])
            for i, n in enumerate(sizes)
            if (label, n) in values
        ]

        ax.bar(
            [
                i + (idx - (len(labels) - 1) / 2) * width
                for i, _ in present
            ],
            [v for _, v in present],
            width,
            label=label
        )

    ax.set_xticks(
        range(len(sizes)),
        [f"{n:,}" for n in sizes]
    )

    ax.set_xlabel("Dataset size (points)")
    ax.set_ylabel("Time (seconds)")
    ax.set_yscale("log")
    ax.set_title(
        f"Execution Time Comparison ({_settings(rows)})"
    )
    ax.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_speedup(
    csv_path="results.csv",
    path="speedup.png"
):
    rows = _base_rows(csv_path)

    sizes = sorted({int(r["n"]) for r in rows})

    labels = list(dict.fromkeys(
        _mode_label(r)
        for r in rows
        if r["mode"] != "sequential"
    ))

    fig, (ax_speed, ax_eff) = plt.subplots(
        1, 2, figsize=(13, 5)
    )

    for label in labels:
        for n in sizes:

            seqs = [
                float(r["time_sec"])
                for r in rows
                if r["mode"] == "sequential"
                and int(r["n"]) == n
            ]

            candidates = [
                r for r in rows
                if _mode_label(r) == label
                and int(r["n"]) == n
            ]

            if not seqs or not candidates:
                continue

            baseline = min(seqs)

            groups = {}

            for row in candidates:
                workers = int(row["workers"])
                groups.setdefault(workers, []).append(
                    float(row["time_sec"])
                )

            worker_counts = sorted(groups)

            speed = [
                baseline / min(groups[w])
                for w in worker_counts
            ]

            efficiency = [
                s / w
                for s, w in zip(speed, worker_counts)
            ]

            series_label = f"{label}, n={n:,}"

            ax_speed.plot(
                worker_counts,
                speed,
                marker="o",
                label=series_label
            )

            ax_eff.plot(
                worker_counts,
                efficiency,
                marker="o",
                label=series_label
            )

    xs = sorted({
        int(r["workers"])
        for r in rows
        if r["mode"] != "sequential"
    })

    if xs:
        ax_speed.plot(
            xs, xs, "k--", label="Ideal speedup"
        )

        ax_eff.axhline(
            1,
            color="black",
            linestyle="--",
            label="Ideal efficiency"
        )

    for ax, ylabel, title in (
        (
            ax_speed,
            "Speedup",
            "Speedup: T sequential / T parallel"
        ),
        (
            ax_eff,
            "Efficiency",
            "Efficiency: Speedup / Workers"
        )
    ):
        ax.set_xlabel("Number of workers")
        ax.set_ylabel(ylabel)
        ax.set_title(title)

        if xs:
            ax.set_xticks(xs)

        ax.legend(fontsize="small")

    fig.suptitle(_settings(rows))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_chunk_size(
    csv_path="results.csv",
    path="chunk_size.png"
):
    rows = [
        r for r in _read_rows(csv_path)
        if int(r["n"]) == 100_000
        and int(r["k"]) == 5
    ]

    if not rows:
        print("Skipping chunk size chart: no matching data.")
        return

    # Compare parallel runs at the largest worker count
    most = max(
        int(r["workers"])
        for r in rows
        if r["mode"] != "sequential"
    ) if any(r["mode"] != "sequential" for r in rows) else 1

    rows = [
        r for r in rows
        if r["mode"] == "sequential"
        or int(r["workers"]) == most
    ]

    series = {}

    for row in rows:
        label = _mode_label(row)
        chunk = int(row["chunk_size"])
        time_sec = float(row["time_sec"])

        # Keep the fastest time if duplicate configurations exist
        series.setdefault(label, {})

        if (
            chunk not in series[label]
            or time_sec < series[label][chunk]
        ):
            series[label][chunk] = time_sec

    fig, ax = plt.subplots(figsize=(10, 5))

    for label, points in series.items():
        sizes = sorted(points)

        ax.plot(
            sizes,
            [points[s] for s in sizes],
            marker="o",
            label=label
        )

    sizes = sorted({
        int(r["chunk_size"])
        for r in rows
    })

    ax.set_xscale("log")
    ax.set_xticks(
        sizes,
        [f"{size:,}" for size in sizes]
    )

    ax.set_xlabel("Chunk size")
    ax.set_ylabel("Time (seconds)")
    ax.set_title(
        "Execution Time by Chunk Size (n=100,000, K=5)"
    )

    if series:
        ax.legend()
    else:
        ax.text(
            0.5, 0.5,
            "No matching chunk-size data",
            ha="center",
            va="center",
            transform=ax.transAxes
        )

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    # Generate the same dataset and initial centers for all modes
    X = generate_data(100_000, k=5)
    init = init_centers(X, 5)

    chunk_size = 10_000
    workers = 4

    print("Running Sequential...")
    seq = run_sequential(
        X, init, chunk_size, max_iter=3
    )

    print("Running Multi-core...")
    mc = run_multicore(
        X, init, chunk_size,
        workers=workers,
        max_iter=3
    )

    print("Running Dask Dynamic...")
    dask_dynamic = run_distributed(
        X, init, chunk_size,
        workers=workers,
        scheduling="dynamic",
        max_iter=3
    )

    print("Running Dask Static...")
    dask_static = run_distributed(
        X, init, chunk_size,
        workers=workers,
        scheduling="static",
        max_iter=3
    )

    # Generate task timelines
    plot_timeline(
        seq["tasks"],
        "timeline_sequential.png",
        "Sequential Task Timeline"
    )

    plot_timeline(
        mc["tasks"],
        "timeline_multicore.png",
        "Multi-core Task Timeline"
    )

    plot_timeline(
        dask_dynamic["tasks"],
        "timeline_dask_dynamic.png",
        "Dask Dynamic Task Timeline"
    )

    plot_timeline(
        dask_static["tasks"],
        "timeline_dask_static.png",
        "Dask Static Task Timeline"
    )

    outputs = [
        "timeline_sequential.png",
        "timeline_multicore.png",
        "timeline_dask_dynamic.png",
        "timeline_dask_static.png"
    ]

    # Generate benchmark comparison charts
    if os.path.exists("results.csv"):
        plot_execution_time()
        plot_speedup()
        plot_chunk_size()

        outputs += [
            "execution_time.png",
            "speedup.png",
            "chunk_size.png"
        ]

    else:
        print(
            "results.csv not found. "
            "Benchmark comparison charts were skipped."
        )

    print("\nSaved charts:")
    for output in outputs:
        print("-", output)


if __name__ == "__main__":
    main()

"""Pure matplotlib chart builders. No Qt imports in this module."""
import math

import numpy as np
from matplotlib.figure import Figure

from .theme import mode_color

MODES = ("sequential", "multicore", "distributed")


def _figure(theme, figsize=(6.0, 3.9), dpi=100):
    fig = Figure(figsize=figsize, dpi=dpi)
    fig.patch.set_facecolor(theme.panel)
    return fig


def _style_axes(ax, theme):
    ax.set_facecolor(theme.panel)
    ax.tick_params(colors=theme.muted, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color(theme.border)
    ax.grid(True, color=theme.grid, linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    ax.title.set_color(theme.text)
    ax.xaxis.label.set_color(theme.text)
    ax.yaxis.label.set_color(theme.text)


def _empty(theme, message, figsize=(6.0, 3.9)):
    fig = _figure(theme, figsize)
    ax = fig.add_subplot(111)
    _style_axes(ax, theme)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.text(0.5, 0.55, message, ha="center", va="center",
            color=theme.muted, fontsize=10, wrap=True,
            transform=ax.transAxes)
    ax.text(0.5, 0.40, "Run a study preset on the Configure screen.",
            ha="center", va="center", color=theme.muted, fontsize=8,
            transform=ax.transAxes)
    _layout(fig)
    return fig


def _layout(fig):
    # subplots_adjust is far cheaper than tight_layout on every redraw
    fig.subplots_adjust(left=0.11, right=0.97, top=0.86, bottom=0.19,
                        wspace=0.30, hspace=0.42)


def _finish(fig):
    _layout(fig)
    return fig


def _usable(records):
    return [r for r in records or [] if r.get("avg_time") is not None]


def execution_time(records, theme):
    records = _usable(records)
    if not records:
        return _empty(theme, "No execution-time data yet")
    sizes = sorted({r.get("n") for r in records if r.get("n")})
    if not sizes:
        return _empty(theme, "No dataset sizes in the history")
    modes = [m for m in MODES if any(r.get("mode") == m for r in records)]
    fig = _figure(theme, (6.4, 3.9))
    ax = fig.add_subplot(111)
    _style_axes(ax, theme)
    width = 0.8 / max(1, len(modes))
    xs = np.arange(len(sizes))
    high, low = 0.0, float("inf")
    for index, mode in enumerate(modes):
        means, errors, present = [], [], []
        for size in sizes:
            group = [r for r in records
                     if r.get("n") == size and r.get("mode") == mode]
            if group:
                mean = float(np.mean([r["avg_time"] for r in group]))
                lo = float(np.min([r.get("min_time", mean) for r in group]))
                hi = float(np.max([r.get("max_time", mean) for r in group]))
                means.append(mean)
                errors.append([max(0.0, mean - lo), max(0.0, hi - mean)])
                present.append(True)
                high = max(high, hi)
                if mean > 0:
                    low = min(low, mean)
            else:
                means.append(0.0)
                errors.append([0.0, 0.0])
                present.append(False)
        positions = xs + (index - (len(modes) - 1) / 2) * width
        values = [m if p else np.nan for m, p in zip(means, present)]
        err = np.array(errors).T if present else None
        ax.bar(positions, values, width=width * 0.92,
               color=mode_color(theme, mode), label=mode,
               yerr=err, capsize=2,
               error_kw={"elinewidth": 0.8, "ecolor": theme.muted})
    ax.set_xticks(xs)
    ax.set_xticklabels([_fmt_size(s) for s in sizes])
    ax.set_xlabel("Dataset size")
    ax.set_ylabel("Time (s)")
    ax.set_title("Execution time by mode")
    if low < float("inf") and high > 0 and high / max(low, 1e-9) > 10:
        ax.set_yscale("log")
    ax.legend(fontsize=8, ncol=len(modes), loc="upper right")
    return _finish(fig)


def speedup_efficiency(records, theme):
    records = [r for r in _usable(records)
               if r.get("speedup") and r.get("mode") != "sequential"]
    if not records:
        return _empty(theme, "No speedup data yet")
    groups = {}
    for record in records:
        key = (record.get("mode"), record.get("n"))
        groups.setdefault(key, {})[record.get("workers")] = record
    fig = _figure(theme, (7.2, 3.6))
    ax_s = fig.add_subplot(121)
    ax_e = fig.add_subplot(122)
    for ax in (ax_s, ax_e):
        _style_axes(ax, theme)
    max_workers = 1
    for (mode, size), by_workers in sorted(groups.items(),
                                           key=lambda kv: str(kv[0])):
        workers = sorted(by_workers)
        max_workers = max(max_workers, max(workers))
        speedups = [by_workers[w]["speedup"] for w in workers]
        efficiencies = [by_workers[w].get("efficiency") or 0 for w in workers]
        color = mode_color(theme, mode)
        label = f"{mode} n={_fmt_size(size)}"
        ax_s.plot(workers, speedups, marker="o", ms=3, lw=1.4,
                  color=color, label=label)
        ax_e.plot(workers, efficiencies, marker="o", ms=3, lw=1.4,
                  color=color, label=label)
    ideal = np.arange(1, max_workers + 1)
    ax_s.plot(ideal, ideal, "--", color=theme.muted, lw=1,
              label="ideal S=n")
    ax_e.plot(ideal, np.ones_like(ideal), "--", color=theme.muted, lw=1,
              label="ideal E=1")
    ax_s.set_xlabel("Workers")
    ax_s.set_ylabel("Speedup")
    ax_s.set_title("Speedup")
    ax_e.set_xlabel("Workers")
    ax_e.set_ylabel("Efficiency")
    ax_e.set_title("Efficiency")
    ax_s.legend(fontsize=6)
    return _finish(fig)


def chunk_size(records, theme):
    records = [r for r in _usable(records) if r.get("chunk_size")]
    if not records:
        return _empty(theme, "No chunk-size data yet")
    groups = {}
    for record in records:
        scheduling = (record.get("scheduling")
                      if record.get("mode") != "sequential" else "")
        key = (record.get("mode"), scheduling)
        groups.setdefault(key, {})[record["chunk_size"]] = record
    fig = _figure(theme, (6.4, 3.9))
    ax = fig.add_subplot(111)
    _style_axes(ax, theme)
    for (mode, scheduling), by_chunk in sorted(groups.items(),
                                               key=lambda kv: str(kv[0])):
        chunks = sorted(by_chunk)
        times = [by_chunk[c]["avg_time"] for c in chunks]
        label = mode if not scheduling else f"{mode} ({scheduling})"
        ax.plot(chunks, times, marker="o", ms=3, lw=1.4,
                color=mode_color(theme, mode), label=label,
                linestyle="--" if scheduling == "static" else "-")
    ax.set_xscale("log")
    ax.set_xlabel("Chunk size")
    ax.set_ylabel("Time (s)")
    ax.set_title("Effect of chunk size")
    ax.legend(fontsize=7)
    return _finish(fig)


def worker_timeline(entries, theme):
    """entries: [{"label", "tasks", "events"}]. One or two for comparison."""
    import matplotlib.patches as mpatches
    entries = [e for e in entries or [] if e.get("tasks")]
    if not entries:
        return _empty(theme, "Select a run with a task log to see its timeline")
    t0 = min(task["start"] for e in entries for task in e["tasks"])
    fig = _figure(theme, (7.4, 4.2))
    ax = fig.add_subplot(111)
    _style_axes(ax, theme)
    all_iterations = sorted({task.get("iteration", 0)
                             for e in entries for task in e["tasks"]})
    cmap = _iteration_colors(all_iterations, theme)
    yticks, ylabels = [], []
    row = 0
    kill_lines = []
    for entry_index, entry in enumerate(entries):
        tasks = entry["tasks"]
        workers = sorted({task["worker_id"] for task in tasks})
        if len(entries) > 1:
            ylabels.append(entry.get("label", f"Run {entry_index + 1}"))
            yticks.append(row)
            row += 1
        for worker in workers:
            worker_tasks = [t for t in tasks if t["worker_id"] == worker]
            busy = sum(max(0.0, t["end"] - t["start"])
                       for t in worker_tasks)
            span = max(t["end"] for t in worker_tasks) - \
                min(t["start"] for t in worker_tasks)
            idle = max(0.0, 1.0 - busy / span) * 100 if span > 0 else 0.0
            for task in worker_tasks:
                start = task["start"] - t0
                width = max(1e-4, task["end"] - task["start"])
                failed = task.get("status") == "failed"
                color = theme.failure if failed else cmap.get(
                    task.get("iteration", 0), theme.accent)
                ax.barh(row, width, left=start, height=0.72, color=color,
                        edgecolor=theme.panel, linewidth=0.4)
            yticks.append(row)
            ylabels.append(f"w{worker}\nbusy {busy:.2f}s\nidle {idle:.0f}%")
            row += 1
        for event in entry.get("events") or []:
            if event.get("event") in ("worker_killed", "failure_detected"):
                kill_lines.append(event.get("time", t0) - t0)
        if len(entries) > 1:
            row += 1
    for kill_time in kill_lines:
        ax.axvline(kill_time, color=theme.failure, linestyle="--", lw=1.1,
                   alpha=0.8)
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=6)
    ax.invert_yaxis()
    ax.set_xlabel("Time since run start (s)")
    handles = [mpatches.Patch(color=cmap[i], label=f"Iter {i}")
               for i in all_iterations[:8]]
    handles.append(mpatches.Patch(color=theme.failure, label="failed"))
    ax.legend(handles=handles, fontsize=6, ncol=min(5, len(handles)),
              loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False)
    return _finish(fig)


def _iteration_colors(iterations, theme):
    import matplotlib
    cmap = matplotlib.colormaps.get_cmap("viridis")
    if not iterations:
        return {}
    count = max(1, len(iterations) - 1)
    return {value: cmap(index / count)
            for index, value in enumerate(iterations)}


def kmeans_quality(records, theme):
    records = [r for r in records or [] if r.get("problem") == "kmeans"
               and r.get("quality") is not None]
    if not records:
        return _empty(theme, "No K-Means quality data yet")
    ks = sorted({r.get("k") for r in records if r.get("k")})
    fig = _figure(theme, (7.0, 3.6))
    ax_q = fig.add_subplot(121)
    ax_i = fig.add_subplot(122)
    for ax in (ax_q, ax_i):
        _style_axes(ax, theme)
    for mode in [m for m in MODES if any(r.get("mode") == m for r in records)]:
        for size in sorted({r.get("n") for r in records
                            if r.get("mode") == mode}):
            group = sorted([r for r in records if r.get("mode") == mode
                            and r.get("n") == size], key=lambda r: r.get("k"))
            if not group:
                continue
            label = f"{mode} n={_fmt_size(size)}"
            ax_q.plot([r.get("k") for r in group],
                      [r.get("quality") for r in group], marker="o", ms=3,
                      lw=1.3, color=mode_color(theme, mode), label=label)
            ax_i.plot([r.get("k") for r in group],
                      [r.get("iterations", 0) for r in group], marker="o",
                      ms=3, lw=1.3, color=mode_color(theme, mode))
    ax_q.set_xlabel("K")
    ax_q.set_ylabel("SSE")
    ax_q.set_title("Clustering quality")
    ax_q.legend(fontsize=6)
    ax_i.set_xlabel("K")
    ax_i.set_ylabel("Iterations")
    ax_i.set_title("Iterations to converge")
    return _finish(fig)


def density(records, theme):
    records = [r for r in _usable(records) if r.get("problem") == "graph"
               and r.get("avg_degree")]
    if not records:
        return _empty(theme, "No graph density data yet")
    fig = _figure(theme, (6.4, 3.9))
    ax = fig.add_subplot(111)
    _style_axes(ax, theme)
    for mode in [m for m in MODES if any(r.get("mode") == m for r in records)]:
        for algorithm in sorted({r.get("algorithm") for r in records
                                 if r.get("mode") == mode}):
            group = sorted([r for r in records if r.get("mode") == mode
                            and r.get("algorithm") == algorithm],
                           key=lambda r: r.get("avg_degree"))
            ax.plot([r.get("avg_degree") for r in group],
                    [r.get("avg_time") for r in group], marker="o", ms=3,
                    lw=1.3, color=mode_color(theme, mode),
                    label=f"{mode} {algorithm}")
    ax.set_xlabel("Average degree")
    ax.set_ylabel("Time (s)")
    ax.set_title("Time vs graph density")
    ax.legend(fontsize=6)
    return _finish(fig)


def chunk_effects(records, theme):
    records = [r for r in _usable(records) if r.get("chunk_size")]
    if not records:
        return _empty(theme, "No chunk-size data yet")
    fig = _figure(theme, (7.0, 5.2))
    axes = [fig.add_subplot(221 + i) for i in range(4)]
    for ax in axes:
        _style_axes(ax, theme)
    groups = {}
    for record in records:
        key = (record.get("mode"), record.get("scheduling")
               if record.get("mode") != "sequential" else "")
        groups.setdefault(key, {})[record["chunk_size"]] = record
    specs = [("tasks", "Tasks", 0), ("peak_ram_mb", "Peak RAM (MB)", 1),
             ("utilization", "Utilization %", 2), ("overhead", "Overhead (s)", 3)]
    for (mode, scheduling), by_chunk in groups.items():
        chunks = sorted(by_chunk)
        label = mode if not scheduling else f"{mode} ({scheduling})"
        for key, _, ax_index in specs:
            axes[ax_index].plot(
                chunks, [by_chunk[c].get(key) or 0 for c in chunks],
                marker="o", ms=2.5, lw=1.2, color=mode_color(theme, mode),
                label=label,
                linestyle="--" if scheduling == "static" else "-")
    for ax, (_, title, _) in zip(axes, specs):
        ax.set_xscale("log")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Chunk")
    axes[0].legend(fontsize=5)
    return _finish(fig)


def scalability(records, theme):
    records = [r for r in _usable(records)
               if r.get("speedup") and r.get("mode") != "sequential"]
    if not records:
        return _empty(theme, "No scalability data yet")
    fig = _figure(theme, (6.6, 4.0))
    ax = fig.add_subplot(111)
    _style_axes(ax, theme)
    groups = {}
    for record in records:
        key = (record.get("mode"), record.get("n"))
        groups.setdefault(key, {})[record.get("workers")] = record
    for (mode, size), by_workers in sorted(groups.items(),
                                           key=lambda kv: str(kv[0])):
        workers = sorted(by_workers)
        ax.plot(workers, [by_workers[w]["speedup"] for w in workers],
                marker="o", ms=3, lw=1.3, color=mode_color(theme, mode),
                label=f"{mode} n={_fmt_size(size)}")
    max_workers = max((max(v) for v in groups.values()), default=1)
    ax.plot(range(1, max_workers + 1), range(1, max_workers + 1), "--",
            color=theme.muted, lw=1, label="ideal")
    ax.set_xlabel("Workers")
    ax.set_ylabel("Speedup")
    ax.set_title("Scalability")
    ax.legend(fontsize=6)
    return _finish(fig)


def live_resources(samples, theme):
    """samples: [{"time", "cpu_percent", "ram_mb"}]."""
    if not samples:
        return _empty(theme, "Waiting for CPU and RAM samples...")
    times = [s["time"] for s in samples]
    fig = _figure(theme, (7.0, 3.6))
    ax_cpu = fig.add_subplot(211)
    ax_ram = fig.add_subplot(212, sharex=ax_cpu)
    for ax in (ax_cpu, ax_ram):
        _style_axes(ax, theme)
    ax_cpu.plot(times, [s["cpu_percent"] for s in samples],
                color=theme.accent, lw=1.4)
    ax_cpu.set_ylim(0, 100)
    ax_cpu.set_title("CPU %")
    ax_cpu.tick_params(labelbottom=False)
    ax_ram.plot(times, [s["ram_mb"] for s in samples],
                color=theme.mode_colors["distributed"], lw=1.4)
    ax_ram.set_title("RAM (MB)")
    ax_ram.set_xlabel("Elapsed (s)")
    return _finish(fig)


def _fmt_size(value):
    if value is None:
        return "?"
    try:
        value = int(value)
    except (TypeError, ValueError):
        return str(value)
    if value >= 1_000_000:
        return f"{value / 1_000_000:g}M"
    if value >= 1_000:
        return f"{value / 1_000:g}k"
    return str(value)

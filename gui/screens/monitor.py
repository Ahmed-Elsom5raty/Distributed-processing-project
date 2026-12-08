"""Screen 2: live monitor (KPIs, progress, live charts, algorithm results)."""
import time

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QListWidget, QListWidgetItem, QProgressBar,
                               QPushButton, QVBoxLayout, QWidget)

from .. import charts, history
from ..engine import registry
from ..theme import mode_color
from ..widgets import (Badge, ChartCard, KpiTile, muted, section_title,
                       title_label, wrap_in_scroll_area)


def _fmt_time(seconds):
    seconds = max(0.0, float(seconds or 0))
    if seconds < 60:
        return f"{seconds:.2f}s"
    minutes, rest = divmod(seconds, 60)
    return f"{int(minutes)}m {rest:.1f}s"


class MonitorScreen(QWidget):
    stop_requested = Signal()
    kill_requested = Signal()
    open_results = Signal(str)

    def __init__(self, theme, parent=None):
        super().__init__(parent)
        self.theme = theme
        self.config = None
        self.record = None
        self.preview = None
        self.tasks = []
        self.events = []
        self.samples = []
        self.max_iter = 1
        self.total_tasks = 0
        self.iteration = 0
        self.repeat_index = 0
        self.repeat_total = 1
        self.experiment_index = 0
        self.experiment_total = 1
        self.start_time = None
        self.end_time = None
        self.running = False
        self.iterative = False
        self.kill_supported = False
        self._kill_requested = False
        self._resources_dirty = False
        self._timeline_dirty = False
        self._last_cpu = 0.0
        self._build()
        self.timer = QTimer(self)
        self.timer.setInterval(250)
        self.timer.timeout.connect(self._tick)
        self._reset_live()

    # ------------------------------------------------------------------ UI
    def _build(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        content = QWidget()
        outer.addWidget(wrap_in_scroll_area(content, min_width=760))
        root = QVBoxLayout(content)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(10)
        header = QHBoxLayout()
        header.addWidget(title_label("Live Monitor"))
        header.addStretch(1)
        self.banner = QLabel("")
        self.banner.setObjectName("Badge")
        self.banner.setVisible(False)
        header.addWidget(self.banner)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setObjectName("Danger")
        self.stop_button.clicked.connect(self.stop_requested.emit)
        self.kill_button = QPushButton("Kill worker")
        self.kill_button.setEnabled(False)
        self.kill_button.setToolTip("Available for Dask runs while tasks are "
                                    "running.")
        self.kill_button.clicked.connect(self._kill)
        header.addWidget(self.stop_button)
        header.addWidget(self.kill_button)
        root.addLayout(header)
        self.subtitle = muted("No run yet. Start an experiment on the "
                              "Configure screen.")
        root.addWidget(self.subtitle)

        kpi_grid = QGridLayout()
        kpi_grid.setSpacing(8)
        self.tiles = {}
        specs = [
            ("mode", "Mode / scheduling"), ("elapsed", "Elapsed time"),
            ("workers", "Active workers"), ("completed", "Completed tasks"),
            ("failed", "Failed tasks"), ("cpu", "CPU %"),
            ("ram", "RAM (MB)"), ("last_task", "Last task"),
            ("avg_task", "Average task"), ("max_task", "Max task"),
        ]
        for index, (key, label) in enumerate(specs):
            tile = KpiTile(label)
            self.tiles[key] = tile
            kpi_grid.addWidget(tile, index // 5, index % 5)
        root.addLayout(kpi_grid)

        progress_row = QHBoxLayout()
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setValue(0)
        self.progress.setFormat("%p%")
        progress_row.addWidget(self.progress, 1)
        self.progress_label = QLabel("")
        progress_row.addWidget(self.progress_label)
        root.addLayout(progress_row)

        charts_row = QHBoxLayout()
        self.resource_card = ChartCard("CPU / RAM", self.theme)
        self.timeline_card = ChartCard("Worker timeline", self.theme)
        self.resource_card.render(
            lambda theme: charts.live_resources(self.samples, theme),
            "Live CPU and RAM sampled while the run is going.")
        self.timeline_card.render(
            lambda theme: charts.worker_timeline(
                [{"label": "live", "tasks": self.tasks,
                  "events": self.events}], theme),
            "Which worker ran which task, and when.")
        charts_row.addWidget(self.resource_card, 1)
        charts_row.addWidget(self.timeline_card, 1)
        root.addLayout(charts_row, 1)

        algo_row = QHBoxLayout()
        self.algo_card = ChartCard("Algorithm results", self.theme)
        self.algo_card.canvas.setMinimumSize(360, 240)
        self.algo_card.render(
            lambda theme: charts.algorithm_results(self.preview, theme),
            "Cluster scatter plot (K-Means) or graph metrics plot.")
        algo_row.addWidget(self.algo_card, 2)

        self.summary_card = QFrame()
        self.summary_card.setObjectName("Card")
        summary_layout = QVBoxLayout(self.summary_card)
        summary_layout.setContentsMargins(12, 10, 12, 10)
        summary_layout.addWidget(section_title("Run summary & metrics"))
        self.summary_label = QLabel("")
        self.summary_label.setWordWrap(True)
        self.summary_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        summary_layout.addWidget(self.summary_label)
        self.correctness_badge = Badge("no reference", self.theme.muted)
        summary_layout.addWidget(self.correctness_badge)
        self.open_button = QPushButton("Open in Results")
        self.open_button.clicked.connect(self._open_results)
        summary_layout.addWidget(self.open_button)
        summary_layout.addStretch(1)
        self.summary_card.setMinimumWidth(270)
        algo_row.addWidget(self.summary_card, 1)
        root.addLayout(algo_row, 1)

        events_box = QVBoxLayout()
        events_box.addWidget(section_title("Event log"))
        self.event_list = QListWidget()
        self.event_list.setMinimumHeight(110)
        self.event_list.setMaximumHeight(180)
        events_box.addWidget(self.event_list)
        root.addLayout(events_box)
        self.summary_card.setVisible(False)
        self.stop_button.setEnabled(False)

    # -------------------------------------------------------------- state
    def _reset_live(self):
        self.tasks = []
        self.events = []
        self.samples = []
        self.preview = None
        self.iteration = 0
        self.start_time = None
        self.end_time = None
        self._kill_requested = False
        self._resources_dirty = False
        self._timeline_dirty = False
        self.progress.setValue(0)
        self.progress_label.setText("")
        for tile in self.tiles.values():
            tile.set_value("-")
        self.event_list.clear()
        self.banner.setVisible(False)
        self.summary_card.setVisible(False)
        self.kill_button.setEnabled(False)
        self.algo_card.render(
            lambda theme: charts.algorithm_results(None, theme),
            "Cluster scatter plot (K-Means) or graph metrics plot.")

    def begin_experiment(self, index, total, config):
        self._reset_live()
        self.config = config
        self.record = None
        self.experiment_index = index
        self.experiment_total = total
        if config["problem"] == "kmeans":
            self.iterative = True
            self.max_iter = max(1, int(config["kmeans"]["max_iter"]))
        elif config["graph"]["algorithm"] == "pagerank":
            self.iterative = True
            self.max_iter = max(1, int(config["graph"]["max_iter"]))
        else:
            self.iterative = False
            self.max_iter = 1
        self.total_tasks = max(1, registry.total_tasks(config))
        self.kill_supported = (
            config["mode"] == "distributed"
            and (config.get("fake") or registry.supports(
                config["problem"], "distributed", "controller",
                config["graph"]["algorithm"]
                if config["problem"] == "graph" else None)))
        mode = config["mode"]
        scheduling = (config["execution"]["scheduling"]
                      if mode != "sequential" else "sequential")
        self.tiles["mode"].set_value(f"{mode} / {scheduling}",
                                     mode_color(self.theme, mode))
        label = f"Experiment {index} of {total} \u2022 "
        label += registry.describe(config)
        self.subtitle.setText(label)
        self.stop_button.setEnabled(True)
        self.kill_button.setToolTip(
            "Kill the busiest Dask worker." if self.kill_supported else
            "Killing a worker is not supported by this engine/mode.")
        self.running = True
        self.start_time = time.time()
        self.end_time = None
        self.timer.start()

    def begin_repeat(self, index, total):
        self.repeat_index = index
        self.repeat_total = total
        self.tasks = []
        self.events = []
        self.samples = []
        self.preview = None
        self.iteration = 0
        self.start_time = time.time()
        self.end_time = None
        self._kill_requested = False
        self._resources_dirty = True
        self._timeline_dirty = True
        self.progress.setValue(0)
        self.event_list.clear()
        self.banner.setVisible(False)
        self.summary_card.setVisible(False)
        self._refresh_subtitle()

    def _refresh_subtitle(self):
        if not self.config:
            return
        text = (f"Experiment {self.experiment_index} of "
                f"{self.experiment_total} \u2022 "
                f"repetition {self.repeat_index + 1} of {self.repeat_total}"
                f" \u2022 {registry.describe(self.config)}")
        self.subtitle.setText(text)

    def add_task(self, record):
        self.tasks.append(record)
        self._timeline_dirty = True
        self._update_task_kpis()

    def add_sample(self, sample):
        if not self.running:
            return
        cpu = float(sample.get("cpu_percent", 0.0))
        ram = float(sample.get("ram_mb", 0.0))
        self._last_cpu = cpu
        self.samples.append({
            "time": float(sample.get("time", 0.0)),
            "cpu_percent": cpu,
            "ram_mb": ram,
        })
        self.tiles["cpu"].set_value(f"{cpu:.0f}%")
        self.tiles["ram"].set_value(f"{ram:.0f}")
        self._resources_dirty = True

    def add_event(self, event):
        self.events.append(event)
        self._timeline_dirty = True
        name = event.get("event", "")
        when = event.get("time")
        text = f"{self._clock(when)}  {name}"
        details = ", ".join(f"{k}={v}" for k, v in event.items()
                            if k not in ("time", "event"))
        if details:
            text += f"  ({details})"
        item = QListWidgetItem(text)
        if name in ("worker_killed", "failure_detected"):
            item.setForeground(QColor(self.theme.failure))
            self.banner.setText(
                f"Worker killed ({event.get('worker')}) \u2014 recovery in "
                "progress")
            self.banner.setStyleSheet(
                f"background: {self.theme.failure}22; "
                f"color: {self.theme.failure}; padding: 4px 10px; "
                "border-radius: 8px; font-weight: 700;")
            self.banner.setVisible(True)
            self.banner.adjustSize()
        elif name == "task_rescheduled":
            item.setForeground(QColor(self.theme.recovery))
            self.banner.setText("Worker killed \u2014 task recovered")
            self.banner.setStyleSheet(
                f"background: {self.theme.recovery}22; "
                f"color: {self.theme.recovery}; padding: 4px 10px; "
                "border-radius: 8px; font-weight: 700;")
            self.banner.setVisible(True)
            self.banner.adjustSize()
        elif name == "stopped":
            item.setForeground(QColor(self.theme.muted))
        else:
            item.setForeground(QColor(self.theme.text))
        self.event_list.addItem(item)
        self.event_list.scrollToBottom()

    def update_progress(self, info):
        if info.get("total_tasks"):
            self.total_tasks = max(1, int(info["total_tasks"]))
        self.iteration = int(info.get("iteration", self.iteration))
        if info.get("max_iter"):
            self.max_iter = max(1, int(info["max_iter"]))
        self._update_progress()

    # --------------------------------------------------------------- timer
    def _active_worker_count(self):
        if not self.tasks:
            return 0
        latest_iter = max((t.get("iteration", 0) for t in self.tasks),
                          default=0)
        active_ids = {t.get("worker_id") for t in self.tasks
                      if t.get("iteration", 0) == latest_iter
                      and t.get("status") == "done"}
        dead_pids = {e.get("pid") for e in self.events
                     if e.get("event") == "worker_killed"
                     and e.get("pid") is not None}
        return len(active_ids - dead_pids)

    def _tick(self):
        if not self.running:
            return
        elapsed = time.time() - (self.start_time or time.time())
        self.tiles["elapsed"].set_value(_fmt_time(elapsed))
        self._update_task_kpis()
        self._update_progress()
        if self._resources_dirty:
            self.resource_card.refresh()
            self._resources_dirty = False
        if self._timeline_dirty:
            self.timeline_card.refresh()
            self._timeline_dirty = False
        active = self._active_worker_count()
        self.tiles["workers"].set_value(active)
        can_kill = (
            self.kill_supported and self.running
            and not self._kill_requested
            and any(t.get("status") in ("done", "failed")
                    for t in self.tasks)
        )
        if can_kill:
            alive_events = [e.get("alive") for e in self.events
                            if e.get("event") == "failure_detected"
                            and e.get("alive") is not None]
            if alive_events and alive_events[-1] <= 1:
                can_kill = False
        self.kill_button.setEnabled(can_kill)

    def _update_task_kpis(self):
        durations = [max(0.0, t["end"] - t["start"]) for t in self.tasks]
        done = sum(1 for t in self.tasks if t.get("status") == "done")
        failed = sum(1 for t in self.tasks if t.get("status") == "failed")
        self.tiles["completed"].set_value(done)
        self.tiles["failed"].set_value(
            failed, self.theme.failure if failed else None)
        if durations:
            self.tiles["last_task"].set_value(f"{durations[-1]:.3f}s")
            self.tiles["avg_task"].set_value(
                f"{sum(durations) / len(durations):.3f}s")
            self.tiles["max_task"].set_value(f"{max(durations):.3f}s")

    def _update_progress(self):
        if not self.config:
            return
        if self.iterative:
            iteration = self.iteration
            if not iteration:
                iteration = max(
                    (int(t.get("iteration", 0) or 0) for t in self.tasks),
                    default=1)
            iteration = max(1, iteration)
            current = [t for t in self.tasks
                       if t.get("iteration", 0) == iteration]
            done_in_iter = len(current)
            per_iter = max(1, self.total_tasks)
            fraction = (((iteration - 1)
                         + min(1.0, done_in_iter / per_iter))
                        / self.max_iter)
            self.progress_label.setText(
                f"Iteration {iteration} / {self.max_iter}")
        else:
            done = sum(1 for t in self.tasks if t.get("status") == "done")
            total = max(self.total_tasks, done)
            fraction = done / total if total else 0.0
            self.progress_label.setText(f"{done} / {total} tasks")
        self.progress.setValue(int(max(0.0, min(1.0, fraction)) * 1000))

    # ------------------------------------------------------------- finish
    def finish_experiment(self, record, tasks=None, events=None, preview=None):
        self.running = False
        self.timer.stop()
        self.record = record
        self.preview = preview
        if tasks:
            self.tasks = tasks
        if events:
            self.events = events
        self.end_time = time.time()
        self.stop_button.setEnabled(False)
        self.kill_button.setEnabled(False)
        self.progress.setValue(1000)
        self.progress_label.setText("Finished")
        self._update_task_kpis()
        self.tiles["workers"].set_value(
            self._active_worker_count() or int(record.get("workers") or 1))
        self.resource_card.refresh()
        self.timeline_card.refresh()
        self._resources_dirty = False
        self._timeline_dirty = False
        self.algo_card.render(
            lambda theme: charts.algorithm_results(self.preview, theme),
            self._algo_subtitle(record))
        self._show_summary(record)

    def _algo_subtitle(self, record):
        if record.get("problem") == "kmeans":
            return (f"K-Means cluster scatter (K={record.get('k')}, "
                    f"n={record.get('n', 0):,})")
        alg = record.get("algorithm")
        if alg == "bfs":
            return f"BFS shortest-path & reachability ({record.get('sources')} sources)"
        if alg == "pagerank":
            return f"PageRank top nodes & rank distribution (n={record.get('n', 0):,})"
        if alg == "degree":
            return f"Degree centrality distribution & top hubs (n={record.get('n', 0):,})"
        return "Algorithm results"

    def _algorithm_metrics_lines(self, record):
        preview = self.preview or {}
        lines = []
        if record.get("problem") == "kmeans":
            if record.get("quality") is not None:
                lines.append(f"Final SSE: {record['quality']:.4f}")
            if preview.get("final_shift") is not None:
                lines.append(f"Final shift: {preview['final_shift']:.2e}")
            counts = preview.get("cluster_counts")
            if counts is not None and len(counts):
                counts = np.asarray(counts)
                non_empty = int(np.sum(counts > 0))
                lines.append(
                    f"Clusters: {non_empty}/{len(counts)} non-empty "
                    f"(min={int(counts.min()):,}, max={int(counts.max()):,})")
            return lines

        alg = record.get("algorithm")
        if alg == "bfs":
            summary = np.asarray(preview.get("summary", []))
            if summary.size:
                reached = summary[:, 0].astype(float)
                sum_d = summary[:, 1].astype(float)
                max_d = summary[:, 2].astype(float)
                n = max(1, int(preview.get("n") or record.get("n") or 1))
                avg_d = np.where(reached > 0, sum_d / np.maximum(1.0, reached), 0.0)
                lines.append(f"Sources: {len(summary)} • Graph: {n:,} nodes, "
                             f"{preview.get('edges', record.get('edges') or 0):,} edges")
                lines.append(f"Reachable: avg {np.mean(reached):.0f} "
                             f"({np.mean(reached) / n * 100:.1f}%), "
                             f"min {int(reached.min()):,}, max {int(reached.max()):,}")
                lines.append(f"Shortest path: avg {np.mean(avg_d):.2f}, "
                             f"max {int(max_d.max())} hops")
        elif alg == "pagerank":
            ranks = np.asarray(preview.get("ranks", []))
            if ranks.size:
                top_idx = np.argsort(ranks)[-3:][::-1]
                top_str = ", ".join(f"{int(i)}:{ranks[i]:.4f}" for i in top_idx)
                delta = preview.get("delta")
                delta_str = f"{delta:.2e}" if delta is not None else "-"
                lines.append(f"Final delta: {delta_str} • Rank sum: {ranks.sum():.6f}")
                lines.append(f"Rank min/mean/max: {ranks.min():.2e} / "
                             f"{ranks.mean():.2e} / {ranks.max():.4f}")
                lines.append(f"Top nodes: {top_str}")
        elif alg == "degree":
            deg = np.asarray(preview.get("degree", []))
            cent = np.asarray(preview.get("centrality", []))
            if deg.size:
                hub = int(np.argmax(deg))
                hub_cent = float(cent[hub]) if cent.size > hub else 0.0
                lines.append(f"Nodes: {len(deg):,} • Edges: "
                             f"{preview.get('edges', record.get('edges') or 0):,}")
                lines.append(f"Degree min/mean/median/max: {int(deg.min())} / "
                             f"{deg.mean():.2f} / {np.median(deg):.1f} / "
                             f"{int(deg.max())}")
                lines.append(f"Top hub: node {hub} (deg={int(deg[hub])}, "
                             f"centrality={hub_cent:.4f})")
        return lines

    def _show_summary(self, record):
        self.summary_card.setVisible(True)
        iterations = record.get("iterations", 0)
        status = ("stopped" if record.get("stopped") else
                  "converged" if record.get("converged") else "max iterations")
        lines = [
            f"Total time: {_fmt_time(record.get('avg_time'))}",
            f"Iterations: {iterations} ({status})",
            f"Workers: {record.get('workers')} \u2022 "
            f"Tasks: {record.get('tasks')} \u2022 "
            f"Failed: {record.get('failed_tasks')}",
        ]
        lines.extend(self._algorithm_metrics_lines(record))
        if record.get("speedup"):
            lines.append(f"Speedup: {record['speedup']:.2f}x \u2022 "
                         f"Efficiency: {record.get('efficiency', 0):.2f}")
        self.summary_label.setText("\n".join(lines))
        label = history.correctness_text(record)
        color = {"identical": self.theme.recovery,
                 "within tolerance": self.theme.recovery,
                 "differs": self.theme.failure}.get(
                     record.get("correct"), self.theme.muted)
        self.correctness_badge.setText(label)
        self.correctness_badge.set_color(color)

    def _open_results(self):
        if self.record:
            self.open_results.emit(self.record["id"])

    def _kill(self):
        self._kill_requested = True
        self.kill_button.setEnabled(False)
        self.kill_requested.emit()

    def study_finished(self):
        self.running = False
        self.timer.stop()
        self.stop_button.setEnabled(False)
        if not self.summary_card.isVisible():
            self.subtitle.setText("Study finished.")

    def apply_theme(self, theme):
        self.theme = theme
        self.resource_card.theme = theme
        self.timeline_card.theme = theme
        self.algo_card.theme = theme
        self.resource_card.refresh()
        self.timeline_card.refresh()
        self.algo_card.refresh()

    @staticmethod
    def _clock(when):
        try:
            return time.strftime("%H:%M:%S", time.localtime(when))
        except (TypeError, ValueError, OSError):
            return "--:--:--"

"""Screen 3: results dashboard, history table, export and PDF report."""
import traceback
from pathlib import Path

from PySide6.QtCore import (QAbstractTableModel, QModelIndex, QObject, Qt,
                            QThread, QUrl, Signal, Slot)
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QFileDialog,
                               QFrame, QGridLayout, QHBoxLayout, QHeaderView,
                               QLabel, QMessageBox, QProgressDialog,
                               QPushButton, QSplitter, QTabWidget, QTableView,
                               QVBoxLayout, QWidget)

from .. import charts, history, report
from ..theme import mode_color
from ..widgets import (ChartCard, KpiTile, disable_wheel_on_inputs, muted,
                       section_title, title_label, wrap_in_scroll_area)


def _fmt(value, key=""):
    if value is None or value == "":
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if key == "correct":
        return {"identical": "\u2713 identical",
                "within tolerance": "\u2713 within 1e-6",
                "differs": "\u2717 differs"}.get(value, "no reference")
    if isinstance(value, (int,)) and not isinstance(value, bool):
        return f"{value:,}"
    if isinstance(value, float):
        if key in ("avg_time", "min_time", "max_time", "setup_time",
                   "avg_task_time", "overhead"):
            return f"{value:.3f}"
        if key in ("speedup", "efficiency"):
            return f"{value:.2f}"
        if key == "utilization":
            return f"{value:.1f}"
        if key == "quality":
            return f"{value:.4f}"
        if key == "peak_ram_mb":
            return f"{value:.1f}"
        return f"{value:.4g}"
    if key == "time":
        return str(value).replace("T", " ")
    if key == "mode":
        return str(value).capitalize()
    return str(value)


class HistoryTableModel(QAbstractTableModel):
    def __init__(self, records=None, theme=None, parent=None):
        super().__init__(parent)
        self.records = list(records or [])
        self.theme = theme

    def set_records(self, records):
        self.beginResetModel()
        self.records = list(records)
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.records)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(history.HISTORY_COLUMNS)

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        record = self.records[index.row()]
        key = history.HISTORY_COLUMNS[index.column()][0]
        value = record.get(key)
        if role == Qt.DisplayRole:
            return _fmt(value, key)
        if role == Qt.TextAlignmentRole:
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return int(Qt.AlignRight | Qt.AlignVCenter)
            return int(Qt.AlignLeft | Qt.AlignVCenter)
        if role == Qt.ForegroundRole and self.theme is not None:
            if key == "correct":
                color = {"identical": self.theme.recovery,
                         "within tolerance": self.theme.recovery,
                         "differs": self.theme.failure}.get(
                             value, self.theme.muted)
                return QColor(color)
            if key == "failed_tasks" and value:
                return QColor(self.theme.failure)
            if key == "mode":
                return QColor(mode_color(self.theme, value))
        return None

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role != Qt.DisplayRole:
            return None
        if orientation == Qt.Horizontal:
            return history.HISTORY_COLUMNS[section][1]
        return section + 1

    def sort(self, column, order=Qt.AscendingOrder):
        key = history.HISTORY_COLUMNS[column][0]

        def sort_key(record):
            value = record.get(key)
            if value is None:
                return (1, "")
            if isinstance(value, bool):
                return (0, int(value))
            if isinstance(value, (int, float)):
                return (0, value)
            return (0, str(value).lower())

        self.layoutAboutToBeChanged.emit()
        self.records.sort(key=sort_key, reverse=order == Qt.DescendingOrder)
        self.layoutChanged.emit()


class _ReportWorker(QObject):
    done = Signal(str)
    failed = Signal(str)

    def __init__(self, path, store, records, theme):
        super().__init__()
        self.path = path
        self.store = store
        self.records = records
        self.theme = theme

    @Slot()
    def run(self):
        try:
            report.build_report(self.path, self.store, self.records,
                                self.theme)
            self.done.emit(self.path)
        except Exception:
            self.failed.emit(traceback.format_exc())


class ResultsScreen(QWidget):
    def __init__(self, store, theme, parent=None):
        super().__init__(parent)
        self.store = store
        self.theme = theme
        self._filtered = []
        self._report_thread = None
        self._report_worker = None
        self._progress = None
        self._dirty = False
        self._more_dirty = True
        self._build()
        self._connect()
        self.refresh()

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
        header.addWidget(title_label("Results dashboard"))
        header.addStretch(1)
        self.pdf_button = QPushButton("Generate PDF report")
        self.pdf_button.setObjectName("Primary")
        header.addWidget(self.pdf_button)
        root.addLayout(header)
        root.addWidget(muted("Filter the experiments, inspect the four "
                             "required charts and export the data."))

        filters = QHBoxLayout()
        self.filter_widgets = {}
        for key, label, options in (
                ("problem", "Problem", [("All problems", None),
                                        ("K-Means", "kmeans"),
                                        ("Graph", "graph")]),
                ("algorithm", "Algorithm", [("All algorithms", None)]),
                ("n", "Dataset size", [("All sizes", None)]),
                ("k", "K", [("All K", None)]),
                ("mode", "Mode", [("All modes", None)]),
        ):
            box = QVBoxLayout()
            box.addWidget(QLabel(label))
            combo = QComboBox()
            for text, value in options:
                combo.addItem(text, value)
            self.filter_widgets[key] = combo
            box.addWidget(combo)
            filters.addLayout(box)
        filters.addStretch(1)
        root.addLayout(filters)

        kpi_row = QHBoxLayout()
        self.kpis = {}
        for key, label in (
                ("speedup", "Best speedup"), ("efficiency", "Best efficiency"),
                ("fastest", "Fastest mode"), ("experiments", "Experiments"),
                ("failed", "Failed tasks recovered")):
            tile = KpiTile(label)
            self.kpis[key] = tile
            kpi_row.addWidget(tile, 1)
        root.addLayout(kpi_row)

        splitter = QSplitter(Qt.Vertical)
        splitter.setMinimumHeight(640)
        self.tabs = QTabWidget()
        tabs = self.tabs
        dashboard = QWidget()
        grid = QGridLayout(dashboard)
        grid.setContentsMargins(6, 6, 6, 6)
        self.cards = {}
        definitions = [
            ("exec", "Execution time", 0, 0),
            ("speedup", "Speedup & efficiency", 0, 1),
            ("chunk", "Chunk size vs total time", 1, 0),
            ("timeline", "Worker timeline", 1, 1),
        ]
        for key, title, row, column in definitions:
            card = ChartCard(title, self.theme)
            self.cards[key] = card
            grid.addWidget(card, row, column)
        tabs.addTab(dashboard, "Dashboard")

        more = QWidget()
        more_grid = QGridLayout(more)
        more_grid.setContentsMargins(6, 6, 6, 6)
        self.more_cards = {}
        for index, (key, title) in enumerate((
                ("quality", "K-Means quality & iterations"),
                ("density", "Graph density effect"),
                ("chunk_effects", "Chunk-size effects"),
                ("scalability", "Scalability"))):
            card = ChartCard(title, self.theme)
            self.more_cards[key] = card
            more_grid.addWidget(card, index // 2, index % 2)
        tabs.addTab(more, "More charts")
        splitter.addWidget(tabs)

        history_panel = QWidget()
        history_layout = QVBoxLayout(history_panel)
        history_layout.setContentsMargins(0, 0, 0, 0)
        toolbar = QHBoxLayout()
        toolbar.addWidget(section_title("History"))
        toolbar.addStretch(1)
        self.delete_button = QPushButton("Delete selected")
        self.csv_button = QPushButton("Export CSV")
        self.charts_button = QPushButton("Save all charts")
        toolbar.addWidget(self.delete_button)
        toolbar.addWidget(self.csv_button)
        toolbar.addWidget(self.charts_button)
        history_layout.addLayout(toolbar)
        self.model = HistoryTableModel(theme=self.theme)
        self.table = QTableView()
        self.table.setModel(self.model)
        self.table.setSortingEnabled(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setMinimumHeight(180)
        history_layout.addWidget(self.table)
        splitter.addWidget(history_panel)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        root.addWidget(splitter, 1)

        disable_wheel_on_inputs(self)
        self._render_cards()

    def _connect(self):
        self.tabs.currentChanged.connect(self._on_tab_changed)
        for combo in self.filter_widgets.values():
            combo.currentIndexChanged.connect(self._update)
        self.model.modelReset.connect(self._selection_changed)
        self.table.selectionModel().selectionChanged.connect(
            self._selection_changed)
        self.delete_button.clicked.connect(self._delete)
        self.csv_button.clicked.connect(self._export_csv)
        self.charts_button.clicked.connect(self._save_all_charts)
        self.pdf_button.clicked.connect(self._generate_pdf)

    # -------------------------------------------------------------- data
    def mark_dirty(self):
        self._dirty = True

    def showEvent(self, event):
        super().showEvent(event)
        if self._dirty:
            self._dirty = False
            self.refresh()

    def refresh(self):
        self._dirty = False
        self._populate_filters()
        self._update()

    def _populate_filters(self):
        records = self.store.all()
        self._fill_combo("algorithm", "All algorithms",
                         sorted({r.get("algorithm") for r in records
                                 if r.get("algorithm")}))
        sizes = sorted({r.get("n") for r in records if r.get("n")},
                       reverse=True)
        self._fill_combo("n", "All sizes",
                         [(str(s), s) for s in sizes], value=str)
        ks = sorted({r.get("k") for r in records if r.get("k")})
        self._fill_combo("k", "All K", [(str(k), k) for k in ks],
                         value=str)
        self._fill_combo("mode", "All modes",
                         ["sequential", "multicore", "distributed"])

    def _fill_combo(self, key, all_text, options, value=None):
        combo = self.filter_widgets[key]
        current = combo.currentData()
        combo.blockSignals(True)
        combo.clear()
        combo.addItem(all_text, None)
        if options and isinstance(options[0], tuple):
            for text, item in options:
                combo.addItem(text, item)
        else:
            for item in options:
                text = str(item).capitalize() if value is None else str(item)
                combo.addItem(text, item)
        index = combo.findData(current)
        combo.setCurrentIndex(index if index >= 0 else 0)
        combo.blockSignals(False)

    def _filtered_records(self):
        records = self.store.all()
        problem = self.filter_widgets["problem"].currentData()
        algorithm = self.filter_widgets["algorithm"].currentData()
        size = self.filter_widgets["n"].currentData()
        k = self.filter_widgets["k"].currentData()
        mode = self.filter_widgets["mode"].currentData()
        out = []
        for record in records:
            if problem and record.get("problem") != problem:
                continue
            if algorithm and record.get("algorithm") != algorithm:
                continue
            if size is not None and record.get("n") != size:
                continue
            if k is not None and record.get("k") != k:
                continue
            if mode and record.get("mode") != mode:
                continue
            out.append(record)
        return out

    def _update(self):
        self._filtered = self._filtered_records()
        self.model.set_records(self._filtered)
        self.table.resizeColumnsToContents()
        self._update_kpis()
        self._render_cards()
        self._update_timeline()

    def _update_kpis(self):
        records = self._filtered
        speed = [r for r in records if r.get("speedup")]
        if speed:
            best = max(speed, key=lambda r: r["speedup"])
            self.kpis["speedup"].set_value(
                f"{best['speedup']:.2f}x @ {best.get('workers')}w")
        else:
            self.kpis["speedup"].set_value("-")
        efficiency = [r for r in records if r.get("efficiency")]
        if efficiency:
            best = max(efficiency, key=lambda r: r["efficiency"])
            self.kpis["efficiency"].set_value(
                f"{best['efficiency']:.2f} @ {best.get('workers')}w")
        else:
            self.kpis["efficiency"].set_value("-")
        timed = [r for r in records if r.get("avg_time")]
        if timed:
            fastest = min(timed, key=lambda r: r["avg_time"])
            self.kpis["fastest"].set_value(
                f"{fastest.get('mode')} ({fastest['avg_time']:.2f}s)")
        else:
            self.kpis["fastest"].set_value("-")
        self.kpis["experiments"].set_value(len(records))
        failed = sum(int(r.get("failed_tasks") or 0) for r in records)
        self.kpis["failed"].set_value(failed)

    def _render_cards(self):
        records = self._filtered
        self.cards["exec"].render(
            lambda theme: charts.execution_time(self._filtered, theme),
            f"{len(records)} experiment(s) \u2022 average of repetitions "
            "with min-max error bars")
        self.cards["speedup"].render(
            lambda theme: charts.speedup_efficiency(self._filtered, theme),
            "T_sequential / T(n) against the matching sequential reference")
        self.cards["chunk"].render(
            lambda theme: charts.chunk_size(self._filtered, theme),
            "Total time vs chunk size (log x-axis)")
        self._more_dirty = True
        if self.tabs.currentIndex() == 1:
            self._render_more_cards()

    def _render_more_cards(self):
        self._more_dirty = False
        self.more_cards["quality"].render(
            lambda theme: charts.kmeans_quality(self._filtered, theme),
            "SSE and iterations to converge per mode and K")
        self.more_cards["density"].render(
            lambda theme: charts.density(self._filtered, theme),
            "Execution time vs graph density")
        self.more_cards["chunk_effects"].render(
            lambda theme: charts.chunk_effects(self._filtered, theme),
            "Tasks, peak RAM, utilization and overhead vs chunk size")
        self.more_cards["scalability"].render(
            lambda theme: charts.scalability(self._filtered, theme),
            "Speedup vs workers for each dataset size")

    def _on_tab_changed(self, index):
        if index == 1 and self._more_dirty:
            self._render_more_cards()

    def _selected_records(self):
        rows = {index.row() for index in self.table.selectionModel()
                .selectedRows()}
        return [self.model.records[row] for row in sorted(rows)
                if 0 <= row < len(self.model.records)]

    def _update_timeline(self):
        selected = self._selected_records()[:2]
        entries = []
        for record in selected:
            tasks = self.store.tasks(record["id"])
            if tasks:
                entries.append({
                    "label": f"{record.get('mode')} "
                             f"{record.get('id', '')[:8]}",
                    "tasks": tasks,
                    "events": self.store.events(record["id"]),
                })
        self.cards["timeline"].render(
            lambda theme: charts.worker_timeline(entries, theme),
            "Select one history row, or two rows to compare them side by "
            "side." if len(entries) < 2 else
            "Comparison of two runs on a shared time axis.")

    def _selection_changed(self, *args):
        self._update_timeline()

    # ------------------------------------------------------------- export
    def _delete(self):
        records = self._selected_records()
        if not records:
            return
        answer = QMessageBox.question(
            self, "Delete experiments",
            f"Delete {len(records)} experiment(s) from the history?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer != QMessageBox.Yes:
            return
        self.store.delete([r["id"] for r in records])
        self.refresh()

    def _export_csv(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Export history as CSV", "history.csv", "CSV files (*.csv)")
        if not path:
            return
        if not path.lower().endswith(".csv"):
            path += ".csv"
        selected = self._selected_records()
        self.store.export_csv(path, self._filtered,
                              selected[0] if selected else None)
        QMessageBox.information(self, "CSV exported", f"Saved to {path}")

    def _save_all_charts(self):
        directory = QFileDialog.getExistingDirectory(
            self, "Choose a folder for the charts")
        if not directory:
            return
        if self._more_dirty:
            self._render_more_cards()
        cards = list(self.cards.items()) + list(self.more_cards.items())
        for key, card in cards:
            path = str(Path(directory) / f"{key}.png")
            card.canvas.figure.savefig(path, dpi=160,
                                       facecolor=self.theme.panel)
        QMessageBox.information(self, "Charts saved",
                                f"Saved {len(cards)} charts to {directory}")

    def _generate_pdf(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save PDF report", "performance_report.pdf",
            "PDF files (*.pdf)")
        if not path:
            return
        if not path.lower().endswith(".pdf"):
            path += ".pdf"
        if not self._filtered:
            QMessageBox.warning(self, "No data",
                                "The filtered history is empty.")
            return
        self._progress = QProgressDialog("Generating PDF report...",
                                         None, 0, 0, self)
        self._progress.setWindowTitle("PDF report")
        self._progress.setWindowModality(Qt.ApplicationModal)
        self._progress.setMinimumDuration(0)
        self._progress.show()
        self._report_thread = QThread(self)
        self._report_worker = _ReportWorker(path, self.store,
                                            list(self._filtered), self.theme)
        self._report_worker.moveToThread(self._report_thread)
        self._report_thread.started.connect(self._report_worker.run)
        self._report_worker.done.connect(self._report_done)
        self._report_worker.failed.connect(self._report_failed)
        self._report_worker.done.connect(self._report_thread.quit)
        self._report_worker.failed.connect(self._report_thread.quit)
        self._report_thread.finished.connect(self._report_worker.deleteLater)
        self._report_thread.start()

    @Slot(str)
    def _report_done(self, path):
        if self._progress:
            self._progress.close()
        QDesktopServices.openUrl(QUrl.fromLocalFile(path))
        QMessageBox.information(self, "PDF report",
                                f"Report generated:\n{path}")

    @Slot(str)
    def _report_failed(self, message):
        if self._progress:
            self._progress.close()
        QMessageBox.critical(self, "PDF report failed", message)

    def select_run(self, run_id):
        for row, record in enumerate(self.model.records):
            if record.get("id") == run_id:
                self.table.selectRow(row)
                self.table.scrollTo(self.model.index(row, 0))
                break

    def apply_theme(self, theme):
        self.theme = theme
        self.model.theme = theme
        self.model.layoutChanged.emit()
        for card in self.cards.values():
            card.theme = theme
            card.refresh()
        for card in self.more_cards.values():
            card.theme = theme
        if self.tabs.currentIndex() == 1:
            self._render_more_cards()
        else:
            self._more_dirty = True
        self._update_timeline()

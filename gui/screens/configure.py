"""Screen 1: configure a run or a study."""
import os

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                               QDoubleSpinBox, QFileDialog, QFormLayout,
                               QGridLayout, QGroupBox, QHBoxLayout, QLabel,
                               QLineEdit, QMessageBox, QPushButton,
                               QScrollArea, QSpinBox, QStackedWidget,
                               QVBoxLayout, QWidget)

from .. import history
from ..engine import registry
from ..widgets import (disable_wheel_on_inputs, muted, section_title,
                       title_label, wrap_in_scroll_area)


def _spin(minimum, maximum, value, step=1):
    spin = QSpinBox()
    spin.setRange(minimum, maximum)
    spin.setValue(value)
    spin.setSingleStep(step)
    spin.setGroupSeparatorShown(True)
    return spin


def _dspin(minimum, maximum, value, decimals=6, step=0.1):
    spin = QDoubleSpinBox()
    spin.setRange(minimum, maximum)
    spin.setDecimals(decimals)
    spin.setValue(value)
    spin.setSingleStep(step)
    return spin


class StudyDialog(QDialog):
    def __init__(self, name, description, default, parent=None):
        super().__init__(parent)
        self.setWindowTitle(name)
        self.setMinimumWidth(430)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(description))
        self.edit = QLineEdit(default)
        layout.addWidget(self.edit)
        layout.addWidget(muted("Comma-separated values. Edit the list before "
                               "starting the study."))
        buttons = QDialogButtonBox(QDialogButtonBox.Ok |
                                   QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def values(self):
        text = self.edit.text().replace(";", ",")
        return [part.strip() for part in text.split(",") if part.strip()]


class ConfigureScreen(QWidget):
    run_requested = Signal(list)
    stop_requested = Signal()

    def __init__(self, store, demo=False, theme=None, parent=None):
        super().__init__(parent)
        self.store = store
        self.demo = demo
        self.theme = theme
        self._build()
        self._connect()
        self._update_visibility()
        self._update_study_buttons()

    # ------------------------------------------------------------------ UI
    def _build(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        content = QWidget()
        outer.addWidget(wrap_in_scroll_area(content, min_width=640))
        root = QVBoxLayout(content)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(12)

        root.addWidget(title_label("Configure & Run"))
        root.addWidget(muted("Choose a problem, its parameters and how the "
                             "computation should be executed."))

        problem_group = QGroupBox("Problem")
        problem_layout = QVBoxLayout(problem_group)
        row = QHBoxLayout()
        row.addWidget(QLabel("Problem"))
        self.problem_combo = QComboBox()
        self.problem_combo.addItem("K-Means", "kmeans")
        self.problem_combo.addItem("Graph (BFS / PageRank / degree)", "graph")
        row.addWidget(self.problem_combo, 1)
        problem_layout.addLayout(row)
        self.demo_check = QCheckBox("Demo (fake engine, no computation)")
        self.demo_check.setVisible(self.demo)
        problem_layout.addWidget(self.demo_check)
        root.addWidget(problem_group)

        self.dataset_stack = QStackedWidget()
        self.dataset_stack.addWidget(self._kmeans_dataset())
        self.dataset_stack.addWidget(self._graph_dataset())
        root.addWidget(self.dataset_stack)

        self.param_stack = QStackedWidget()
        self.param_stack.addWidget(self._kmeans_params())
        self.param_stack.addWidget(self._graph_params())
        root.addWidget(self.param_stack)

        root.addWidget(self._execution_group())

        buttons = QHBoxLayout()
        self.start_button = QPushButton("Start")
        self.start_button.setObjectName("Primary")
        self.stop_button = QPushButton("Stop")
        self.stop_button.setObjectName("Danger")
        self.stop_button.setEnabled(False)
        buttons.addWidget(self.start_button)
        buttons.addWidget(self.stop_button)
        buttons.addStretch(1)
        root.addLayout(buttons)

        self.error_label = QLabel("")
        self.error_label.setObjectName("Error")
        self.error_label.setWordWrap(True)
        self.warning_label = QLabel("")
        self.warning_label.setObjectName("Warning")
        self.warning_label.setWordWrap(True)
        root.addWidget(self.error_label)
        root.addWidget(self.warning_label)

        root.addWidget(section_title("Run a study"))
        root.addWidget(muted("Each preset runs a batch of experiments back "
                             "to back. The list of values is editable."))
        self.study_grid = QGridLayout()
        self.study_buttons = {}
        studies = [
            ("compare", "Compare modes",
             "Run sequential, multi-core and distributed at the current "
             "settings."),
            ("workers", "Workers sweep",
             "Run multi-core and distributed for several worker counts."),
            ("chunk", "Chunk-size sweep",
             "Run all modes for several chunk sizes."),
            ("dataset", "Dataset-size sweep",
             "Run all three modes on several dataset sizes."),
            ("k", "K sweep (K-Means)",
             "Run all modes for several values of K."),
            ("density", "Density sweep (graph)",
             "Run all modes for several average degrees."),
            ("scheduling", "Scheduling comparison",
             "Compare static and dynamic scheduling."),
            ("load", "Load-balancing before/after",
             "Compare a run without and with load balancing."),
        ]
        for index, (key, label, description) in enumerate(studies):
            button = QPushButton(label)
            button.setToolTip(description)
            button.clicked.connect(
                lambda _=False, k=key, l=label, d=description:
                self._start_study(k, l, d))
            self.study_buttons[key] = button
            self.study_grid.addWidget(button, index // 2, index % 2)
        root.addLayout(self.study_grid)
        root.addStretch(1)
        disable_wheel_on_inputs(self)

    def _source_row(self, source_combo, path_edit, browse):
        row = QHBoxLayout()
        row.addWidget(path_edit, 1)
        row.addWidget(browse)
        source_combo.currentIndexChanged.connect(
            lambda: self._source_changed(source_combo, path_edit, browse))
        return row

    def _dataset_base(self, prefix):
        source = QComboBox()
        source.addItem("Generate", "generate")
        source.addItem("Load CSV", "load")
        path = QLineEdit()
        path.setPlaceholderText("Path to CSV")
        browse = QPushButton("Browse...")
        browse.clicked.connect(
            lambda _=False, p=path: self._browse(p))
        setattr(self, f"{prefix}_source", source)
        setattr(self, f"{prefix}_path", path)
        setattr(self, f"{prefix}_browse", browse)
        return source, path, browse

    def _browse(self, edit):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open CSV dataset", "", "CSV files (*.csv);;All files (*)")
        if path:
            edit.setText(path)

    def _source_changed(self, source, path, browse):
        loading = source.currentData() == "load"
        path.setVisible(loading)
        browse.setVisible(loading)

    def _kmeans_dataset(self):
        box = QGroupBox("K-Means dataset")
        form = QFormLayout(box)
        self._km_ds_form = form
        source, path, browse = self._dataset_base("km")
        form.addRow("Source", source)
        self._km_path_row = QWidget()
        path_row = QHBoxLayout(self._km_path_row)
        path_row.setContentsMargins(0, 0, 0, 0)
        path_row.addWidget(path, 1)
        path_row.addWidget(browse)
        form.addRow("CSV path", self._km_path_row)
        self.km_n = _spin(1, 5_000_000, 10_000)
        self.km_dim = _spin(1, 50, 2)
        self.km_true_k = _spin(1, 200, 5)
        form.addRow("Points (n)", self.km_n)
        form.addRow("Dimensions", self.km_dim)
        form.addRow("True clusters", self.km_true_k)
        return box

    def _graph_dataset(self):
        box = QGroupBox("Graph dataset")
        form = QFormLayout(box)
        self._gr_ds_form = form
        source, path, browse = self._dataset_base("gr")
        form.addRow("Source", source)
        self._gr_path_row = QWidget()
        path_row = QHBoxLayout(self._gr_path_row)
        path_row.setContentsMargins(0, 0, 0, 0)
        path_row.addWidget(path, 1)
        path_row.addWidget(browse)
        form.addRow("CSV path", self._gr_path_row)
        self.gr_n = _spin(1, 5_000_000, 100_000)
        self.gr_degree = _dspin(0.1, 200.0, 5.0, decimals=1, step=1.0)
        self.gr_kind = QComboBox()
        self.gr_kind.addItem("Random", "random")
        self.gr_kind.addItem("Power law (hubs)", "powerlaw")
        form.addRow("Nodes (n)", self.gr_n)
        form.addRow("Average degree", self.gr_degree)
        form.addRow("Graph kind", self.gr_kind)
        return box

    def _kmeans_params(self):
        box = QGroupBox("K-Means parameters")
        form = QFormLayout(box)
        self.km_k = _spin(1, 200, 5)
        self.km_max_iter = _spin(1, 10_000, 100)
        self.km_tol = _dspin(0.0, 1.0, 1e-6, decimals=9, step=1e-6)
        form.addRow("K (clusters)", self.km_k)
        form.addRow("Max iterations", self.km_max_iter)
        form.addRow("Tolerance", self.km_tol)
        return box

    def _graph_params(self):
        box = QGroupBox("Graph parameters")
        form = QFormLayout(box)
        self._gr_param_form = form
        self.gr_algorithm = QComboBox()
        self.gr_algorithm.addItem("BFS", "bfs")
        self.gr_algorithm.addItem("PageRank", "pagerank")
        self.gr_algorithm.addItem("Degree centrality", "degree")
        self.gr_sources = _spin(1, 100_000, 50)
        self.gr_damping = _dspin(0.0, 1.0, 0.85, decimals=4, step=0.01)
        self.gr_max_iter = _spin(1, 10_000, 100)
        self.gr_tol = _dspin(0.0, 1.0, 1e-10, decimals=12, step=1e-10)
        form.addRow("Algorithm", self.gr_algorithm)
        form.addRow("BFS sources", self.gr_sources)
        form.addRow("PageRank damping", self.gr_damping)
        form.addRow("Max iterations", self.gr_max_iter)
        form.addRow("Tolerance", self.gr_tol)
        return box

    def _execution_group(self):
        box = QGroupBox("Execution settings")
        form = QFormLayout(box)
        self._exec_form = form
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Sequential", "sequential")
        self.mode_combo.addItem("Multi-core", "multicore")
        self.mode_combo.addItem("Distributed (Dask)", "distributed")
        self.mode_combo.setCurrentIndex(1)
        form.addRow("Mode", self.mode_combo)
        self.workers_spin = _spin(1, 256, min(4, os.cpu_count() or 1))
        form.addRow("Workers", self.workers_spin)
        self.chunk_combo = QComboBox()
        self.chunk_combo.setEditable(True)
        self.chunk_combo.setInsertPolicy(QComboBox.NoInsert)
        self._fill_chunks(registry.CHUNK_PRESETS)
        self.chunk_combo.setCurrentText("10000")
        form.addRow("Chunk size", self.chunk_combo)
        self.scheduling_combo = QComboBox()
        self.scheduling_combo.addItem("Dynamic", "dynamic")
        self.scheduling_combo.addItem("Static", "static")
        form.addRow("Scheduling", self.scheduling_combo)
        self.balance_check = QCheckBox("Load balancing (balanced chunks)")
        form.addRow("", self.balance_check)
        self.repeats_spin = _spin(1, 50, 3)
        form.addRow("Repetitions", self.repeats_spin)
        self.seed_spin = _spin(0, 2_000_000_000, 42)
        form.addRow("Random seed", self.seed_spin)
        self.fault_check = QCheckBox("Fault-tolerance demo: kill a worker")
        form.addRow("", self.fault_check)
        self.kill_after_spin = _dspin(0.1, 600.0, 1.5, decimals=1, step=0.5)
        form.addRow("Kill after (s)", self.kill_after_spin)
        return box

    def _fill_chunks(self, presets):
        current = self.chunk_combo.currentText()
        self.chunk_combo.blockSignals(True)
        self.chunk_combo.clear()
        for value in presets:
            self.chunk_combo.addItem(str(value))
        if current:
            self.chunk_combo.setCurrentText(current)
        self.chunk_combo.blockSignals(False)

    def _connect(self):
        self.problem_combo.currentIndexChanged.connect(self._update_visibility)
        self.gr_algorithm.currentIndexChanged.connect(self._update_visibility)
        self.mode_combo.currentIndexChanged.connect(self._update_visibility)
        self.km_source.currentIndexChanged.connect(self._update_visibility)
        self.gr_source.currentIndexChanged.connect(self._update_visibility)
        self.fault_check.toggled.connect(self._update_visibility)
        self.start_button.clicked.connect(self._start)
        self.stop_button.clicked.connect(self.stop_requested.emit)

    # ----------------------------------------------------------- visibility
    def _problem(self):
        return self.problem_combo.currentData()

    def _mode(self):
        return self.mode_combo.currentData()

    def _algorithm(self):
        return self.gr_algorithm.currentData()

    def _update_visibility(self):
        problem = self._problem()
        index = 0 if problem == "kmeans" else 1
        self.dataset_stack.setCurrentIndex(index)
        self.param_stack.setCurrentIndex(index)
        algorithm = self._algorithm()
        self._gr_param_form.setRowVisible(
            self.gr_sources, problem == "graph" and algorithm == "bfs")
        self._gr_param_form.setRowVisible(
            self.gr_damping, problem == "graph" and algorithm == "pagerank")
        self._gr_param_form.setRowVisible(
            self.gr_max_iter, problem == "graph" and algorithm == "pagerank")
        self._gr_param_form.setRowVisible(
            self.gr_tol, problem == "graph" and algorithm == "pagerank")

        km_loading = self.km_source.currentData() == "load"
        self._km_ds_form.setRowVisible(self._km_path_row, km_loading)
        for widget in (self.km_n, self.km_dim, self.km_true_k):
            self._km_ds_form.setRowVisible(widget, not km_loading)

        gr_loading = self.gr_source.currentData() == "load"
        self._gr_ds_form.setRowVisible(self._gr_path_row, gr_loading)
        for widget in (self.gr_n, self.gr_degree, self.gr_kind):
            self._gr_ds_form.setRowVisible(widget, not gr_loading)

        mode = self._mode()
        self.workers_spin.setEnabled(mode != "sequential")
        self.scheduling_combo.setEnabled(mode != "sequential")
        self._exec_form.setRowVisible(self.fault_check, mode == "distributed")
        self._exec_form.setRowVisible(
            self.kill_after_spin,
            mode == "distributed" and self.fault_check.isChecked())
        balance_supported = registry.supports(
            problem, mode, "balance", algorithm)
        self._exec_form.setRowVisible(self.balance_check, balance_supported)
        if not balance_supported:
            self.balance_check.setChecked(False)
        presets = registry.chunk_presets(problem, algorithm)
        existing = {self.chunk_combo.itemText(i)
                    for i in range(self.chunk_combo.count())}
        if existing != {str(p) for p in presets}:
            self._fill_chunks(presets)
        self._update_study_buttons()

    def _update_study_buttons(self):
        problem = self._problem()
        self.study_buttons["k"].setVisible(problem == "kmeans")
        self.study_buttons["density"].setVisible(problem == "graph")

    # ------------------------------------------------------------- config
    def _parse_chunk(self):
        text = self.chunk_combo.currentText().replace(",", "").strip()
        try:
            value = int(float(text))
        except (TypeError, ValueError):
            return None
        return value if value > 0 else None

    def build_config(self, study=""):
        problem = self._problem()
        mode = self._mode()
        seed = int(self.seed_spin.value())
        cfg = registry.default_config(problem, mode)
        cfg["fake"] = bool(self.demo and self.demo_check.isChecked())
        cfg["study"] = study
        if problem == "kmeans":
            source = self.km_source.currentData()
            cfg["dataset"] = {
                "source": source, "path": self.km_path.text().strip(),
                "n": int(self.km_n.value()), "dim": int(self.km_dim.value()),
                "true_k": int(self.km_true_k.value()),
                "avg_degree": 5, "kind": "random", "seed": seed,
            }
            cfg["kmeans"] = {
                "k": int(self.km_k.value()),
                "max_iter": int(self.km_max_iter.value()),
                "tol": float(self.km_tol.value()),
            }
        else:
            source = self.gr_source.currentData()
            cfg["dataset"] = {
                "source": source, "path": self.gr_path.text().strip(),
                "n": int(self.gr_n.value()), "dim": 2, "true_k": 5,
                "avg_degree": float(self.gr_degree.value()),
                "kind": self.gr_kind.currentData(), "seed": seed,
            }
            cfg["graph"] = {
                "algorithm": self._algorithm(),
                "sources": int(self.gr_sources.value()),
                "damping": float(self.gr_damping.value()),
                "max_iter": int(self.gr_max_iter.value()),
                "tol": float(self.gr_tol.value()),
            }
        cfg["execution"] = {
            "workers": int(self.workers_spin.value()),
            "chunk_size": self._parse_chunk() or 1,
            "scheduling": self.scheduling_combo.currentData(),
            "balance": bool(self.balance_check.isChecked()),
            "repeats": int(self.repeats_spin.value()),
            "seed": seed,
            "kill_after": (float(self.kill_after_spin.value())
                           if self.fault_check.isChecked() else None),
        }
        return cfg

    def _validate(self, config):
        errors, warnings = [], []
        if self._parse_chunk() is None:
            errors.append("Chunk size must be a positive integer.")
        if config["mode"] != "sequential" and config["execution"]["workers"] < 1:
            errors.append("Workers must be at least 1.")
        if config["dataset"]["source"] == "load":
            path = config["dataset"]["path"]
            if not path or not os.path.exists(path):
                errors.append("Choose an existing CSV file or switch to "
                              "Generate.")
        cpu = os.cpu_count() or 1
        workers = config["execution"]["workers"]
        if config["mode"] != "sequential" and workers > cpu:
            warnings.append(f"{workers} workers is more than the {cpu} "
                            "logical CPUs; the run may be slower.")
        if config["problem"] == "kmeans" and config["dataset"]["source"] == \
                "generate" and config["kmeans"]["k"] > config["dataset"]["n"]:
            errors.append("K cannot be larger than the number of points.")
        if config["problem"] == "graph" and config["graph"]["algorithm"] == \
                "bfs" and config["graph"]["sources"] < 1:
            errors.append("BFS needs at least one source.")
        n = config["dataset"]["n"]
        if (config["dataset"]["source"] == "generate" and n >= 1_000_000
                and config["execution"]["chunk_size"] <= 100):
            warnings.append("Chunk size 100 on a 1,000,000-point dataset can "
                            "take a long time.")
        if (config["dataset"]["source"] == "generate" and n >= 1_000_000
                and config["mode"] == "sequential"):
            warnings.append("A sequential run on 1,000,000 points can take a "
                            "while.")
        return errors, warnings

    def _show_validation(self, errors, warnings):
        self.error_label.setText("\n".join(errors))
        self.warning_label.setText("\n".join(warnings))

    def _start(self):
        config = self.build_config()
        errors, warnings = self._validate(config)
        self._show_validation(errors, warnings)
        if errors:
            return
        if warnings:
            answer = QMessageBox.warning(
                self, "This run may be slow",
                "\n".join(warnings) + "\n\nStart anyway?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if answer != QMessageBox.Yes:
                return
        self.run_requested.emit([config])

    def set_running(self, running):
        self.start_button.setEnabled(not running)
        self.stop_button.setEnabled(running)

    # -------------------------------------------------------------- studies
    def _default_values(self, key, config):
        cpu = os.cpu_count() or 1
        if key == "compare":
            return "sequential, multicore, distributed"
        if key == "workers":
            values = []
            value = 1
            while value < cpu:
                values.append(value)
                value *= 2
            values.append(cpu)
            return ", ".join(str(v) for v in sorted(set(values)))
        if key == "chunk":
            return ", ".join(str(v) for v in
                             registry.chunk_presets(
                                 config["problem"],
                                 config["graph"]["algorithm"]
                                 if config["problem"] == "graph" else None))
        if key == "dataset":
            return "10000, 100000, 1000000"
        if key == "k":
            return "3, 5, 10"
        if key == "density":
            return "2, 5, 10, 20"
        if key == "scheduling":
            return "static, dynamic"
        return "before, after"

    def _start_study(self, key, label, description):
        base = self.build_config(study=label)
        errors, warnings = self._validate(base)
        self._show_validation(errors, warnings)
        if errors:
            return
        dialog = StudyDialog(label, description,
                             self._default_values(key, base), self)
        if dialog.exec() != QDialog.Accepted:
            return
        values = dialog.values()
        if not values:
            return
        try:
            configs = self._study_configs(key, values, base)
        except ValueError as exc:
            self.error_label.setText(str(exc))
            return
        if not configs:
            return
        configs = self._ensure_references(configs)
        if warnings:
            answer = QMessageBox.warning(
                self, "This study may be slow",
                "\n".join(warnings) + "\n\nStart anyway?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if answer != QMessageBox.Yes:
                return
        self.run_requested.emit(configs)

    def _study_configs(self, key, values, base):
        configs = []
        modes = ("sequential", "multicore", "distributed")
        if key == "compare":
            for value in values:
                mode = value.lower()
                if mode not in modes:
                    raise ValueError(f"Unknown mode: {value}")
                cfg = registry.clone(base)
                cfg["mode"] = mode
                configs.append(cfg)
        elif key == "workers":
            counts = [int(v) for v in values]
            for count in counts:
                for mode in ("multicore", "distributed"):
                    cfg = registry.clone(base)
                    cfg["mode"] = mode
                    cfg["execution"]["workers"] = count
                    configs.append(cfg)
        elif key == "chunk":
            for value in values:
                chunk = int(float(value))
                for mode in modes:
                    cfg = registry.clone(base)
                    cfg["mode"] = mode
                    cfg["execution"]["chunk_size"] = chunk
                    configs.append(cfg)
        elif key == "dataset":
            for value in values:
                size = int(float(value))
                for mode in modes:
                    cfg = registry.clone(base)
                    cfg["mode"] = mode
                    cfg["dataset"]["n"] = size
                    configs.append(cfg)
        elif key == "k":
            for value in values:
                k = int(value)
                for mode in modes:
                    cfg = registry.clone(base)
                    cfg["mode"] = mode
                    cfg["kmeans"]["k"] = k
                    configs.append(cfg)
        elif key == "density":
            for value in values:
                degree = float(value)
                for mode in modes:
                    cfg = registry.clone(base)
                    cfg["mode"] = mode
                    cfg["dataset"]["avg_degree"] = degree
                    configs.append(cfg)
        elif key == "scheduling":
            for value in values:
                scheduling = value.lower()
                if scheduling not in ("static", "dynamic"):
                    raise ValueError(f"Unknown scheduling: {value}")
                for mode in ("multicore", "distributed"):
                    cfg = registry.clone(base)
                    cfg["mode"] = mode
                    cfg["execution"]["scheduling"] = scheduling
                    configs.append(cfg)
        elif key == "load":
            balance_ok = registry.supports(
                base["problem"], base["mode"], "balance",
                base["graph"]["algorithm"]
                if base["problem"] == "graph" else None)
            for value in values:
                flag = value.lower()
                if flag not in ("before", "after"):
                    raise ValueError("Use 'before' and 'after'.")
                for mode in ("multicore", "distributed"):
                    cfg = registry.clone(base)
                    cfg["mode"] = mode
                    if balance_ok:
                        cfg["execution"]["balance"] = flag == "after"
                        cfg["execution"]["scheduling"] = "dynamic"
                    else:
                        cfg["execution"]["scheduling"] = (
                            "static" if flag == "before" else "dynamic")
                        if flag == "after":
                            cfg["execution"]["chunk_size"] = max(
                                1, cfg["execution"]["chunk_size"] // 10)
                    configs.append(cfg)
        return _dedupe(configs)

    def _ensure_references(self, configs):
        result, added = [], set()
        existing = {history.config_key(c) for c in configs
                    if c["mode"] == "sequential"}
        for cfg in configs:
            if cfg["mode"] != "sequential":
                seq = registry.clone(cfg)
                seq["mode"] = "sequential"
                seq["execution"]["workers"] = 1
                seq["execution"]["kill_after"] = None
                key = history.config_key(seq)
                if (key not in existing and key not in added
                        and not self.store.has_reference(seq)):
                    result.append(seq)
                    added.add(key)
            result.append(cfg)
        return result


def _dedupe(configs):
    seen, out = set(), []
    for cfg in configs:
        key = (
            cfg["mode"], cfg["execution"]["workers"],
            cfg["execution"]["chunk_size"], cfg["execution"]["scheduling"],
            cfg["execution"]["balance"], cfg["dataset"]["n"],
            cfg["dataset"]["avg_degree"],
            cfg["kmeans"]["k"] if cfg["problem"] == "kmeans" else None,
            cfg["graph"]["algorithm"] if cfg["problem"] == "graph" else None,
            cfg["dataset"]["seed"],
        )
        if key not in seen:
            seen.add(key)
            out.append(cfg)
    return out

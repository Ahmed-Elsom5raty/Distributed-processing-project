"""Main window: sidebar navigation, the three screens and the engine thread."""
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (QButtonGroup, QHBoxLayout, QLabel, QMainWindow,
                               QMessageBox, QPushButton, QSizePolicy,
                               QStackedWidget, QVBoxLayout, QWidget)

from .engine.cluster import ClusterManager
from .engine.worker import EngineWorker
from .history import ExperimentStore
from .screens.configure import ConfigureScreen
from .screens.monitor import MonitorScreen
from .screens.results import ResultsScreen
from .theme import THEMES, get_theme, qss


class MainWindow(QMainWindow):
    run_configs = Signal(list)

    def __init__(self, demo=False, theme_name="light", parent=None):
        super().__init__(parent)
        self.demo = demo
        self.theme = get_theme(theme_name)
        self.store = ExperimentStore()
        self.cluster = ClusterManager()
        self.setWindowTitle("Distributed Processing \u2014 GUI")
        self.setMinimumSize(640, 480)
        self.resize(1320, 880)
        self._build()
        self._start_engine()
        self._connect()
        self.apply_theme(self.theme.name)
        if demo:
            self.configure.demo_check.setChecked(True)

    # ------------------------------------------------------------------ UI
    def _build(self):
        central = QWidget()
        central.setObjectName("Root")
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        sidebar = QWidget()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(220)
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(14, 18, 14, 14)
        side.setSpacing(8)
        logo = QLabel("Distributed\nProcessing")
        logo.setObjectName("Title")
        side.addWidget(logo)
        side.addWidget(QLabel("K-Means \u2022 Graphs"))
        side.addSpacing(16)

        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        self.nav_buttons = []
        for index, text in enumerate(("Configure & Run", "Live Monitor",
                                      "Results")):
            button = QPushButton(text)
            button.setObjectName("Nav")
            button.setCheckable(True)
            button.setCursor(Qt.PointingHandCursor)
            self.nav_group.addButton(button, index)
            self.nav_buttons.append(button)
            side.addWidget(button)
        self.nav_buttons[0].setChecked(True)
        side.addStretch(1)

        if self.demo:
            badge = QLabel("DEMO MODE")
            badge.setStyleSheet(
                "background: #f59e0b33; color: #b45309; padding: 4px 8px; "
                "border-radius: 8px; font-weight: 700;")
            badge.setAlignment(Qt.AlignCenter)
            side.addWidget(badge)
        self.theme_button = QPushButton("Switch to dark theme")
        side.addWidget(self.theme_button)
        side.addWidget(QLabel("v1.0"))
        root.addWidget(sidebar)

        self.stack = QStackedWidget()
        self.stack.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.configure = ConfigureScreen(self.store, demo=self.demo,
                                         theme=self.theme)
        self.monitor = MonitorScreen(self.theme)
        self.results = ResultsScreen(self.store, self.theme)
        self.stack.addWidget(self.configure)
        self.stack.addWidget(self.monitor)
        self.stack.addWidget(self.results)
        root.addWidget(self.stack, 1)

        self.status = self.statusBar()
        self.status.showMessage("Ready")

    def _start_engine(self):
        self.thread = QThread(self)
        self.worker = EngineWorker(self.cluster)
        self.worker.moveToThread(self.thread)
        self.run_configs.connect(self.worker.run, Qt.QueuedConnection)
        self.thread.start()

    def _connect(self):
        self.nav_group.idClicked.connect(self.stack.setCurrentIndex)
        self.theme_button.clicked.connect(self._toggle_theme)
        self.configure.run_requested.connect(self._run)
        self.configure.stop_requested.connect(self._stop)
        self.monitor.stop_requested.connect(self._stop)
        self.monitor.kill_requested.connect(self._kill)
        self.monitor.open_results.connect(self._open_results)
        queued = Qt.QueuedConnection
        self.worker.experiment_started.connect(self._experiment_started, queued)
        self.worker.repeat_started.connect(self.monitor.begin_repeat, queued)
        self.worker.task_received.connect(self.monitor.add_task, queued)
        self.worker.progress.connect(self.monitor.update_progress, queued)
        self.worker.event_received.connect(self.monitor.add_event, queued)
        self.worker.resource_sampled.connect(self.monitor.add_sample, queued)
        self.worker.experiment_finished.connect(self._experiment_finished,
                                                queued)
        self.worker.study_finished.connect(self._study_finished, queued)
        self.worker.failed.connect(self._engine_failed, queued)

    # ------------------------------------------------------------- actions
    def _run(self, configs):
        if not configs:
            return
        self.configure.set_running(True)
        self.stack.setCurrentIndex(1)
        self.nav_buttons[1].setChecked(True)
        self.status.showMessage(f"Starting {len(configs)} experiment(s)...")
        self.run_configs.emit(configs)

    def _stop(self):
        self.worker.stop()
        self.configure.stop_button.setEnabled(False)
        self.status.showMessage("Stopping...")

    def _kill(self):
        if self.worker.request_kill():
            self.status.showMessage("Kill requested for the busiest worker.")
        else:
            self.status.showMessage("This run cannot kill a worker.")

    def _experiment_started(self, index, total, config):
        self.monitor.begin_experiment(index, total, config)
        self.status.showMessage(
            f"Experiment {index} of {total}: {config['problem']} "
            f"({config['mode']})")

    def _experiment_finished(self, payload):
        record = self.store.add(payload)
        self.monitor.finish_experiment(record,
                                       self.store.tasks(record["id"]),
                                       self.store.events(record["id"]),
                                       preview=payload.get("preview"))
        if self.stack.currentWidget() is self.results:
            self.results.refresh()
        else:
            self.results.mark_dirty()
        self.status.showMessage(
            f"Experiment {record['id']} finished in "
            f"{record.get('avg_time', 0):.2f}s")

    def _study_finished(self):
        self.configure.set_running(False)
        self.monitor.study_finished()
        if self.stack.currentWidget() is self.results:
            self.results.refresh()
        else:
            self.results.mark_dirty()
        self.status.showMessage("Study finished.")

    def _engine_failed(self, message):
        self.configure.set_running(False)
        self.monitor.study_finished()
        self.status.showMessage("The engine raised an exception.")
        QMessageBox.critical(self, "Engine error", message)

    def _open_results(self, run_id):
        self.stack.setCurrentIndex(2)
        self.nav_buttons[2].setChecked(True)
        self.results.refresh()
        self.results.select_run(run_id)

    def _toggle_theme(self):
        name = "dark" if self.theme.name == "light" else "light"
        self.apply_theme(name)

    def apply_theme(self, name):
        self.theme = get_theme(name)
        self.setStyleSheet(qss(self.theme))
        self.configure.theme = self.theme
        self.monitor.apply_theme(self.theme)
        self.results.apply_theme(self.theme)
        self.theme_button.setText(
            "Switch to dark theme" if name == "light"
            else "Switch to light theme")

    def closeEvent(self, event):
        try:
            self.worker.stop()
            self.thread.quit()
            self.thread.wait(5000)
        except Exception:
            pass
        try:
            self.cluster.close()
        except Exception:
            pass
        event.accept()

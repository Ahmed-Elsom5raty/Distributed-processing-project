"""Entry point: ``python -m gui`` (add ``--demo`` for the fake engine)."""
import multiprocessing
import sys


def main(argv=None):
    multiprocessing.freeze_support()
    argv = list(sys.argv[1:] if argv is None else argv)
    demo = "--demo" in argv
    theme_name = "dark" if "--dark" in argv else "light"
    try:
        from PySide6.QtWidgets import QApplication
        from .app import MainWindow
        from .theme import apply_matplotlib_theme, get_theme
    except ImportError as exc:  # pragma: no cover - only on a broken install
        print(f"Missing GUI dependency: {exc}\n"
              "Install the GUI requirements with:\n"
              "  python -m pip install -r requirements.txt", file=sys.stderr)
        return 2
    apply_matplotlib_theme(get_theme(theme_name))
    app = QApplication(sys.argv)
    app.setApplicationName("Distributed Processing GUI")
    window = MainWindow(demo=demo, theme_name=theme_name)
    window.show()
    return app.exec()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())

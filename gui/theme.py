"""Shared colours, Qt style sheet and matplotlib styling for the GUI."""
from dataclasses import dataclass, field


MODE_COLORS = {
    "sequential": "#6b7280",
    "multicore": "#2563eb",
    "distributed": "#f59e0b",
}
FAILURE_COLOR = "#dc2626"
RECOVERY_COLOR = "#16a34a"


@dataclass(frozen=True)
class Theme:
    name: str
    bg: str
    panel: str
    panel_alt: str
    text: str
    muted: str
    border: str
    grid: str
    accent: str
    accent_text: str
    mode_colors: dict = field(default_factory=lambda: dict(MODE_COLORS))
    failure: str = FAILURE_COLOR
    recovery: str = RECOVERY_COLOR


LIGHT = Theme(
    name="light",
    bg="#f4f5f7",
    panel="#ffffff",
    panel_alt="#f9fafb",
    text="#1f2328",
    muted="#6b7280",
    border="#e2e5e9",
    grid="#e5e7eb",
    accent="#2563eb",
    accent_text="#ffffff",
)

DARK = Theme(
    name="dark",
    bg="#14171c",
    panel="#1c2027",
    panel_alt="#222831",
    text="#e6e8eb",
    muted="#9aa4b2",
    border="#2c333d",
    grid="#2c333d",
    accent="#60a5fa",
    accent_text="#0b1220",
)

THEMES = {"light": LIGHT, "dark": DARK}


def get_theme(name="light"):
    return THEMES.get(name, LIGHT)


def mode_color(theme, mode):
    return theme.mode_colors.get(mode, theme.muted)


def apply_matplotlib_theme(theme):
    """Apply rcParams so every figure follows the selected theme."""
    import matplotlib
    from matplotlib import rcParams

    rcParams.update({
        "figure.facecolor": theme.panel,
        "axes.facecolor": theme.panel,
        "savefig.facecolor": theme.panel,
        "axes.edgecolor": theme.border,
        "axes.labelcolor": theme.text,
        "axes.titlecolor": theme.text,
        "text.color": theme.text,
        "xtick.color": theme.muted,
        "ytick.color": theme.muted,
        "grid.color": theme.grid,
        "grid.alpha": 0.7,
        "axes.grid": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "legend.frameon": False,
        "figure.autolayout": False,
    })
    return matplotlib


def qss(theme):
    return f"""
    QMainWindow, QWidget#Root {{ background: {theme.bg}; }}
    QWidget {{ color: {theme.text}; font-size: 13px; }}
    QLabel#Title {{ font-size: 22px; font-weight: 700; }}
    QLabel#Subtitle {{ color: {theme.muted}; }}
    QLabel#SectionTitle {{ font-size: 15px; font-weight: 700; }}
    QLabel#Muted {{ color: {theme.muted}; }}
    QLabel#Error {{ color: {theme.failure}; }}
    QLabel#Warning {{ color: #d97706; }}
    QFrame#Card, QFrame#Kpi, QFrame#Sidebar {{
        background: {theme.panel};
        border: 1px solid {theme.border};
        border-radius: 10px;
    }}
    QFrame#Sidebar {{ background: {theme.panel_alt}; border-radius: 0; }}
    QLabel#KpiValue {{ font-size: 20px; font-weight: 700; }}
    QLabel#KpiLabel {{ color: {theme.muted}; font-size: 11px; }}
    QLabel#Badge {{ padding: 3px 8px; border-radius: 8px; font-weight: 600; }}
    QPushButton {{
        background: {theme.panel_alt};
        border: 1px solid {theme.border};
        border-radius: 7px;
        padding: 6px 12px;
    }}
    QPushButton:hover {{ border-color: {theme.accent}; }}
    QPushButton:disabled {{ color: {theme.muted}; }}
    QPushButton#Primary {{
        background: {theme.accent}; color: {theme.accent_text};
        border: none; font-weight: 600;
    }}
    QPushButton#Primary:hover {{ background: {theme.accent}; }}
    QPushButton#Danger {{ background: {theme.failure}; color: white; border: none; }}
    QPushButton#Nav {{
        text-align: left; padding: 10px 14px; border: none;
        background: transparent; border-radius: 8px;
    }}
    QPushButton#Nav:checked {{
        background: {theme.accent}; color: {theme.accent_text}; font-weight: 700;
    }}
    QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit {{
        background: {theme.panel}; border: 1px solid {theme.border};
        border-radius: 6px; padding: 5px 7px; selection-background-color: {theme.accent};
    }}
    QGroupBox {{
        border: 1px solid {theme.border}; border-radius: 9px;
        margin-top: 12px; padding: 10px; font-weight: 600;
    }}
    QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; }}
    QHeaderView::section {{
        background: {theme.panel_alt}; border: none;
        border-bottom: 1px solid {theme.border}; padding: 5px;
    }}
    QTableView {{ background: {theme.panel}; gridline-color: {theme.grid};
                  border: 1px solid {theme.border}; border-radius: 8px; }}
    QProgressBar {{ border: 1px solid {theme.border}; border-radius: 7px;
                    text-align: center; background: {theme.panel_alt}; }}
    QProgressBar::chunk {{ background: {theme.accent}; border-radius: 6px; }}
    QTabWidget::pane {{ border: 1px solid {theme.border}; border-radius: 8px; }}
    QTabBar::tab {{ padding: 7px 14px; }}
    QListWidget {{ background: {theme.panel}; border: 1px solid {theme.border};
                   border-radius: 8px; }}
    QScrollArea {{ border: none; background: transparent; }}
    """

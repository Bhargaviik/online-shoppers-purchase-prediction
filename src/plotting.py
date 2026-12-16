"""Shared chart style and figure saving (static PNG, light mode)."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# Validated reference palette (light mode): slot 1 blue, slot 2 orange.
BLUE = "#257de0"
ORANGE = "#f47230"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
# Diverging blue <-> red with a neutral grey midpoint.
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_grey_red", ["#0f4a96", "#6aabf1", "#efefef", "#f08a8a", "#b3282a"])


def set_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
        "text.color": INK, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "xtick.color": INK_2, "ytick.color": INK_2, "legend.frameon": False,
    })


def save_fig(fig, figures_dir: Path, name: str) -> Path:
    """Save to reports/figures/<name>.png and return the path."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    out = figures_dir / f"{name}.png"
    fig.savefig(out, facecolor="white")
    return out

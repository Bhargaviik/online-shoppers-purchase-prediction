"""Shared neon-on-black chart style (static PNG). Defined once; every notebook uses it."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# Neon palette
PINK = "#FF2BD6"
TURQUOISE = "#00F5D4"
ORANGE = "#FF9500"
BLUE = "#1F8BFF"
LIME = "#B6FF00"
YELLOW = "#FFE600"

# Fixed meanings everywhere
BUYER = PINK            # Revenue TRUE
NON_BUYER = TURQUOISE   # Revenue FALSE
OTHER = [ORANGE, BLUE, LIME]   # other categories, feature sets, models (in this order)
SINGLE = BLUE           # single-series bars (e.g. conversion rate per segment)

# Chrome
BG = "#000000"
INK = "#FFFFFF"         # titles, value labels, legend text
INK_2 = "#C8C8C8"       # axis text, ticks, footnotes
GRID = "#5A5A5A"
AXIS = "#8C8C8C"
DIM_ALPHA = 0.45        # de-emphasised bars (e.g. groups too small to trust)
LINE_W = 2.0            # minimum width for data lines and reference lines (points)

# Diverging (correlations): blue (negative) <-> dark grey (0) <-> orange (positive)
DIVERGING = LinearSegmentedColormap.from_list("neon_div", [BLUE, "#1E1E1E", ORANGE])


def set_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
        "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
        "text.color": INK, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.edgecolor": AXIS, "axes.linewidth": 1.0,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "xtick.color": INK_2, "ytick.color": INK_2,
        "lines.linewidth": LINE_W,
        "legend.frameon": True, "legend.facecolor": BG, "legend.edgecolor": AXIS,
        "legend.framealpha": 1.0, "legend.labelcolor": INK, "legend.title_fontsize": 10,
        "patch.edgecolor": BG,
        "errorbar.capsize": 2,
    })


def save_fig(fig, figures_dir: Path, name: str) -> Path:
    """Save to reports/figures/<name>.png on a black background and return the path."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    out = figures_dir / f"{name}.png"
    fig.savefig(out, facecolor=BG)
    return out

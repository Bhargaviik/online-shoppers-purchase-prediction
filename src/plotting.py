"""Shared neon-on-black chart style (static PNG). Defined once; every notebook uses it.

Only the pink and turquoise families are used. Reference look: figure 02 (numeric distributions).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# Palette: pink and turquoise families only
PINK = "#FF2BD6"
LIGHT_PINK = "#FF9EEA"
DEEP_MAGENTA = "#B0128F"
TURQUOISE = "#00F5D4"
LIGHT_TURQUOISE = "#A0FFF0"
DARK_TURQUOISE = "#00A896"

# Fixed meanings everywhere
BUYER = PINK              # Revenue TRUE
NON_BUYER = TURQUOISE     # Revenue FALSE
SINGLE = PINK             # single-series bars of conversion rates (share of buyers)
POSITIVE = PINK           # signed values above zero (e.g. correlations)
NEGATIVE = DARK_TURQUOISE # signed values below zero

# Several models, sets or methods: colour AND line style AND marker AND hatch differ,
# so series stay distinguishable without colour.
SERIES = [
    {"color": PINK,            "ls": "-",                "marker": "o", "hatch": ""},
    {"color": TURQUOISE,       "ls": "--",               "marker": "s", "hatch": "//"},
    {"color": LIGHT_PINK,      "ls": ":",                "marker": "^", "hatch": ".."},
    {"color": LIGHT_TURQUOISE, "ls": "-.",               "marker": "D", "hatch": "xx"},
    {"color": DEEP_MAGENTA,    "ls": (0, (5, 1)),        "marker": "v", "hatch": "\\\\"},
    {"color": DARK_TURQUOISE,  "ls": (0, (3, 1, 1, 1, 1, 1)), "marker": "P", "hatch": "++"},
    {"color": PINK,            "ls": (0, (1, 1)),        "marker": "*", "hatch": "oo"},   # 7th reuses pink, own line/marker/hatch
]

# Every model keeps the same style in every figure (colour follows the model, not its rank)
MODEL_ORDER = ["logistic_regression", "random_forest", "xgboost", "hist_gradient_boosting",
               "svm_rbf", "lda", "pca_logistic_regression"]

# Chrome
BG = "#000000"
INK = "#FFFFFF"           # titles, value labels on black, legend text
INK_ON_FILL = "#000000"   # value labels inside bright pink/turquoise fills (higher contrast than white)
INK_2 = "#C8C8C8"         # axis text, ticks, footnotes
GRID = "#5A5A5A"
AXIS = "#8C8C8C"
DIM_ALPHA = 0.45          # de-emphasised bars (e.g. groups too small to trust)
LINE_W = 2.0              # minimum width for data lines (points)

# Heatmaps
DIVERGING = LinearSegmentedColormap.from_list("turq_black_pink", [DARK_TURQUOISE, BG, PINK])          # signed, centred at 0
SEQUENTIAL = LinearSegmentedColormap.from_list("black_magenta_pink", [BG, DEEP_MAGENTA, PINK, LIGHT_PINK])  # 0 to 1


# Stage 6 segments: own colour order (pink, turquoise, light pink, light turquoise, dark turquoise),
# each with its own line style, marker and hatch
SEGMENTS = [
    {"color": PINK,            "ls": "-",  "marker": "o", "hatch": ""},
    {"color": TURQUOISE,       "ls": "--", "marker": "s", "hatch": "//"},
    {"color": LIGHT_PINK,      "ls": ":",  "marker": "^", "hatch": ".."},
    {"color": LIGHT_TURQUOISE, "ls": "-.", "marker": "D", "hatch": "xx"},
    {"color": DARK_TURQUOISE,  "ls": (0, (5, 1)), "marker": "v", "hatch": "\\\\"},
]


def segment_style(i: int) -> dict:
    """Fixed style of segment i (0-based)."""
    return SEGMENTS[i % len(SEGMENTS)]


def series(i: int) -> dict:
    """Style of the i-th series (colour, line style, marker, hatch)."""
    return SERIES[i % len(SERIES)]


def model_style(name: str) -> dict:
    """Fixed style of a model across all figures."""
    return SERIES[MODEL_ORDER.index(name)]


def marks_at(x, points=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)) -> list[int]:
    """Indices of x closest to fixed points, for `markevery`: evenly spaced markers on step curves."""
    x = np.asarray(x)
    return sorted({int(np.argmin(np.abs(x - p))) for p in points})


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
        "lines.linewidth": LINE_W, "lines.markersize": 6,
        "legend.frameon": True, "legend.facecolor": BG, "legend.edgecolor": AXIS,
        "legend.framealpha": 1.0, "legend.labelcolor": INK, "legend.title_fontsize": 10,
        "patch.edgecolor": BG, "hatch.color": BG, "hatch.linewidth": 1.0,
        "errorbar.capsize": 2,
    })


def save_fig(fig, figures_dir: Path, name: str) -> Path:
    """Save to reports/figures/<name>.png on a black background and return the path."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    out = figures_dir / f"{name}.png"
    fig.savefig(out, facecolor=BG)
    return out

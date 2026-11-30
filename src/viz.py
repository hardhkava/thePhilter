"""Shared matplotlib style so every figure in the report looks consistent.
Categorical hues are assigned in a fixed order; sequential = one hue (blue) light->dark;
diverging = blue <-> red with a grey midpoint."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

from config import FIGS

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"

SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#1757ac", "#6aabf1", "#efefef", "#f08a8a", "#b8292a"])

BOROUGH_COLOR = {"Manhattan": SERIES[0], "Brooklyn": SERIES[1], "Queens": SERIES[2],
                 "Bronx": SERIES[3], "Staten Island": SERIES[6]}
TYPE_COLOR = {"1-3 Family": SERIES[0], "Condo": SERIES[1], "Co-op": SERIES[2]}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelcolor": TEXT2, "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
    "lines.linewidth": 2, "legend.frameon": False,
    "axes.prop_cycle": matplotlib.cycler(color=SERIES),
})


def save(fig, name):
    path = FIGS / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def money(x, _=None):
    if abs(x) >= 1e6:
        return f"${x / 1e6:.1f}M"
    if abs(x) >= 1e3:
        return f"${x / 1e3:.0f}k"
    return f"${x:.0f}"

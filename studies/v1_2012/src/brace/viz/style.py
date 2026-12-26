"""Publication style: one typography/line-width system, validated categorical palette (fixed order,
never cycled), sequential blue ramp for magnitude, blue<->red diverging pair with a gray midpoint."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from brace.utils.common import RESULTS, ROOT  # noqa: E402

CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
DIV = ["#184f95", "#3987e5", "#9ec5f4", "#f0efec", "#f2a8a7", "#e34948", "#a32c2b"]
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#9a9893", "#e4e3df"
HIGHLIGHT = CAT[0]          # BRACE revised
SEQ_CMAP = LinearSegmentedColormap.from_list("brace_seq", SEQ)
DIV_CMAP = LinearSegmentedColormap.from_list("brace_div", DIV)
SINGLE, DOUBLE = 3.4, 7.0   # inches (column widths)
FIG_DIRS = [RESULTS / "figures", ROOT / "paper" / "figures"]


def apply():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
        "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "legend.fontsize": 6.8, "axes.linewidth": 0.6,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.4, "lines.markersize": 4,
        "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "axes.prop_cycle": plt.cycler(color=CAT),
    })


def save(fig, name: str):
    for d in FIG_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{name}.pdf")
        fig.savefig(d / f"{name}.svg")
        fig.savefig(d / f"{name}.png", dpi=300)
    plt.close(fig)


def method_color(group: str, order: list):
    """Highlight BRACE revised; other methods take the categorical slots in a fixed order."""
    if group.startswith("brace@qrr") and group == "brace@qrr":
        return HIGHLIGHT
    i = order.index(group) if group in order else 0
    return CAT[1 + (i % 7)]

"""Shared matplotlib style: colorblind-safe (Okabe-Ito subset), thin marks, recessive grid."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAL = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00"]
INK, MUTED = "#222222", "#666666"

def apply():
    plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 200, "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
        "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
        "axes.grid": True, "grid.color": "#E6E6E6", "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.titlesize": 11, "axes.titleweight": "regular", "legend.frameon": False,
        "figure.constrained_layout.use": True})

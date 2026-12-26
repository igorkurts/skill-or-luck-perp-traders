"""One look for every chart in this folder."""
import matplotlib.pyplot as plt

INK, SOFT, GREY, BLUE, OCHRE = "#1f2a37", "#5b6673", "#c3c9d0", "#2a6fb0", "#b5651d"   # text, secondary text, comparison, main series, second series
WIDE, TALL = (9, 3.9), (9, 5.2)                                                        # the two figure sizes

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "figure.dpi": 110, "savefig.dpi": 160,
    "font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 11.5, "text.color": INK,
    "axes.edgecolor": GREY, "axes.labelcolor": SOFT, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": SOFT, "ytick.color": SOFT, "xtick.labelcolor": INK, "ytick.labelcolor": INK, "axes.grid": False,
})


def title(fig, text, note=None):
    """Title that states the finding, with an optional line under it saying what is plotted and in which unit. Call it last."""
    h = fig.get_figheight(); top = 1 - (0.62 if note else 0.38) / h
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.text(0.015, 1 - 0.08 / h, text, ha="left", va="top", fontsize=14, fontweight="bold", color=INK)
    if note: fig.text(0.015, 1 - 0.36 / h, note, ha="left", va="top", fontsize=11, color=SOFT)

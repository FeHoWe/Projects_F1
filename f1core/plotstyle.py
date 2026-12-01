"""Estilo visual único para todos os gráficos do portfólio."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BG, FG, GRID = "#0f1218", "#e8ecf2", "#2a3140"
RED, CYAN, AMBER, GREEN, VIOLET, GREY = "#ff3b4e", "#22d3ee", "#fbbf24", "#34d399", "#a78bfa", "#8b95a7"
CYCLE = [CYAN, RED, AMBER, GREEN, VIOLET, GREY]


def apply():
    plt.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
        "axes.edgecolor": GRID, "axes.labelcolor": FG, "text.color": FG,
        "xtick.color": FG, "ytick.color": FG, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.grid": True, "axes.prop_cycle": matplotlib.cycler(color=CYCLE),
        "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold",
        "legend.facecolor": "#161b24", "legend.edgecolor": GRID, "legend.framealpha": 0.95,
        "figure.dpi": 100, "savefig.dpi": 140, "lines.linewidth": 2.0,
        "axes.spines.top": False, "axes.spines.right": False,
    })


apply()

"""Shared matplotlib style for the paper figures.

Computer Modern through matplotlib's bundled fonts and mathtext (not
text.usetex), the Okabe--Ito palette in a fixed order, 9 pt text, a light
grid, and markers that stay distinguishable in black and white.  Figure
widths follow revtex4-2: COL for one column, PAGE for a figure*.

Colour and marker assignments used in every figure:
  full treatment        TREAT["full"]        (blue)
  near-shell treatment  TREAT["near"]        (vermillion)
  near-shell, dE_tol=0  TREAT["near0"]       (green)
  forward model         TREAT["forward"]     (black)
  grids                 GRID_MK[11/20/28]    (o / s / D)
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["cmr10"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False,
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "legend.fontsize": 7,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.frameon": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "lines.linewidth": 1.4,
    "lines.markersize": 4,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

OI = ["#0072B2", "#D55E00", "#009E73", "#E69F00", "#56B4E9", "#CC79A7",
      "#000000"]
PALE = ["#80B9D9", "#EAAF80"]
GRAY = "#7f7f7f"
LIGHT = "#d9d9d9"
MARKERS = ["o", "s", "D", "^", "v", "P", "X"]

COL, PAGE = 3.4, 7.0

TREAT = {"full": OI[0], "near": OI[1], "near0": OI[2], "forward": OI[6]}
TREAT_MK = {"full": "o", "near": "s", "near0": "^", "forward": "D"}
TREAT_LAB = {"full": "full", "near": r"near-shell", "near0": r"near-shell, $\Delta E_{\rm tol}=0$",
             "forward": "forward"}
GRID_MK = {11: "o", 20: "s", 28: "D"}
GRID_LS = {11: "-", 20: "--", 28: "-."}


def panel(ax, letter, x=-0.02, y=1.02):
    """Panel letter (a), (b), ... at the top left, outside the axes."""
    ax.text(x, y, f"({letter})", transform=ax.transAxes, ha="right", va="bottom")


def save(fig, here, name):
    import os
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(here, f"{name}.{ext}"), dpi=200)

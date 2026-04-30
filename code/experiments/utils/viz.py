"""Matplotlib style configuration and shared palette for rowing experiments.

Import this module to activate the shared visual style:

    from utils.viz import _PALETTE, FIG_WIDE, FIG_SINGLE, FIG_SQUARE

The ``matplotlib.rcParams`` update runs on import.
"""

import matplotlib

# ---------------------------------------------------------------------------
# Colour palette — accessible, print-safe
# ---------------------------------------------------------------------------

_PALETTE = {
    "C0": "#2B6CB0",    # steel blue
    "C1": "#C53030",    # brick red
    "C2": "#B7791F",    # amber
    "C3": "#276749",    # forest green
    "C4": "#6B46C1",    # purple
    "neutral": "#4A5568",
    "light": "#E2E8F0",
}

# ---------------------------------------------------------------------------
# Global rcParams
# ---------------------------------------------------------------------------

matplotlib.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": [
            "Helvetica Neue",
            "Arial",
            "Liberation Sans",
            "DejaVu Sans",
        ],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "regular",
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.6,
        "grid.linestyle": "-",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "lines.linewidth": 1.4,
        "lines.markersize": 5,
        "figure.constrained_layout.use": True,
        "savefig.dpi": 300,
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
    }
)

# ---------------------------------------------------------------------------
# Standard figure sizes
# ---------------------------------------------------------------------------

FIG_SINGLE = (3.5, 3.2)
FIG_WIDE = (5.0, 3.0)
FIG_SQUARE = (3.5, 3.5)

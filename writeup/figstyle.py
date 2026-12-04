"""Shared seaborn style for the paper's figures.

Figures are drawn at their printed size, so text comes out at its true point
size: a column-wide figure is ``COLUMN`` inches wide and a two-column
(``.wide``) figure is ``PAGE`` inches, for paper.md's letter page with 0.65 in
margins in two columns. Include them at ``width="100%"``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl

mpl.use("svg")

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

COLUMN, PAGE = 3.45, 7.1  # inches
# Categorical slots 1-2 of the dataviz reference palette, plus text inks.
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"
# Diverging: blue (inhibits) -> light gray -> orange (excites).
DIVERGING = LinearSegmentedColormap.from_list("blue_orange", [BLUE, "#eeeeee", ORANGE])


def style() -> None:
	sns.set_theme(
		context="paper",
		style="whitegrid",
		rc={
			"font.size": 8,
			"axes.titlesize": 8.5,
			"axes.titleweight": "bold",
			"axes.titlelocation": "left",
			"axes.labelsize": 8,
			"xtick.labelsize": 7,
			"ytick.labelsize": 7,
			"legend.fontsize": 7,
			"legend.frameon": False,
			"axes.edgecolor": MUTED,
			"axes.labelcolor": INK,
			"axes.linewidth": 0.6,
			"text.color": INK,
			"xtick.color": MUTED,
			"ytick.color": MUTED,
			"grid.color": GRID,
			"grid.linewidth": 0.6,
			"lines.linewidth": 1.5,
			"svg.fonttype": "none",  # keep text as text
		},
	)


def save(fig: Figure, path: Path) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	fig.savefig(path, metadata={"Date": None})
	plt.close(fig)

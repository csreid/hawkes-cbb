"""Draw the paper's figures (writeup/fig/*.svg) with seaborn, from saved runs.

usage: uv run python writeup/make_figures.py   (from anywhere)

Reads the run outputs the slides' figures use (preso/make_figures.py):

- data/runs/allkinds/z_fast+slow_all.npz, allkinds.jsonl: the all-play-types
  fit with team ratings
- data/runs/sim/{real,hawkes,poisson}_games.parquet: simulated and real games

Those runs predate splitting scores and misses by shot type: they have 8 play
kinds and 16 play types, laid out as ``OLD_KINDS`` below, not as the current
:mod:`hawkes_cbb.plays`. Everything here decodes them with that layout.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
from figstyle import BLUE, COLUMN, DIVERGING, INK, MUTED, ORANGE, PAGE, save, style

from hawkes_cbb import multitype

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "data" / "runs"
OUT = ROOT / "writeup" / "fig"

OLD_KINDS = ("score", "miss", "dreb", "oreb", "turnover", "steal", "block", "foul")
OLD_TYPES = 2 * len(OLD_KINDS)  # type = kind * 2 + side, home = 0
SHORT = ("score", "miss", "dreb", "oreb", "TO", "steal", "block", "foul")
NAMES = {
	"score": "made basket",
	"miss": "missed shot",
	"dreb": "def. rebound",
	"oreb": "off. rebound",
	"turnover": "turnover",
	"steal": "steal",
	"block": "block",
	"foul": "foul",
}
SLOW = (0.01, 0.002)
N_X = multitype.N_THETA + OLD_TYPES + len(SLOW) * OLD_TYPES  # per target


def old_type(kind: str, side: int) -> int:
	return OLD_KINDS.index(kind) * 2 + side


def target_params(z: np.lib.npyio.NpzFile, kind: str, side: int) -> np.ndarray:
	"""Parameters ``[theta, alpha, gamma]`` of one target; each kind's array is
	``[x_home, x_away, o, d]``."""
	return np.asarray(z[kind][side * N_X : (side + 1) * N_X])


# -- figures ------------------------------------------------------------------


def hawkes_figure() -> None:
	"""Toy univariate Hawkes process: intensity jumps at each event, then decays."""
	mu, alpha, beta, t_end = 0.25, 0.7, 1.0, 40.0
	rng = np.random.default_rng(3)
	events: list[float] = []
	t = 0.0
	while True:  # Ogata thinning; intensity only decays between events
		bound = mu + alpha * sum(np.exp(-beta * (t - s)) for s in events)
		t += rng.exponential(1 / bound)
		if t > t_end:
			break
		lam = mu + alpha * sum(np.exp(-beta * (t - s)) for s in events)
		if rng.uniform() * bound <= lam:
			events.append(t)
	ev = np.array(events)
	grid = np.sort(np.concatenate([np.linspace(0, t_end, 800), ev, ev - 1e-6]))
	lam = mu + alpha * np.array([np.exp(-beta * (g - ev[ev <= g])).sum() for g in grid])

	fig, ax = plt.subplots(figsize=(COLUMN, 1.9), layout="constrained")
	ax.plot(grid, lam, color=BLUE, label=r"Hawkes $\lambda(t)$")
	ax.axhline(mu, color=ORANGE, linestyle="--", label=r"Poisson $\mu$")
	ax.plot(ev, np.zeros_like(ev), "|", color=INK, markersize=6, label="events")
	ax.set(xlim=(0, t_end), ylim=(-0.15, None), xlabel="time", ylabel="intensity")
	# above the plot: the curve fills the axes
	ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=3, handlelength=1.4)
	save(fig, OUT / "hawkes.svg")


def max_runs(plays: pl.DataFrame) -> np.ndarray:
	"""Longest unanswered-points run per game. Scores are the plays with
	points, so this does not depend on the type layout."""
	s = plays.filter(pl.col("points") > 0).sort("game_id", "t")
	side = pl.col("type") % 2
	new = (side != side.shift(1).over("game_id")).fill_null(True)
	return (
		s.with_columns(new.cum_sum().over("game_id").alias("run"))
		.group_by("game_id", "run")
		.agg(pl.col("points").sum())
		.group_by("game_id")
		.agg(pl.col("points").max())["points"]
		.to_numpy()
	)


def runs_figure() -> None:
	series = (
		("real games", "real", INK, "-"),
		("Hawkes sim", "hawkes", BLUE, "--"),
		("Poisson sim", "poisson", ORANGE, "-"),
	)
	ns = np.arange(5, 26)
	fig, ax = plt.subplots(figsize=(COLUMN, 2.2), layout="constrained")
	for label, name, color, dash in series:
		df = pl.read_parquet(RUNS / "sim" / f"{name}_games.parquet")
		if "exploded" in df.columns:
			df = df.filter(~pl.col("exploded"))
		best = max_runs(df)
		share = np.array([100 * (best >= n).mean() for n in ns])
		print(f"  {label}: {share[ns == 15][0]:.1f}% of games with a 15+ run")
		ax.plot(ns, share, color=color, linestyle=dash, label=label)
	ax.set(
		xlim=(ns[0], ns[-1]),
		ylim=(0, 100),
		xlabel="run length N (points)",
		ylabel="% of games with a run ≥ N",
	)
	ax.set_xticks(range(5, 26, 5))
	ax.legend(loc="upper right")
	save(fig, OUT / "runs.svg")


def gains_figure() -> None:
	rows = {
		r["step"]: r
		for r in map(json.loads, (RUNS / "allkinds" / "allkinds.jsonl").open())
	}
	fast = {k["kind"]: k["test_ll"] for k in rows["fast"]["by_kind"]}
	slow = {k["kind"]: k["test_ll"] for k in rows["fast+slow_all"]["by_kind"]}
	gain = pl.DataFrame(
		{"kind": [NAMES[k] for k in fast], "gain": [slow[k] - fast[k] for k in fast]}
	).sort("gain", descending=True)
	fig, ax = plt.subplots(figsize=(COLUMN, 2.2), layout="constrained")
	sns.barplot(
		x=gain["gain"].to_numpy(),
		y=gain["kind"].to_list(),
		ax=ax,
		color=BLUE,
		width=0.7,
	)
	for i, g in enumerate(gain["gain"]):
		ax.text(g + 0.3, i, f"+{g:.1f}", va="center", fontsize=7, color=INK)
	ax.set(xlabel="held-out log-likelihood gain (nats/game)", ylabel="")
	ax.set_xlim(0, gain["gain"].max() * 1.15)
	ax.grid(axis="y", visible=False)
	ax.set_xticks(range(0, int(ax.get_xlim()[1]) + 1, 5))
	save(fig, OUT / "gains.svg")


def excitation_matrices() -> list[np.ndarray]:
	"""[fast alpha, slow gamma (100 s), slow gamma (500 s)], each
	``(OLD_TYPES, OLD_TYPES)`` as [target, source] in type order."""
	z = np.load(RUNS / "allkinds" / "z_fast+slow_all.npz")
	n_slots = len(z["team_ids"]) + 1
	if z["score"].shape != (2 * N_X + 2 * n_slots,):
		msg = "z_fast+slow_all.npz does not have the 16-type layout this expects"
		raise ValueError(msg)
	mats = [np.zeros((OLD_TYPES, OLD_TYPES)) for _ in range(1 + len(SLOW))]
	a0 = multitype.N_THETA
	for kind in OLD_KINDS:
		for side in (0, 1):
			x = target_params(z, kind, side)
			i = old_type(kind, side)
			mats[0][i] = x[a0 : a0 + OLD_TYPES]
			g = x[a0 + OLD_TYPES :].reshape(len(SLOW), OLD_TYPES)
			for k in range(len(SLOW)):
				mats[1 + k][i] = g[k]
	return mats


def matrix_figure() -> None:
	"""Excitation matrices in [[H, HA], [AH, A]] blocks: rows and columns run
	through the home plays, then the away plays."""
	order = [old_type(k, 0) for k in OLD_KINDS] + [old_type(k, 1) for k in OLD_KINDS]
	mats = [m[np.ix_(order, order)] for m in excitation_matrices()]
	panels = (("Fast (~7 s)", 5.0), ("Slow (100 s)", 2.5), ("Slow (500 s)", 1.0))
	n = len(OLD_KINDS)
	labels = [*SHORT, *SHORT]

	fig, axes = plt.subplots(
		1, 3, figsize=(PAGE, 3.0), layout="constrained", sharey=True
	)
	for p, (ax, mat, (title, clip)) in enumerate(zip(axes, mats, panels, strict=True)):
		sns.heatmap(
			mat,
			ax=ax,
			cmap=DIVERGING,
			vmin=-clip,
			vmax=clip,
			center=0,
			square=True,
			linewidths=0.4,
			linecolor="white",
			xticklabels=labels,
			yticklabels=labels,
			cbar_kws={
				"orientation": "horizontal",
				"shrink": 0.8,
				"pad": 0.02,
				"extend": "both",
				"label": "change in log rate",
			},
		)
		ax.axhline(n, color=INK, linewidth=1)  # block boundaries
		ax.axvline(n, color=INK, linewidth=1)
		ax.set_title(title)
		ax.tick_params(axis="both", length=0, labelsize=5.5)
		ax.tick_params(axis="x", rotation=90)
		ax.set_xlabel("play that just happened (home | away)", fontsize=7)
		if p == 0:
			ax.set_ylabel("play whose rate changes (home | away)", fontsize=7)
		cbar = ax.collections[0].colorbar
		cbar.ax.tick_params(labelsize=6, length=2)
		cbar.ax.xaxis.label.set_size(6.5)
		cbar.ax.xaxis.label.set_color(MUTED)
	save(fig, OUT / "matrices.svg")


def kernels_figure() -> None:
	"""Slow-kernel effect of a basket vs a turnover on the home scoring rate."""
	z = np.load(RUNS / "allkinds" / "z_fast+slow_all.npz")
	x = target_params(z, "score", 0)  # home scoring target
	g = x[multitype.N_THETA + OLD_TYPES :].reshape(len(SLOW), OLD_TYPES)
	lag = np.linspace(0, 900, 181)

	def effect(kind: str, side: int) -> np.ndarray:
		j = old_type(kind, side)
		return sum(g[k, j] * np.exp(-b * lag) for k, b in enumerate(SLOW))

	panels = (("Home team's own play", 0, ""), ("Opponent's play", 1, "opp. "))
	fig, axes = plt.subplots(1, 2, figsize=(0.8 * PAGE, 2.2), layout="constrained")
	for ax, (title, side, prefix) in zip(axes, panels, strict=True):
		ax.axhline(0, color=MUTED, linewidth=0.8)
		ax.plot(lag, effect("score", side), color=BLUE, label=f"{prefix}made basket")
		ax.plot(
			lag,
			effect("turnover", side),
			color=ORANGE,
			linestyle="--",
			label=f"{prefix}turnover",
		)
		ax.set(
			title=title,
			xlim=(0, 900),
			xlabel="seconds since the play",
			ylabel="change in log scoring rate",
		)
		ax.legend(loc="lower right" if side == 0 else "upper right")
	at_400 = {k: float(effect(k, 0)[lag == 400][0]) for k in ("score", "turnover")}
	print(
		f"  own effect at 400 s: basket {at_400['score']:+.3f}, "
		f"turnover {at_400['turnover']:+.3f}"
	)
	save(fig, OUT / "kernels.svg")


if __name__ == "__main__":
	style()
	for fn in (hawkes_figure, runs_figure, gains_figure, matrix_figure, kernels_figure):
		print(fn.__name__, flush=True)
		fn()
	print(f"wrote {OUT}")

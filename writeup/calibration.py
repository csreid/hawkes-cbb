"""Calibration appendix: simulate every held-out game and compare box scores.

For each held-out game (the paper's 80/20 by-game split, seed 0) the team
model simulates ``--sims`` games of that matchup, with home and away as played,
and reads a box score off each one. For every game, team and stat, the real
value is compared with the simulated distribution: its mean (the prediction),
an 80% interval, and the randomized PIT, the share of simulations below the
real value (with ties split at random), which is uniform when the model is
calibrated.

Stats: points, field-goal %, three-point %, turnovers and fouls per team, and
the home margin per game. Box scores are as in :func:`hawkes_cbb.boxscore.box_score`
for both real and simulated games; turnovers count ESPN's "Lost Ball
Turnover" plays, the only turnover kind the model has.

The model is fit with team ratings on the *training* games only, so every
compared game is out of sample. ``--model`` uses a saved ``fit-teams`` model
instead; one fit on the whole season has seen the held-out games, which makes
the comparison in-sample.

Simulation is the expensive part, about 0.1-0.2 s per simulated game per core:
1,246 games x 100 sims is roughly an hour on 8 cores. It runs in chunks that
are saved as they finish, so an interrupted run resumes where it stopped.

Writes, in OUTDIR (default data/runs/calibration):

- ``model.npz``: the team model fit on the training games (reused if present)
- ``sims/chunk_*.parquet``: every simulated box score
- ``per_game.parquet``: per game, side and stat: actual, simulated mean, sd,
  10th and 90th percentile, PIT
- ``summary.csv``, ``summary.md``: per-stat calibration table

and the figures ``writeup/fig/calibration_scatter.svg`` (actual vs simulated
mean) and ``writeup/fig/calibration_pit.svg`` (PIT histograms).

``--layout 16`` instead simulates a main-text model: a saved 16-type fit of
data/runs/allkinds (``--z``, default ``z_fast+slow_scores.npz``, the model
with slow kernels driven by scores), fit with team ratings on the same
training games. Its play kinds lump all scores together and all misses
together, so field goals and threes cannot be counted: it is compared on
points, margin, turnovers and fouls only. It was fit with its slow kernels on
the decay clock, so it is simulated with the same breaks: halftime, each
overtime start, and the timeouts of a random training game (a fresh one per
simulation), with the gaps of :class:`~hawkes_cbb.hawkes.ClockGaps`. Output goes
to data/runs/calibration16 by default.

usage (from anywhere):
    OPENBLAS_NUM_THREADS=1 uv run python writeup/calibration.py [OUTDIR]
        [--season 2025] [--sims 100] [--jobs 8] [--chunk 20] [--seed 0]
        [--model PATH] [--layout 32|16] [--z PATH]
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
from figstyle import BLUE, MUTED, PAGE, save, style

from hawkes_cbb import boxscore, multitype, ratings, simulate
from hawkes_cbb.baseline import FloatArray, split_games
from hawkes_cbb.hawkes import ClockGaps
from hawkes_cbb.plays import SCORE_TYPES, PlayData, build_plays
from hawkes_cbb.preprocess import OVERTIME_SECONDS, REGULATION_SECONDS, load_dataset

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "writeup" / "fig"
BETA, SLOW, RHO = 0.15, (0.01, 0.002), 0.01  # as `hawkes-cbb fit-teams`

# (column, label, per team or per game); figure panels in this order
STATS = (
	("points", "Points", "team"),
	("margin", "Home margin", "game"),
	("fg_pct", "Field-goal %", "team"),
	("three_pct", "Three-point %", "team"),
	("turnovers", "Turnovers", "team"),
	("fouls", "Fouls", "team"),
)
# The 16-type layout has no field goals or threes to count.
STATS_16 = tuple(s for s in STATS if s[0] not in {"fg_pct", "three_pct"})


# -- the 16-type main-text model ---------------------------------------------

OLD_KINDS = ("score", "miss", "dreb", "oreb", "turnover", "steal", "block", "foul")
OLD_TYPES = 2 * len(OLD_KINDS)  # type = kind * 2 + side, home = 0
# Slow kernels driven by the score types or by every type, by how many there are.
OLD_SLOW_SOURCES = {2: (0, 1), OLD_TYPES: tuple(range(OLD_TYPES))}


class Model16:
	"""A saved 16-type fit (``z_*.npz`` of data/runs/allkinds, with fast and
	slow kernels) as a generative model with team ratings; each kind's array is
	``[x_home, x_away, o, d]``."""

	def __init__(self, z_path: str | Path, points: tuple[FloatArray, ...]) -> None:
		z = np.load(z_path)
		n_slots = len(z["team_ids"]) + 1
		n_x = (z["score"].shape[0] - 2 * n_slots) // 2
		n_src = (n_x - multitype.N_THETA - OLD_TYPES) // len(SLOW)
		if n_src not in OLD_SLOW_SOURCES or z["score"].shape[0] != 2 * (n_x + n_slots):
			msg = f"{z_path} is not a 16-type fit with fast and slow kernels"
			raise ValueError(msg)
		x = np.zeros((OLD_TYPES, n_x))
		self.o = np.zeros((len(OLD_KINDS), n_slots))
		self.d = np.zeros((len(OLD_KINDS), n_slots))
		for k, kind in enumerate(OLD_KINDS):
			v = z[kind]
			x[2 * k], x[2 * k + 1] = v[:n_x], v[n_x : 2 * n_x]
			self.o[k] = v[2 * n_x : 2 * n_x + n_slots]
			self.d[k] = v[2 * n_x + n_slots :]
		self.gen = simulate.GenModel(BETA, SLOW, OLD_SLOW_SOURCES[n_src], x, points)
		self.index = ratings.TeamIndex(np.asarray(z["team_ids"]))

	def offset(self, home: int, away: int) -> FloatArray:
		out = np.empty(OLD_TYPES)
		out[0::2] = self.o[:, home] + self.d[:, away]
		out[1::2] = self.o[:, away] + self.d[:, home]
		return out


Schedule = tuple[FloatArray, FloatArray]  # break times and decay-clock gaps


def timeout_schedules(timeouts: pl.DataFrame, game_ids: pl.Series) -> list[Schedule]:
	"""Each of ``game_ids``' timeouts as ``(times, gaps)``, with the gaps of
	:class:`ClockGaps` (games with no recorded timeouts give empty arrays)."""
	gaps = ClockGaps()
	to = (
		timeouts.filter(pl.col("game_id").is_in(game_ids.implode()))
		.with_columns(
			pl.col("kind")
			.replace_strict(gaps.timeout_gaps(), default=None, return_dtype=pl.Float64)
			.alias("gap")
		)
		.drop_nulls("gap")
		.sort("game_id", "t")
	)
	per = {
		g: (df["t"].to_numpy(), df["gap"].to_numpy())
		for (g,), df in to.group_by("game_id")
	}
	empty = (np.zeros(0), np.zeros(0))
	return [per.get(g, empty) for g in game_ids.to_list()]


def with_fixed_breaks(timeouts: Schedule) -> Schedule:
	"""Add halftime and every possible overtime start to a timeout schedule."""
	gaps = ClockGaps()
	n_ot = simulate.MAX_OVERTIMES
	t = np.concatenate(
		[
			timeouts[0],
			[REGULATION_SECONDS / 2],
			REGULATION_SECONDS + OVERTIME_SECONDS * np.arange(n_ot),
		]
	)
	g = np.concatenate([timeouts[1], [gaps.half], np.full(n_ot, gaps.overtime)])
	order = np.argsort(t, kind="stable")
	return t[order], g[order]


def points_16(plays: pl.DataFrame) -> tuple[FloatArray, ...]:
	"""Points distribution of the 16-type home and away score types: every
	score of that side, pooled over shot types."""
	sc = plays.filter(pl.col("type").is_in(SCORE_TYPES))
	out = []
	for side in (0, 1):
		pts = sc.filter(pl.col("type") % 2 == side)["points"].to_numpy().astype(int)
		p = np.bincount(pts, minlength=4).astype(np.float64)
		out.append(p / p.sum())
	return tuple(out)


def box_16(plays: pl.DataFrame) -> pl.DataFrame:
	"""Per game and ``team``: points, turnovers and fouls of 16-type plays."""
	kind = pl.col("type") // 2
	return (
		plays.with_columns((pl.col("type") % 2).alias("team"))
		.group_by("game_id", "team")
		.agg(
			pl.col("points").sum().alias("PTS"),
			(kind == OLD_KINDS.index("turnover")).sum().alias("TOV"),
			(kind == OLD_KINDS.index("foul")).sum().alias("PF"),
		)
		.sort("game_id", "team")
	)


# -- simulation (worker processes) -------------------------------------------

_MODEL: list[boxscore.TeamModel | Model16] = []
_TIMEOUTS: list[Schedule] = []  # training games' timeouts, for the 16-type model


def _init_worker(
	model_path: str,
	points: tuple[FloatArray, ...] | None,
	timeouts: list[Schedule] | None,
) -> None:
	"""``points`` and ``timeouts`` are given for the 16-type model, ``None`` for a
	TeamModel."""
	if points is None:
		_MODEL[:] = [boxscore.TeamModel.load(model_path)]
	else:
		_MODEL[:] = [Model16(model_path, points)]
	_TIMEOUTS[:] = timeouts or []


def _simulate_chunk(
	path: str, games: list[tuple[int, int, int]], n_sims: int, seed: int
) -> int:
	"""Simulate ``(game_id, home_slot, away_slot)`` games ``n_sims`` times each
	and write their box scores to ``path``; returns the exploded-sim count."""
	m = _MODEL[0]
	frames, n_boom = [], 0
	for game_id, home, away in games:
		breaks = None
		if _TIMEOUTS:  # each simulation gets a random training game's timeouts
			rng = np.random.default_rng([seed, game_id, 1])
			picks = rng.integers(len(_TIMEOUTS), size=n_sims)
			breaks = [with_fixed_breaks(_TIMEOUTS[i]) for i in picks]
		sim = simulate.simulate(
			m.gen,
			n_sims,
			seed=seed * 10**10 + game_id,
			offset=m.offset(home, away),
			breaks=breaks,
		)
		boom = sim.filter(pl.col("exploded"))["game_id"].n_unique()
		n_boom += boom
		ok = sim.filter(~pl.col("exploded")).with_columns(
			(pl.col("type") % 2).alias("team")
		)
		box = box_16(ok) if isinstance(m, Model16) else boxscore.box_score(ok)
		frames.append(
			box.rename({"game_id": "sim"}).with_columns(
				pl.lit(game_id, dtype=pl.Int64).alias("game_id")
			)
		)
	tmp = Path(path).with_suffix(".tmp")
	pl.concat(frames).write_parquet(tmp)
	tmp.rename(path)  # only complete chunks ever have the final name
	return n_boom


# -- comparison ---------------------------------------------------------------


def long_stats(box: pl.DataFrame, keys: Sequence[str]) -> pl.DataFrame:
	"""Box scores (``keys``, ``team`` and counts) to long ``keys, side, stat,
	value`` rows; percentages with no attempts are dropped."""
	stats = [
		pl.col("PTS").cast(pl.Float64).alias("points"),
		pl.col("TOV").cast(pl.Float64).alias("turnovers"),
		pl.col("PF").cast(pl.Float64).alias("fouls"),
	]
	if "FGA" in box.columns:  # not in the 16-type layout
		stats += [
			(100 * pl.col("FGM") / pl.col("FGA")).alias("fg_pct"),
			pl.when(pl.col("3PA") > 0)
			.then(100 * pl.col("3PM") / pl.col("3PA"))
			.alias("three_pct"),
		]
	team = box.select(
		*keys,
		pl.when(pl.col("team") == 0)
		.then(pl.lit("home"))
		.otherwise(pl.lit("away"))
		.alias("side"),
		*stats,
	).unpivot(index=[*keys, "side"], variable_name="stat", value_name="value")
	wide = box.pivot(on="team", index=list(keys), values="PTS")
	margin = wide.select(
		*keys,
		pl.lit("game").alias("side"),
		pl.lit("margin").alias("stat"),
		(pl.col("0") - pl.col("1")).cast(pl.Float64).alias("value"),
	)
	return pl.concat([team, margin]).drop_nulls("value")


def compare(real: pl.DataFrame, sims: pl.DataFrame, seed: int) -> pl.DataFrame:
	"""Per game, side and stat: the real value against its simulations."""
	actual = real.rename({"value": "actual"})
	per = (
		sims.join(actual, on=["game_id", "side", "stat"])
		.group_by("game_id", "side", "stat")
		.agg(
			pl.col("actual").first(),
			pl.col("value").mean().alias("sim_mean"),
			pl.col("value").std().alias("sim_sd"),
			pl.col("value").quantile(0.1, interpolation="linear").alias("p10"),
			pl.col("value").quantile(0.9, interpolation="linear").alias("p90"),
			(pl.col("value") < pl.col("actual")).mean().alias("below"),
			(pl.col("value") == pl.col("actual")).mean().alias("tied"),
			pl.len().alias("n_sims"),
		)
		.sort("stat", "game_id", "side")
	)
	# Randomized PIT: counts tie often, so a tie lands uniformly inside its mass.
	u = np.random.default_rng(seed).random(per.height)
	return per.with_columns(
		(pl.col("below") + pl.Series(u) * pl.col("tied")).alias("pit")
	).drop("below", "tied")


def summarize(per: pl.DataFrame, stats: Sequence[tuple[str, str, str]]) -> pl.DataFrame:
	"""Per-stat calibration, pooled over sides.

	``slope`` regresses actual on simulated mean (1 if calibrated, below 1 if
	predictions are too spread out); ``spread_ratio`` is the RMSE over the
	typical simulated sd (1 if the simulated spread is right, above 1 if the
	simulations are overconfident); ``cover80`` is the share inside the
	simulated 80% interval (counts make it run a little above 80%).
	"""
	rows = []
	for stat, label, _ in stats:
		s = per.filter(pl.col("stat") == stat)
		a, p = s["actual"].to_numpy(), s["sim_mean"].to_numpy()
		err = a - p
		rmse = float(np.sqrt(np.mean(err**2)))
		rows.append(
			{
				"stat": label,
				"n": s.height,
				"actual_mean": float(a.mean()),
				"sim_mean": float(p.mean()),
				"r": float(np.corrcoef(a, p)[0, 1]),
				"slope": float(np.cov(a, p)[0, 1] / np.var(p, ddof=1)),
				"r2": float(1 - np.sum(err**2) / np.sum((a - a.mean()) ** 2)),
				"rmse": rmse,
				"spread_ratio": rmse
				/ float(np.sqrt(np.mean(s["sim_sd"].to_numpy() ** 2))),
				"cover80": float(
					((s["actual"] >= s["p10"]) & (s["actual"] <= s["p90"])).mean()
				),
			}
		)
	return pl.DataFrame(rows)


def markdown(summary: pl.DataFrame) -> str:
	head = (
		"| Stat | n | Actual mean | Sim. mean | $r$ | Slope | RMSE | Spread ratio "
		"| 80% coverage |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n"
	)
	body = "".join(
		f"| {r['stat']} | {r['n']:,} | {r['actual_mean']:.1f} | {r['sim_mean']:.1f} "
		f"| {r['r']:.2f} | {r['slope']:.2f} | {r['rmse']:.1f} "
		f"| {r['spread_ratio']:.2f} | {100 * r['cover80']:.0f}% |\n"
		for r in summary.iter_rows(named=True)
	)
	return head + body


# -- figures ------------------------------------------------------------------


def _grid(n: int, height: float) -> tuple[int, int, float]:
	"""Rows, columns and figure height for ``n`` panels at page width."""
	if n <= 4:
		return 1, n, height / 2
	return 2, 3, height


def scatter_figure(
	per: pl.DataFrame,
	summary: pl.DataFrame,
	stats: Sequence[tuple[str, str, str]],
	path: Path,
) -> None:
	"""Actual vs simulated mean, one panel per stat, with the y = x line."""
	rows, cols, h = _grid(len(stats), 5.0)
	fig, axes = plt.subplots(
		rows, cols, figsize=(PAGE, h), layout="constrained", squeeze=False
	)
	for ax, (stat, label, unit), row in zip(
		axes.flat, stats, summary.iter_rows(named=True), strict=True
	):
		s = per.filter(pl.col("stat") == stat)
		x, y = s["sim_mean"].to_numpy(), s["actual"].to_numpy()
		sns.scatterplot(x=x, y=y, ax=ax, s=3, color=BLUE, alpha=0.35, linewidth=0)
		lo = float(min(x.min(), y.min()))
		hi = float(max(x.max(), y.max()))
		pad = 0.04 * (hi - lo)
		lo, hi = lo - pad, hi + pad
		ax.plot([lo, hi], [lo, hi], color=MUTED, linestyle="--", linewidth=0.9)
		ax.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal")
		ax.set_title(f"{label} (per {unit})")
		ax.set_xlabel("simulated mean")
		ax.set_ylabel("actual")
		ax.text(
			0.03,
			0.97,
			f"r = {row['r']:.2f}\nslope = {row['slope']:.2f}",
			transform=ax.transAxes,
			va="top",
			color=MUTED,
		)
	save(fig, path)


def pit_figure(
	per: pl.DataFrame,
	stats: Sequence[tuple[str, str, str]],
	path: Path,
	bins: int = 10,
) -> None:
	"""PIT histograms, one panel per stat; flat at 1 when calibrated."""
	rows, cols, h = _grid(len(stats), 4.0)
	fig, axes = plt.subplots(
		rows,
		cols,
		figsize=(PAGE, h + 0.3 * (rows == 1)),
		layout="constrained",
		sharey=True,
		squeeze=False,
	)
	for ax, (stat, label, unit) in zip(axes.flat, stats, strict=True):
		pit = per.filter(pl.col("stat") == stat)["pit"].to_numpy()
		sns.histplot(
			x=pit,
			bins=bins,
			binrange=(0, 1),
			stat="density",
			ax=ax,
			color=BLUE,
			edgecolor="white",
			linewidth=1,
			alpha=1,
		)
		ax.axhline(1, color=MUTED, linestyle="--", linewidth=0.9)
		ax.set_xlim(0, 1)
		ax.set_title(f"{label} (per {unit})")
		ax.set_xlabel("PIT (share of sims below actual)")
		ax.set_ylabel("density")
	save(fig, path)


# -- main ---------------------------------------------------------------------


def fit_model(
	data: PlayData, train_ids: pl.Series, season: int, jobs: int
) -> boxscore.TeamModel:
	train = PlayData(
		games=data.games.filter(pl.col("game_id").is_in(train_ids.implode())),
		plays=data.plays.filter(pl.col("game_id").is_in(train_ids.implode())),
	)
	names = boxscore.team_names([season])
	return boxscore.fit(train, names, BETA, SLOW, rho=RHO, n_jobs=jobs)


def run_chunks(  # noqa: PLR0913, PLR0917
	todo: list[tuple[str, list[tuple[int, int, int]]]],
	model_path: Path,
	points: tuple[FloatArray, ...] | None,
	timeouts: list[Schedule] | None,
	n_sims: int,
	seed: int,
	jobs: int,
) -> None:
	"""Simulate the ``(path, games)`` chunks in worker processes."""
	t0, n_boom, done = time.time(), 0, 0
	# spawn, not fork: polars can deadlock in a forked child
	with ProcessPoolExecutor(
		jobs,
		mp_context=get_context("spawn"),
		initializer=_init_worker,
		initargs=(str(model_path), points, timeouts),
	) as pool:
		futures = [
			pool.submit(_simulate_chunk, path, c, n_sims, seed) for path, c in todo
		]
		for f in as_completed(futures):
			n_boom += f.result()
			done += 1
			left = (time.time() - t0) / done * (len(todo) - done) / 60
			print(
				f"chunk {done}/{len(todo)}, {left:.0f} min left, "
				f"{n_boom} exploded sims so far",
				flush=True,
			)


def report(
	out: Path,
	real_plays: pl.DataFrame,
	stats: Sequence[tuple[str, str, str]],
	seed: int,
) -> None:
	"""Compare the saved simulations with ``real_plays`` (the held-out games);
	write the tables and figures."""
	paths = sorted((out / "sims").glob("chunk_*.parquet"))
	sims = long_stats(pl.read_parquet(paths), ["game_id", "sim"])
	real_box = boxscore.box_score(
		real_plays.with_columns((pl.col("type") % 2).alias("team"))
	)
	real = long_stats(real_box, ["game_id"])
	keep = pl.col("stat").is_in([s for s, _, _ in stats])
	sims, real = sims.filter(keep), real.filter(keep)

	per = compare(real, sims, seed)
	per.write_parquet(out / "per_game.parquet")
	n_sims = per.group_by("game_id").agg(pl.col("n_sims").min())["n_sims"]
	print(
		f"{per['game_id'].n_unique()} games, {n_sims.min()}-{n_sims.max()} usable sims "
		"each (the rest exploded)",
		flush=True,
	)
	summary = summarize(per, stats)
	summary.write_csv(out / "summary.csv")
	(out / "summary.md").write_text(markdown(summary))
	print(markdown(summary))

	style()
	scatter_figure(per, summary, stats, FIG_DIR / "calibration_scatter.svg")
	pit_figure(per, stats, FIG_DIR / "calibration_pit.svg")


def main(argv: Sequence[str] | None = None) -> None:  # noqa: PLR0915
	p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
	p.add_argument("out", nargs="?")
	p.add_argument("--season", type=int, default=2025)
	p.add_argument("--sims", type=int, default=100, help="simulations per game")
	p.add_argument("--jobs", type=int, default=8)
	p.add_argument("--chunk", type=int, default=20, help="games per saved chunk")
	p.add_argument("--seed", type=int, default=0)
	p.add_argument(
		"--model", help="saved fit-teams model to use instead of fitting on train"
	)
	p.add_argument(
		"--layout",
		choices=("32", "16"),
		default="32",
		help="32: current play types; 16: the main text's saved fit (--z)",
	)
	p.add_argument(
		"--z",
		default=str(ROOT / "data/runs/allkinds/z_fast+slow_scores.npz"),
		help="16-type fit to simulate with --layout 16",
	)
	args = p.parse_args(argv)
	old = args.layout == "16"
	stats = STATS_16 if old else STATS

	default_out = "data/runs/calibration16" if old else "data/runs/calibration"
	out = Path(args.out or ROOT / default_out)
	(out / "sims").mkdir(parents=True, exist_ok=True)
	if old:
		model_path = Path(args.z)
	else:
		model_path = Path(args.model) if args.model else out / "model.npz"
	config = {
		"layout": args.layout,
		"season": args.season,
		"sims": args.sims,
		"seed": args.seed,
		"chunk": args.chunk,
		"model": str(model_path.resolve()),
	}
	cfg_path = out / "config.json"
	if cfg_path.exists() and json.loads(cfg_path.read_text()) != config:
		raise SystemExit(
			f"{out} holds a run with different settings ({cfg_path}); "
			"use another OUTDIR or delete it"
		)
	cfg_path.write_text(json.dumps(config, indent=1))

	t0 = time.time()
	d = load_dataset([args.season])
	data = PlayData(
		games=d.games, plays=build_plays(d.games, [args.season]), timeouts=d.timeouts
	)
	train_ids, test_ids = split_games(data.games["game_id"])
	print(f"{len(train_ids)} train / {len(test_ids)} held-out games", flush=True)

	points, timeouts = None, None
	if old:
		train = data.plays.filter(pl.col("game_id").is_in(train_ids.implode()))
		points = points_16(train)
		timeouts = timeout_schedules(data.timeouts, train_ids)
		print(
			f"timeouts: {np.mean([len(t[0]) for t in timeouts]):.1f} per training game",
			flush=True,
		)
	elif not model_path.exists():
		if args.model:
			raise SystemExit(f"no model at {model_path}")
		print("fitting the team model on the training games...", flush=True)
		fit_model(data, train_ids, args.season, args.jobs).save(model_path)
		print(f"saved {model_path} ({time.time() - t0:.0f}s)", flush=True)
	elif args.model:
		print(
			f"using {model_path}: if it was fit on the whole season, the "
			"comparison is in-sample",
			flush=True,
		)
	m = Model16(model_path, points) if points else boxscore.TeamModel.load(model_path)

	test = data.games.filter(pl.col("game_id").is_in(test_ids.implode())).sort(
		"game_id"
	)
	ids = test["game_id"].to_numpy().astype(np.int64)
	home = m.index.slot(test["home_team_id"].to_numpy().astype(np.int64))
	away = m.index.slot(test["away_team_id"].to_numpy().astype(np.int64))
	games = list(zip(ids.tolist(), home.tolist(), away.tolist(), strict=True))
	chunks = [games[i : i + args.chunk] for i in range(0, len(games), args.chunk)]
	todo = [
		(str(out / "sims" / f"chunk_{i:04d}.parquet"), c)
		for i, c in enumerate(chunks)
		if not (out / "sims" / f"chunk_{i:04d}.parquet").exists()
	]
	print(f"{len(chunks) - len(todo)}/{len(chunks)} chunks already done", flush=True)

	if todo:
		run_chunks(todo, model_path, points, timeouts, args.sims, args.seed, args.jobs)

	real_plays = data.plays.filter(pl.col("game_id").is_in(test_ids.implode()))
	report(out, real_plays, stats, args.seed)
	print(f"figures in {FIG_DIR}; total {time.time() - t0:.0f}s")


if __name__ == "__main__":
	main()

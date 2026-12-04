"""Matchup simulation: the generative model plus team ratings, and box scores.

:class:`TeamModel` is a :class:`~hawkes_cbb.simulate.GenModel` fit jointly with
the per-kind team ratings of :mod:`hawkes_cbb.ratings`: for a play type of kind
``k`` by team ``T`` against ``O`` the log-intensity gains ``o_k[T] + d_k[O]``.
Simulating a matchup is simulating the generative model with that per-type
offset (see :func:`hawkes_cbb.simulate.simulate`).

A box score is read off the simulated plays. Field goals are the rim, dunk,
jumper and three makes and misses. A free-throw trip is one ``ft`` event whose
points are the made free throws, and an and-one is folded into its shot, so
made free throws are the ``ft`` points plus each shot's points beyond its face
value; attempts add the ``ft_miss`` events.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from hawkes_cbb import multitype, ratings, simulate
from hawkes_cbb.baseline import FloatArray, IntArray
from hawkes_cbb.data import scan_pbp
from hawkes_cbb.plays import KINDS, N_KINDS, N_TYPES, SCORE_TYPES, PlayData

FG_KINDS = ("rim", "dunk", "jumper", "three")
FACE_VALUE = {"rim": 2, "dunk": 2, "jumper": 2, "three": 3, "ft": 0}


@dataclass(frozen=True)
class TeamModel:
	"""Generative model with per-kind team ratings ``o``, ``d`` of shape
	``(N_KINDS, n_slots)``; the last slot is the pooled "other" team."""

	gen: simulate.GenModel
	team_ids: IntArray  # sorted ids of rated teams; slot = position
	names: tuple[str, ...]  # display name (school and mascot) per rated team
	abbrevs: tuple[str, ...]
	schools: tuple[str, ...]
	o: FloatArray
	d: FloatArray

	@property
	def index(self) -> ratings.TeamIndex:
		return ratings.TeamIndex(self.team_ids)

	def offset(self, home: int, away: int) -> FloatArray:
		"""Per-type extra log-rate for rating slots ``home`` and ``away``."""
		out = np.empty(N_TYPES)
		out[0::2] = self.o[:, home] + self.d[:, away]
		out[1::2] = self.o[:, away] + self.d[:, home]
		return out

	def save(self, path: str | Path) -> None:
		np.savez(
			path,
			**self.gen.arrays(),
			team_ids=self.team_ids,
			names=np.asarray(self.names),
			abbrevs=np.asarray(self.abbrevs),
			schools=np.asarray(self.schools),
			o=self.o,
			d=self.d,
		)

	@classmethod
	def load(cls, path: str | Path) -> TeamModel:
		z = np.load(path)
		return cls(
			gen=simulate.GenModel.from_arrays(z, str(path)),
			team_ids=z["team_ids"],
			names=tuple(z["names"].tolist()),
			abbrevs=tuple(z["abbrevs"].tolist()),
			schools=tuple(z["schools"].tolist()),
			o=z["o"],
			d=z["d"],
		)

	def find(self, query: str) -> int:
		"""Rating slot of the team matching ``query`` (id, abbreviation or name)."""
		q = query.strip().lower()
		if q.isdigit() and int(q) in set(self.team_ids.tolist()):
			return int(np.searchsorted(self.team_ids, int(q)))
		for keys in (self.abbrevs, self.schools, self.names):
			hits = [i for i, k in enumerate(keys) if k.lower() == q]
			if len(hits) == 1:
				return hits[0]
		word = re.compile(rf"\b{re.escape(q)}\b")
		hits = [i for i, n in enumerate(self.names) if word.search(n.lower())]
		if len(hits) == 1:
			return hits[0]
		if not hits:
			msg = f"no rated team matches {query!r}"
		else:
			opts = ", ".join(f"{self.names[i]} ({self.abbrevs[i]})" for i in hits[:12])
			msg = f"{query!r} is ambiguous: {opts}"
		raise LookupError(msg)


def team_names(seasons: Iterable[int] | None = None) -> pl.DataFrame:
	"""``team_id, name, school, abbrev`` for every team in ``seasons`` (most
	common spelling; ``name`` is the school and mascot)."""
	lf = scan_pbp(None if seasons is None else list(seasons))
	sides = [
		lf.select(
			pl.col(f"{s}_team_id").alias("team_id"),
			pl.concat_str(
				pl.col(f"{s}_team_name"), pl.col(f"{s}_team_mascot"), separator=" "
			).alias("name"),
			pl.col(f"{s}_team_name").alias("school"),
			pl.col(f"{s}_team_abbrev").alias("abbrev"),
		)
		for s in ("home", "away")
	]
	return (
		pl.concat(sides)
		.group_by("team_id", "name", "school", "abbrev")
		.len()
		.sort("len", descending=True)
		.unique("team_id", keep="first")
		.select("team_id", "name", "school", "abbrev")
		.sort("team_id")
		.collect()
	)


_FIT: list[object] = []  # (shared, slots, n_slots, rho) for forked workers


def _fit_kind(k: int) -> FloatArray:
	sh, slots, n_slots, rho = _FIT
	s = ratings.sides_from_slots(sh, slots, n_slots, k)  # type: ignore[arg-type]
	return ratings.fit(s, rho)  # type: ignore[arg-type]


def fit(  # noqa: PLR0913
	data: PlayData,
	names: pl.DataFrame,
	beta: float,
	slow_betas: Sequence[float] = (),
	*,
	rho: float = 0.01,
	min_games: int = ratings.MIN_GAMES,
	n_jobs: int = 1,
) -> TeamModel:
	"""Fit every kind with team ratings on all of ``data`` (game clock, no gaps).

	Slow timescales are over the score types. ``names`` is :func:`team_names`.
	"""
	index = ratings.TeamIndex.build(data.games, min_games)
	sh = multitype.shared_data(
		data,
		beta,
		tuple(range(N_TYPES)),
		slow_betas=slow_betas,
		slow_sources=SCORE_TYPES,
	)
	_FIT[:] = [sh, ratings.game_slots(sh, data.games, index), index.n_slots, rho]
	try:
		zs = ratings._map(_fit_kind, [(k,) for k in range(N_KINDS)], n_jobs)
	finally:
		_FIT.clear()
	n_x = multitype.N_THETA + N_TYPES + len(sh.slow_betas) * len(SCORE_TYPES)
	x = np.zeros((N_TYPES, n_x))
	o = np.zeros((N_KINDS, index.n_slots))
	d = np.zeros((N_KINDS, index.n_slots))
	for k, z in enumerate(zs):
		x[2 * k], x[2 * k + 1] = z[:n_x], z[n_x : 2 * n_x]
		o[k], d[k] = z[2 * n_x : 2 * n_x + index.n_slots], z[2 * n_x + index.n_slots :]
	gen = simulate.GenModel(
		beta,
		sh.slow_betas,
		SCORE_TYPES,
		x,
		simulate.empirical_points(data.plays),
	)
	lookup = pl.DataFrame({"team_id": index.team_ids}).join(
		names.with_columns(pl.col("team_id").cast(pl.Int64)), on="team_id", how="left"
	)
	return TeamModel(
		gen=gen,
		team_ids=index.team_ids,
		names=tuple(n or str(t) for t, n in lookup.select("team_id", "name").rows()),
		abbrevs=tuple(a or "" for a in lookup["abbrev"]),
		schools=tuple(c or "" for c in lookup["school"]),
		o=o,
		d=d,
	)


def matchup(  # noqa: PLR0913
	m: TeamModel, a: int, b: int, n_games: int, seed: int = 0, *, neutral: bool = False
) -> pl.DataFrame:
	"""Simulated plays of ``a`` hosting ``b`` (slots), with a ``team`` column
	(0 for ``a``, 1 for ``b``). ``neutral`` alternates which side is home."""
	frames = []
	n_home = n_games - n_games // 2 if neutral else n_games
	for host, n, flip in ((a, n_home, False), (b, n_games - n_home, True)):
		if n == 0:
			continue
		guest = b if host == a else a
		sim = simulate.simulate(m.gen, n, seed + int(flip), m.offset(host, guest))
		side = pl.col("type") % 2
		frames.append(
			sim.with_columns(
				(1 - side if flip else side).alias("team"),
				(pl.col("game_id") + (n_home if flip else 0)).alias("game_id"),
			)
		)
	return pl.concat(frames)


def box_score(plays: pl.DataFrame) -> pl.DataFrame:
	"""Per game and ``team``: counting stats (``plays`` needs ``game_id, team,
	type, points``)."""
	kind = (pl.col("type") // 2).replace_strict(dict(enumerate(KINDS)))
	ev = plays.with_columns(kind.alias("kind"))

	def n(*kinds: str) -> pl.Expr:
		return pl.col("kind").is_in(kinds).sum()

	extra = (
		pl.col("points")
		- pl.col("kind").replace_strict(FACE_VALUE, default=0, return_dtype=pl.Int64)
	).clip(lower_bound=0)
	ftm = extra.filter(pl.col("kind").is_in([*FG_KINDS, "ft"])).sum()
	misses = tuple(f"{k}_miss" for k in FG_KINDS)
	return (
		ev.group_by("game_id", "team")
		.agg(
			pl.col("points").sum().alias("PTS"),
			n(*FG_KINDS).alias("FGM"),
			n(*FG_KINDS, *misses).alias("FGA"),
			n("three").alias("3PM"),
			n("three", "three_miss").alias("3PA"),
			ftm.alias("FTM"),
			(ftm + n("ft_miss")).alias("FTA"),
			n("rim", "dunk").alias("RimM"),
			n("rim", "dunk", "rim_miss", "dunk_miss").alias("RimA"),
			n("dunk").alias("DNK"),
			n("oreb").alias("OREB"),
			n("dreb").alias("DREB"),
			n("turnover").alias("TOV"),
			n("steal").alias("STL"),
			n("block").alias("BLK"),
			n("foul").alias("PF"),
		)
		.with_columns((pl.col("OREB") + pl.col("DREB")).alias("REB"))
		.sort("game_id", "team")
	)


def summarize(box: pl.DataFrame, labels: Sequence[str]) -> pl.DataFrame:
	"""Average box score per team over the games (percentages from totals),
	one column per team."""
	mean = box.group_by("team").agg(pl.exclude("game_id").mean()).sort("team")
	tot = box.group_by("team").agg(pl.exclude("game_id").sum()).sort("team")

	def pct(made: str, att: str) -> list[float]:
		return (100 * tot[made] / tot[att]).to_list()

	rows: list[tuple[str, list[float]]] = [
		("PTS", mean["PTS"].to_list()),
		("FGM-FGA", []),
		("FG%", pct("FGM", "FGA")),
		("3PM-3PA", []),
		("3P%", pct("3PM", "3PA")),
		("FTM-FTA", []),
		("FT%", pct("FTM", "FTA")),
		("Rim FG%", pct("RimM", "RimA")),
		("Dunks", mean["DNK"].to_list()),
	]
	pairs = {
		"FGM-FGA": ("FGM", "FGA"),
		"3PM-3PA": ("3PM", "3PA"),
		"FTM-FTA": ("FTM", "FTA"),
	}
	for stat in ("OREB", "DREB", "REB", "TOV", "STL", "BLK", "PF"):
		rows.append((stat, mean[stat].to_list()))
	out: dict[str, list[str]] = {"": [r[0] for r in rows]}
	for t, label in enumerate(labels):
		col = []
		for stat, vals in rows:
			if stat in pairs:
				made, att = pairs[stat]
				col.append(f"{mean[made][t]:.1f}-{mean[att][t]:.1f}")
			else:
				col.append(f"{vals[t]:.1f}")
		out[label] = col
	return pl.DataFrame(out)


def outcome(box: pl.DataFrame) -> dict[str, float]:
	"""Win share of team 0 and the margin distribution (team 0 minus team 1)."""
	wide = box.pivot(on="team", index="game_id", values="PTS")
	margin = (wide["0"] - wide["1"]).to_numpy()
	return {
		"win0": float((margin > 0).mean()),
		"margin_mean": float(margin.mean()),
		"margin_p10": float(np.quantile(margin, 0.1)),
		"margin_p90": float(np.quantile(margin, 0.9)),
	}

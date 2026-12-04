"""Multi-type event table: every play that matters for possession, one clock.

Event types are a play ``kind`` by the side that did it, indexed
``kind * 2 + side`` (home = 0, away = 1):

- scores, split by shot: ``rim`` (layup or tip), ``dunk``, ``jumper`` (two-point
  jump shot), ``three``, and ``ft`` (a free-throw trip, merged as in
  :func:`hawkes_cbb.preprocess.collapse_free_throws`). An and-one free throw
  joins its shot, so the event keeps the shot's kind with the trip's points.
- misses, split the same way: ``rim_miss``, ``dunk_miss``, ``jumper_miss``,
  ``three_miss`` (from ESPN's "missed Three Point ..." text) and ``ft_miss``
  (one missed free throw; misses are not merged into trips)
- ``dreb`` / ``oreb``: defensive or offensive rebound, by the rebounding side
- ``turnover``: by the side that lost the ball; ``steal`` by the side that took it
- ``block``: by the blocking side; ``foul``: by the fouling side

``team_id`` on each play is the acting team, which the data bear out: a
defensive rebound follows a miss by the other team 92% of the time, a steal
follows a turnover by the other team 99.9% of the time, and so on.

All plays share one time axis. Plays in the same clock second are spread evenly
over it in ESPN's play order, so a miss, its rebound and the next shot keep
their order.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import polars as pl

from hawkes_cbb.data import scan_pbp
from hawkes_cbb.preprocess import (
	TRIP_WINDOW_SECONDS,
	_empty_timeouts,
	_period_length,
	_with_second,
	collapse_free_throws,
)

SCORE_KINDS = ("rim", "dunk", "jumper", "three", "ft")
MISS_KINDS = tuple(f"{k}_miss" for k in SCORE_KINDS)
KINDS = (
	*SCORE_KINDS,
	*MISS_KINDS,
	"dreb",
	"oreb",
	"turnover",
	"steal",
	"block",
	"foul",
)
N_KINDS = len(KINDS)
N_TYPES = 2 * N_KINDS
# Score kinds come first, so score types are 0 .. N_SCORE_TYPES - 1.
N_SCORE_TYPES = 2 * len(SCORE_KINDS)
SCORE_TYPES = tuple(range(N_SCORE_TYPES))
FIELD_GOALS = ("JumpShot", "LayUpShot", "DunkShot", "TipShot")
KIND_OF_PLAY = {
	"Defensive Rebound": "dreb",
	"Offensive Rebound": "oreb",
	"Lost Ball Turnover": "turnover",
	"Steal": "steal",
	"Block Shot": "block",
	"PersonalFoul": "foul",
	"Technical Foul": "foul",
}
RAW_TYPES = (*FIELD_GOALS, "MadeFreeThrow", *KIND_OF_PLAY)


def type_index(kind: str, side: int) -> int:
	return KINDS.index(kind) * 2 + side


def is_score(type_: int) -> bool:
	return type_ < N_SCORE_TYPES


def type_name(index: int) -> str:
	return f"{KINDS[index // 2]}_{'home' if index % 2 == 0 else 'away'}"


@dataclass(frozen=True)
class PlayData:
	"""``games`` as in :class:`~hawkes_cbb.preprocess.Dataset`; ``plays`` has
	``game_id, season, type, points, period, t, margin, play`` sorted by
	``(game_id, t)``. ``margin`` is home minus away just before the play and
	``points`` is nonzero only for scores. ``timeouts`` is as in
	:class:`~hawkes_cbb.preprocess.Dataset` and may be empty."""

	games: pl.DataFrame
	plays: pl.DataFrame
	timeouts: pl.DataFrame = field(default_factory=_empty_timeouts)


def build_plays(
	games: pl.DataFrame,
	seasons: Iterable[int] | None = None,
	trip_window: float = TRIP_WINDOW_SECONDS,
) -> pl.DataFrame:
	"""All typed plays for ``games`` on one tie-broken time axis."""
	made = pl.col("scoring_play") & (pl.col("score_value") > 0)
	three = (
		pl.when(made)
		.then(pl.col("score_value") >= 3)
		# ESPN's text says "Three Point" through 2026, "three point" from 2027.
		.otherwise(pl.col("text").str.contains("(?i)three point"))
	)
	shot = (
		pl.when(
			(pl.col("type_text") == "MadeFreeThrow")
			| (made & (pl.col("score_value") == 1))
		)
		.then(pl.lit("ft"))
		.when(three)
		.then(pl.lit("three"))
		.when(pl.col("type_text") == "DunkShot")
		.then(pl.lit("dunk"))
		.when(pl.col("type_text") == "JumpShot")
		.then(pl.lit("jumper"))
		.otherwise(pl.lit("rim"))  # LayUpShot, TipShot
	)
	kind = (
		pl.when(made)
		.then(shot)
		.when(pl.col("type_text").is_in([*FIELD_GOALS, "MadeFreeThrow"]))
		.then(pl.concat_str(shot, pl.lit("_miss")))
		.otherwise(pl.col("type_text").replace_strict(KIND_OF_PLAY, default=None))
	)
	side = pl.when(pl.col("team_id") == pl.col("home_team_id")).then(0).otherwise(1)
	raw = (
		scan_pbp(seasons)
		.filter(pl.col("type_text").is_in(RAW_TYPES))
		.join(games.lazy().select("game_id"), on="game_id", how="semi")
		.filter(
			(pl.col("team_id") == pl.col("home_team_id"))
			| (pl.col("team_id") == pl.col("away_team_id"))
		)
		.select(
			"game_id",
			"season",
			kind.alias("kind"),
			side.alias("side"),
			pl.col("game_play_number").alias("play"),
			"period_number",
			"clock_display_value",
			pl.when(made).then(pl.col("score_value")).otherwise(0).alias("points"),
			pl.col("home_score"),
			pl.col("away_score"),
		)
	)
	ev = _with_second(raw).collect()
	ev = ev.filter(pl.col("remaining") <= _period_length(pl.col("period")))
	ev = ev.sort("game_id", "play")

	signed = (
		pl.when(pl.col("side") == 0).then(pl.col("points")).otherwise(-pl.col("points"))
	)
	ev = ev.with_columns(
		(pl.col("home_score") - pl.col("away_score") - signed).alias("margin")
	)

	scoring = pl.col("kind").is_in(SCORE_KINDS)
	scores = ev.filter(scoring)
	# A merged trip keeps its first play, and with it the first shot's kind.
	merged = collapse_free_throws(scores, trip_window).join(
		scores.select("game_id", "play", "kind"), on=["game_id", "play"]
	)
	rest = ev.filter(~scoring)
	cols = [
		"game_id",
		"season",
		"kind",
		"side",
		"points",
		"period",
		"second",
		"margin",
		"play",
	]
	plays = pl.concat(
		[
			merged.select(cols),
			rest.select(cols),
		]
	).sort("game_id", "play")

	# Spread plays sharing a clock second over (lo, lo + 1) in play order.
	plays = plays.with_columns(
		pl.max_horizontal(pl.col("second") - 1, pl.lit(0.0)).alias("lo")
	)
	rank = pl.int_range(pl.len()).over("game_id", "lo")
	n_tied = pl.len().over("game_id", "lo")
	order = {k: i for i, k in enumerate(KINDS)}
	return (
		plays.with_columns(
			pl.col("kind").replace_strict(order).cast(pl.Int64).alias("k"),
		)
		.select(
			"game_id",
			"season",
			(pl.col("k") * 2 + pl.col("side")).alias("type"),
			"points",
			"period",
			(pl.col("lo") + (rank + 1) / (n_tied + 1)).alias("t"),
			"margin",
			"play",
		)
		.sort("game_id", "t")
	)

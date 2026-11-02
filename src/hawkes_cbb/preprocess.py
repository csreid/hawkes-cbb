"""Turn raw play-by-play into point-process data.

Time is *game-clock* time: seconds of play elapsed since tip-off, with
halftime and overtime breaks removed by construction. Stoppages (timeouts,
fouls, dead balls) don't advance the game clock either, so the clock already
excludes them; no wall-clock gap removal is needed. Timeouts are kept
separately (``Dataset.timeouts``) so the Hawkes model can let excitation decay
across them.

ESPN clocks have one-second resolution, so several scores can share a
timestamp. We keep the order ESPN recorded (``game_play_number``) and spread
tied events evenly over the second they fall in, giving strictly increasing
times, as a continuous-time likelihood requires.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import polars as pl

from hawkes_cbb.data import scan_pbp, scoring_events

HALF_SECONDS = 1200
OVERTIME_SECONDS = 300
REGULATION_SECONDS = 2 * HALF_SECONDS
TIMEOUT_TYPES = ("OfficialTVTimeOut", "ShortTimeOut", "RegularTimeOut")
TRIP_WINDOW_SECONDS = 3.0


def _empty_timeouts() -> pl.DataFrame:
	return pl.DataFrame(
		schema={"game_id": pl.Int32, "kind": pl.String, "t": pl.Float64}
	)


@dataclass(frozen=True)
class Dataset:
	"""``games`` has one row per usable game; ``events`` one row per scoring trip.

	Event columns: ``game_id, season, side, points, n_plays, period, t, margin``.
	``margin`` is home minus away score just before the event, ``n_plays`` the
	number of scores merged into it (free-throw trips), and ``t`` lies in
	``(0, games.duration]`` for the event's game. ``play`` is the ESPN play number
	of the trip's first score.

	``timeouts`` has ``game_id, kind, t`` (``kind`` is the ESPN play type) with
	``t`` on the same clock as ``events.t``, ordered correctly among scores that
	share a clock second. It may be empty.
	"""

	games: pl.DataFrame
	events: pl.DataFrame
	timeouts: pl.DataFrame = field(default_factory=_empty_timeouts)


def _period_length(period: pl.Expr) -> pl.Expr:
	return pl.when(period <= 2).then(HALF_SECONDS).otherwise(OVERTIME_SECONDS)


def _period_start(period: pl.Expr) -> pl.Expr:
	"""Game-clock seconds elapsed before this period begins."""
	return (
		pl.when(period <= 2)
		.then((period - 1) * HALF_SECONDS)
		.otherwise(REGULATION_SECONDS + (period - 3) * OVERTIME_SECONDS)
	)


def _with_second(lf: pl.LazyFrame) -> pl.LazyFrame:
	"""Add ``remaining`` (clock seconds), ``period`` and ``second`` (game-clock
	seconds elapsed at the play) from the raw clock columns."""
	minutes, seconds = (
		pl.col("clock_display_value").str.split(":").list.get(i).cast(pl.Int32)
		for i in (0, 1)
	)
	period = pl.col("period_number")
	return lf.with_columns(
		(minutes * 60 + seconds).alias("remaining"), period.alias("period")
	).with_columns(
		(_period_start(period) + _period_length(period) - pl.col("remaining"))
		.cast(pl.Float64)
		.alias("second")
	)


def build_games(seasons: Iterable[int] | None = None) -> pl.DataFrame:
	"""Per-game metadata, including observation window length in seconds."""
	return (
		scan_pbp(seasons)
		.group_by("game_id")
		.agg(
			pl.col("season").first(),
			pl.col("game_date").first(),
			pl.col("home_team_id").first(),
			pl.col("away_team_id").first(),
			pl.col("period_number").max().alias("n_periods"),
		)
		.filter(pl.col("n_periods") >= 2)
		.with_columns(
			_period_start(pl.col("n_periods") + 1).cast(pl.Float64).alias("duration")
		)
		.sort("game_id")
		.collect()
	)


def collapse_free_throws(
	ev: pl.DataFrame, window: float = TRIP_WINDOW_SECONDS
) -> pl.DataFrame:
	"""Merge each free-throw trip (and an and-one) into one possession event.

	``ev`` needs ``game_id, season, side, points, period, second, margin, play``
	in play order. A one-point score joins the immediately preceding score when
	that score is by the same side in the same period, with no opposing score
	between, and at most ``window`` clock seconds earlier. This covers free-throw
	pairs and triples (1, 1, 1) and an and-one (2 or 3 followed by 1); a lone
	free throw stays its own event. The clock is stopped during free throws, but
	ESPN sometimes stamps a later shot a second or two after the first, so exact
	clock equality misses a lot of them; the window is where the gap histogram
	runs out of free-throw fragments and turns into separate possessions.

	The merged event keeps the first score's time and pre-score margin, and
	``points`` becomes the trip total (``n_plays`` counts the scores merged).
	"""
	prev = pl.col("second").shift(1).over("game_id")
	joins = (
		(pl.col("points") == 1)
		& (pl.col("side") == pl.col("side").shift(1).over("game_id"))
		& (pl.col("period") == pl.col("period").shift(1).over("game_id"))
		& (pl.col("second") - prev <= window)
	)
	return (
		ev.with_columns((~joins.fill_null(value=False)).cum_sum().alias("trip"))
		.group_by("trip", maintain_order=True)
		.agg(
			pl.col("game_id").first(),
			pl.col("season").first(),
			pl.col("side").first(),
			pl.col("points").sum(),
			pl.col("period").first(),
			pl.col("second").first(),
			pl.col("margin").first(),
			pl.col("play").first(),
			pl.len().alias("n_plays"),
		)
		.drop("trip")
	)


def build_events(
	seasons: Iterable[int] | None = None,
	games: pl.DataFrame | None = None,
	*,
	collapse_trips: bool = True,
	trip_window: float = TRIP_WINDOW_SECONDS,
) -> pl.DataFrame:
	"""Scoring events with elapsed time, tie-broken and validated.

	With ``collapse_trips`` (the default) free-throw trips become single
	possession-level events; see :func:`collapse_free_throws`.
	"""
	if games is None:
		games = build_games(seasons)
	ev = _with_second(
		scoring_events(seasons).join(
			games.lazy().select("game_id"), on="game_id", how="semi"
		)
	).collect()

	# Drop games with impossible clocks (e.g. quarter-format games) or events
	# recorded out of clock order.
	ev = ev.sort("game_id", "game_play_number")
	bad = (
		ev.with_columns(
			(pl.col("remaining") > _period_length(pl.col("period"))).alias("range"),
			(pl.col("second").diff().over("game_id") < 0).alias("order"),
		)
		.filter(pl.col("range") | pl.col("order"))
		.select("game_id")
		.unique()
	)
	ev = ev.join(bad, on="game_id", how="anti")

	signed = (
		pl.when(pl.col("side") == "home")
		.then(pl.col("points"))
		.otherwise(-pl.col("points"))
	)
	ev = ev.select(
		"game_id",
		"season",
		"side",
		"points",
		"period",
		"second",
		(pl.col("home_score") - pl.col("away_score") - signed).alias("margin"),
		pl.col("game_play_number").alias("play"),
	)
	if collapse_trips:
		ev = collapse_free_throws(ev, trip_window)
	else:
		ev = ev.with_columns(pl.lit(1, dtype=pl.UInt32).alias("n_plays"))

	# Spread the k-th of n events sharing a second over (lo, lo + 1), where lo is
	# the start of the preceding second (clamped so tip-off stays at t > 0).
	ev = ev.with_columns(
		pl.max_horizontal(pl.col("second") - 1, pl.lit(0.0)).alias("lo")
	)
	rank = pl.int_range(pl.len()).over("game_id", "lo")
	n_tied = pl.len().over("game_id", "lo")
	return ev.select(
		"game_id",
		"season",
		"side",
		"points",
		"n_plays",
		"period",
		(pl.col("lo") + (rank + 1) / (n_tied + 1)).alias("t"),
		"margin",
		"play",
	)


def build_timeouts(
	events: pl.DataFrame,
	seasons: Iterable[int] | None = None,
) -> pl.DataFrame:
	"""Timeouts on the events' clock, ordered among scores in the same second.

	Scores sharing a clock second are spread over that second at positions
	``(k + 1) / (n + 1)``; a timeout is placed between the scores that precede
	and follow it in ESPN's play order, so a timeout called right after a score
	lands after it.
	"""
	raw = _with_second(
		scan_pbp(seasons)
		.filter(pl.col("type_text").is_in(TIMEOUT_TYPES))
		.select(
			"game_id",
			pl.col("type_text").alias("kind"),
			pl.col("game_play_number").alias("play"),
			"period_number",
			"clock_display_value",
		)
	).collect()
	raw = raw.filter(pl.col("remaining") <= _period_length(pl.col("period")))
	raw = raw.join(events.select("game_id").unique(), on="game_id", how="semi")
	raw = raw.with_columns(
		pl.max_horizontal(pl.col("second") - 1, pl.lit(0.0)).alias("lo")
	).with_row_index("id")

	nearby = events.select(
		"game_id", pl.col("t").floor().alias("lo"), pl.col("play").alias("ev_play")
	)
	placed = (
		raw.join(nearby, on=["game_id", "lo"], how="left")
		.group_by("id")
		.agg(
			pl.col("ev_play").count().alias("n"),
			(pl.col("ev_play") < pl.col("play").first()).sum().alias("before"),
		)
	)
	return (
		raw.join(placed, on="id")
		.select(
			"game_id",
			"kind",
			(pl.col("lo") + (pl.col("before") + 0.5) / (pl.col("n") + 1)).alias("t"),
		)
		.sort("game_id", "t")
	)


def load_dataset(seasons: Iterable[int] | None = None) -> Dataset:
	"""Games and events for ``seasons`` (default: configured seasons).

	Games with no usable events are dropped from ``games`` as well.
	"""
	seasons = None if seasons is None else list(seasons)
	games = build_games(seasons)
	events = build_events(seasons, games)
	games = games.join(events.select("game_id").unique(), on="game_id", how="semi")
	timeouts = build_timeouts(events, seasons)
	return Dataset(games=games, events=events, timeouts=timeouts)

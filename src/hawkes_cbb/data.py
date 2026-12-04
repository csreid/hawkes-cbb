"""Access to hoopR / SportsDataverse men's college basketball play-by-play.

hoopR publishes one parquet file per season as a GitHub release asset. We
mirror those files into ``data/raw`` on demand and expose them as polars
LazyFrames, so callers never think about URLs or caching.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from datetime import date
from pathlib import Path

import httpx
import polars as pl

RELEASE_URL = (
	"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/"
	"espn_mens_college_basketball_pbp"
)
FIRST_SEASON = 2002
REGULAR_SEASON = 2
POSTSEASON = 3

DEFAULT_SEASONS = (2023, 2024, 2025)
SEASON_START_MONTH = 11  # first regular-season games are in early November

# Repo root when running from a checkout; override with HAWKES_CBB_DATA.
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"


def data_dir() -> Path:
	return Path(os.environ.get("HAWKES_CBB_DATA", DEFAULT_DATA_DIR))


def parse_seasons(spec: str) -> list[int]:
	"""Parse ``"2023-2025"``, ``"2021,2024"`` or a mix (``"2019,2022-2024"``)."""
	seasons: list[int] = []
	for part in spec.split(","):
		lo, sep, hi = part.strip().partition("-")
		seasons.extend(range(int(lo), int(hi) + 1) if sep else [int(lo)])
	return seasons


def default_seasons() -> list[int]:
	"""Seasons used when none are given; override with HAWKES_CBB_SEASONS."""
	spec = os.environ.get("HAWKES_CBB_SEASONS")
	return parse_seasons(spec) if spec else list(DEFAULT_SEASONS)


def current_season(today: date | None = None) -> int:
	"""The season in progress on ``today``, or the last one if it's the offseason.

	hoopR names a season for the year it ends: 2026-27 is ``2027``.
	"""
	today = today or date.today()
	return today.year + 1 if today.month >= SEASON_START_MONTH else today.year


def season_path(season: int) -> Path:
	return data_dir() / f"play_by_play_{season}.parquet"


def fetch_season(season: int, *, force: bool = False) -> Path:
	"""Download one season's parquet file if not already cached."""
	if season < FIRST_SEASON:
		raise ValueError(f"No play-by-play data before {FIRST_SEASON}, got {season}")
	path = season_path(season)
	if path.exists() and not force:
		return path

	path.parent.mkdir(parents=True, exist_ok=True)
	tmp = path.with_suffix(".parquet.part")
	url = f"{RELEASE_URL}/{path.name}"
	with httpx.stream("GET", url, follow_redirects=True, timeout=60) as resp:
		resp.raise_for_status()
		with tmp.open("wb") as f:
			for chunk in resp.iter_bytes(1 << 20):
				f.write(chunk)
	tmp.replace(path)
	return path


def fetch_seasons(seasons: Iterable[int], *, force: bool = False) -> list[Path]:
	return [fetch_season(s, force=force) for s in seasons]


def scan_pbp(
	seasons: Iterable[int] | None = None,
	*,
	regular_season_only: bool = True,
	download: bool = True,
) -> pl.LazyFrame:
	"""Lazily scan raw play-by-play rows for the given seasons.

	Rows are the raw hoopR schema (one row per ESPN play). ``seasons=None``
	uses :func:`default_seasons`. Set ``download=False`` to fail rather than
	hit the network when a season is missing.
	"""
	paths: list[Path] = []
	for s in default_seasons() if seasons is None else seasons:
		p = fetch_season(s) if download else season_path(s)
		if not p.exists():
			raise FileNotFoundError(f"{p} missing; run `hawkes-cbb fetch {s}`")
		paths.append(p)
	if not paths:
		raise ValueError("No seasons given")

	# Column sets differ between seasons, so union them rather than trusting the
	# first file's schema.
	lf = pl.concat([pl.scan_parquet(p) for p in paths], how="diagonal_relaxed")
	if regular_season_only:
		lf = lf.filter(pl.col("season_type") == REGULAR_SEASON)
	return lf


def scoring_events(
	seasons: Iterable[int] | None = None, **kwargs: bool
) -> pl.LazyFrame:
	"""Scoring plays only, with the columns the Hawkes model needs.

	``side`` is ``"home"`` or ``"away"``; plays with no team attribution are
	dropped. Raw ordering (``game_id``, ``game_play_number``) is preserved;
	clock conversion and tie-breaking are left to the preprocessing stage.
	"""
	return (
		scan_pbp(seasons, **kwargs)
		.filter(pl.col("scoring_play") & (pl.col("score_value") > 0))
		.filter(
			(pl.col("team_id") == pl.col("home_team_id"))
			| (pl.col("team_id") == pl.col("away_team_id"))
		)
		.select(
			"game_id",
			"season",
			"game_date",
			"game_play_number",
			"period_number",
			"clock_display_value",
			"start_game_seconds_remaining",
			pl.when(pl.col("team_id") == pl.col("home_team_id"))
			.then(pl.lit("home"))
			.otherwise(pl.lit("away"))
			.alias("side"),
			pl.col("score_value").alias("points"),
			"home_score",
			"away_score",
			"type_text",
		)
		.sort("game_id", "game_play_number")
	)

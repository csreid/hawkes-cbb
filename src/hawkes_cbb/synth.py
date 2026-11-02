"""Synthetic men's college basketball play-by-play, in the hoopR raw schema.

Games are simulated possession by possession, *not* from a Hawkes process, so
fitting a Hawkes model to them is a real test of whether the pipeline can
recover structure. Possessions alternate (with occasional offensive
rebounds), each lasting a few to ~30 seconds of game clock, so scoring has
the same dead time after a score as real games. A possession ends in a score
with a probability that depends only on home advantage and, optionally:

- ``team_sd``: a fixed per-game, per-team strength (a realistic confound that
  clusters scoring within a game without any momentum), and
- ``momentum``: a log-odds boost ``momentum * h`` for the scoring team, where
  ``h`` counts that team's recent scoring trips and decays with time constant
  ``tau`` seconds. This is the planted self-excitation.

Timeouts are emitted as in real data: scheduled TV timeouts at the first
stoppage after the 16/12/8/4 minute marks of each half, and team timeouts
called by the side that just conceded, more often after a run. They never
change the scoring probability directly. With ``break_decay`` momentum decays
across every break (timeouts, halftime, pre-overtime) by the gap in ``gaps``;
with ``timeout_cancels`` a team timeout also zeroes the opponent's momentum.

The null model is ``momentum=0``. Output goes through the same code as real
data: clock strings are whole seconds, free throws are separate plays, and
ties are left for the preprocessing stage to break.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

from hawkes_cbb.data import season_path
from hawkes_cbb.hawkes import ClockGaps

HALF_SECONDS = 1200
OVERTIME_SECONDS = 300
HOME_TEAM_ID = 1
AWAY_TEAM_ID = 2
POSSESSION_MEAN = 17.0
POSSESSION_SHAPE = 4.0
POSSESSION_MIN = 3.0
SHOT_CLOCK = 30.0
OFFENSIVE_REBOUND = 0.25
BASE_LOGIT = -0.18  # ~46% of possessions end in a scoring trip
HOME_ADVANTAGE = 0.08
P_FT_PAIR = 0.12  # share of two-point trips that are two free throws
P_AND_ONE = 0.04
POINTS_PROBS = (0.09, 0.65, 0.26)  # a scoring trip is worth 1, 2 or 3 points
TV_MARKS = (240.0, 480.0, 720.0, 960.0)  # elapsed seconds in a half (16/12/8/4 left)
TEAM_TIMEOUT_BASE = 0.01  # after conceding a score
TEAM_TIMEOUT_PER_RUN = 0.015  # extra call probability per unit of the scorer's streak
TURNOVER_TIMEOUT_BASE = 0.02  # after losing the ball without a score
TURNOVER_TIMEOUT_PER_RUN = 0.02  # extra per unit of the *other* side's streak
TV_MAX_DELAY = 60.0  # take a TV timeout after a score if none came sooner
P_SHORT_TIMEOUT = 0.86

SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
	"game_play_number": pl.Int32,
	"type_text": pl.String,
	"away_score": pl.Int32,
	"home_score": pl.Int32,
	"period_number": pl.Int32,
	"clock_display_value": pl.String,
	"scoring_play": pl.Boolean,
	"score_value": pl.Int32,
	"team_id": pl.Int32,
	"game_id": pl.Int32,
	"season": pl.Int32,
	"season_type": pl.Int32,
	"home_team_id": pl.Int32,
	"away_team_id": pl.Int32,
	"game_date": pl.Date,
	"start_game_seconds_remaining": pl.Int32,
}


@dataclass(frozen=True)
class SynthConfig:
	"""Parameters of the possession simulator."""

	n_games: int = 3000
	seed: int = 0
	season: int = 3000
	momentum: float = 0.0
	tau: float = 90.0
	team_sd: float = 0.15
	timeouts: bool = True
	break_decay: bool = True
	timeout_cancels: bool = False
	gaps: ClockGaps = field(default_factory=ClockGaps)


def _logistic(x: float) -> float:
	return 1.0 / (1.0 + float(np.exp(-x)))


def _clock(remaining: float) -> str:
	whole = int(remaining)
	return f"{whole // 60}:{whole % 60:02d}"


class _Game:
	"""State and bookkeeping for one simulated game."""

	def __init__(self, rng: np.random.Generator, cfg: SynthConfig) -> None:
		self.rng, self.cfg = rng, cfg
		self.strength = (
			rng.normal(0.0, cfg.team_sd, size=2) if cfg.team_sd > 0 else np.zeros(2)
		)
		self.hot = [0.0, 0.0]  # decaying count of each team's recent scoring trips
		self.score = [0, 0]
		self.rows: list[dict[str, object]] = []
		self.period = 1
		self.t = 0.0  # game-clock seconds elapsed in the period
		self.end = float(HALF_SECONDS)
		self.marks = list(TV_MARKS)

	def _row(self, kind: str, team: int | None, points: int, scoring: bool) -> None:
		remaining = self.end - self.t
		self.rows.append(
			{
				"game_play_number": len(self.rows) + 1,
				"type_text": kind,
				"away_score": self.score[1],
				"home_score": self.score[0],
				"period_number": self.period,
				"clock_display_value": _clock(remaining),
				"scoring_play": scoring,
				"score_value": points,
				"team_id": None
				if team is None
				else (HOME_TEAM_ID if team == 0 else AWAY_TEAM_ID),
				"start_game_seconds_remaining": int(remaining),
			}
		)

	def score_play(self, team: int, kind: str, points: int) -> None:
		self.score[team] += points
		self._row(kind, team, points, scoring=True)

	def decay(self, seconds: float) -> None:
		factor = float(np.exp(-seconds / self.cfg.tau))
		self.hot = [h * factor for h in self.hot]

	def stop(self, kind: str, caller: int | None) -> None:
		"""A timeout: emit its row and apply its effect on momentum."""
		if not self.cfg.timeouts:
			return
		self._row(kind, caller, 0, scoring=False)
		gap = {
			"OfficialTVTimeOut": self.cfg.gaps.tv,
			"ShortTimeOut": self.cfg.gaps.short,
			"RegularTimeOut": self.cfg.gaps.regular,
		}[kind]
		if self.cfg.break_decay:
			self.decay(gap)
		if self.cfg.timeout_cancels and caller is not None:
			self.hot[1 - caller] = 0.0  # the caller stops the other side's run

	def after_possession(self, team: int, scored: bool) -> None:
		"""Timeouts that follow a possession by ``team``: team, then TV."""
		if self.cfg.timeouts:
			if scored:  # the other coach reacts to being scored on
				caller = 1 - team
				p = TEAM_TIMEOUT_BASE + TEAM_TIMEOUT_PER_RUN * self.hot[team]
			else:  # the coach whose team lost the ball
				caller = team
				p = (
					TURNOVER_TIMEOUT_BASE
					+ TURNOVER_TIMEOUT_PER_RUN * self.hot[1 - team]
				)
			if self.rng.random() < min(p, 0.5):
				short = self.rng.random() < P_SHORT_TIMEOUT
				self.stop("ShortTimeOut" if short else "RegularTimeOut", caller)
		due = self.marks and self.period <= 2 and self.t >= self.marks[0]
		if due and (not scored or self.t >= self.marks[0] + TV_MAX_DELAY):
			self.marks.pop(0)
			self.stop("OfficialTVTimeOut", None)

	def possession(self, team: int) -> tuple[bool, bool]:
		"""Play one possession; returns (period_over, team_keeps_ball)."""
		d = float(
			np.clip(
				self.rng.gamma(POSSESSION_SHAPE, POSSESSION_MEAN / POSSESSION_SHAPE),
				POSSESSION_MIN,
				SHOT_CLOCK,
			)
		)
		if self.t + d >= self.end:  # buzzer: possession cut off with no score
			self.t = self.end
			return True, False
		self.t += d
		self.decay(d)
		logit = BASE_LOGIT + self.strength[team] + self.cfg.momentum * self.hot[team]
		logit += HOME_ADVANTAGE if team == 0 else -HOME_ADVANTAGE
		scored = self.rng.random() < _logistic(logit)
		if scored:
			self._score_trip(team)
		elif self.rng.random() < OFFENSIVE_REBOUND:
			return False, True
		self.after_possession(team, scored=scored)
		return False, False

	def _score_trip(self, team: int) -> None:
		points = int(self.rng.choice([1, 2, 3], p=POINTS_PROBS))
		if points == 1:
			self.score_play(team, "MadeFreeThrow", 1)
		elif points == 2 and self.rng.random() < P_FT_PAIR:
			self.score_play(team, "MadeFreeThrow", 1)
			self.score_play(team, "MadeFreeThrow", 1)
		else:
			self.score_play(team, "JumpShot", points)
			if self.rng.random() < P_AND_ONE:
				self.score_play(team, "MadeFreeThrow", 1)
		self.hot[team] += 1.0

	def next_period(self) -> None:
		self.period += 1
		self.t = 0.0
		self.end = float(HALF_SECONDS if self.period <= 2 else OVERTIME_SECONDS)
		if self.cfg.break_decay:
			self.decay(
				self.cfg.gaps.half if self.period == 2 else self.cfg.gaps.overtime
			)
		self.marks = list(TV_MARKS) if self.period == 2 else []


def simulate_game(
	rng: np.random.Generator, cfg: SynthConfig, game_id: int
) -> pl.DataFrame:
	"""Play-by-play rows (scores, timeouts and a final ``End Game``) for one game."""
	g = _Game(rng, cfg)
	team = int(rng.integers(2))
	while True:
		over, keeps = g.possession(team)
		if over:
			if g.period >= 2 and g.score[0] != g.score[1]:
				break
			g.next_period()
			team = 1 - team
		elif not keeps:
			team = 1 - team

	g.t = g.end
	g.rows.append(
		{
			"game_play_number": len(g.rows) + 1,
			"type_text": "End Game",
			"away_score": g.score[1],
			"home_score": g.score[0],
			"period_number": g.period,
			"clock_display_value": "0:00",
			"scoring_play": False,
			"score_value": 0,
			"team_id": None,
			"start_game_seconds_remaining": 0,
		}
	)
	return pl.DataFrame(g.rows).with_columns(
		pl.lit(game_id).alias("game_id"),
		pl.lit(cfg.season).alias("season"),
		pl.lit(2).alias("season_type"),
		pl.lit(HOME_TEAM_ID).alias("home_team_id"),
		pl.lit(AWAY_TEAM_ID).alias("away_team_id"),
		pl.lit(dt.date(2000, 1, 1) + dt.timedelta(days=game_id % 150)).alias(
			"game_date"
		),
	)


def simulate_season(cfg: SynthConfig) -> pl.DataFrame:
	rng = np.random.default_rng(cfg.seed)
	games = [simulate_game(rng, cfg, g + 1) for g in range(cfg.n_games)]
	return pl.concat(games).cast(pl.Schema(SCHEMA), strict=False).select(list(SCHEMA))


def write_season(cfg: SynthConfig) -> Path:
	"""Write the season where :func:`hawkes_cbb.data.scan_pbp` will look for it."""
	path = season_path(cfg.season)
	path.parent.mkdir(parents=True, exist_ok=True)
	simulate_season(cfg).write_parquet(path)
	return path

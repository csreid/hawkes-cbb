"""Hawkes-process models of momentum in college basketball."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from hawkes_cbb.baseline import evaluate
from hawkes_cbb.data import default_seasons, fetch_season, parse_seasons
from hawkes_cbb.preprocess import load_dataset
from hawkes_cbb.synth import SynthConfig, write_season


def main(argv: Sequence[str] | None = None) -> None:
	parser = argparse.ArgumentParser(prog="hawkes-cbb")
	sub = parser.add_subparsers(dest="cmd", required=True)
	fetch = sub.add_parser("fetch", help="download season parquet files")
	fetch.add_argument(
		"seasons",
		nargs="*",
		help="e.g. 2023 2024 or 2021-2025 (default: HAWKES_CBB_SEASONS or 2023-2025)",
	)
	fetch.add_argument("--force", action="store_true")
	synth = sub.add_parser(
		"synth", help="write a synthetic season (see HAWKES_CBB_DATA)"
	)
	synth.add_argument("--season", type=int, default=3000)
	synth.add_argument("--games", type=int, default=3000)
	synth.add_argument("--seed", type=int, default=0)
	synth.add_argument(
		"--momentum", type=float, default=0.0, help="log-odds boost per hot unit"
	)
	synth.add_argument("--tau", type=float, default=90.0, help="momentum decay (s)")
	synth.add_argument("--team-sd", type=float, default=0.15)
	synth.add_argument("--no-timeouts", action="store_true")
	synth.add_argument("--no-break-decay", action="store_true")
	synth.add_argument(
		"--timeout-cancels",
		action="store_true",
		help="a team timeout zeroes the opponent's momentum",
	)
	sub.add_parser("baseline", help="held-out log-likelihood of Poisson baselines")
	args = parser.parse_args(argv)

	if args.cmd == "fetch":
		seasons = (
			parse_seasons(",".join(args.seasons)) if args.seasons else default_seasons()
		)
		for season in seasons:
			print(fetch_season(season, force=args.force))
	elif args.cmd == "synth":
		cfg = SynthConfig(
			n_games=args.games,
			seed=args.seed,
			season=args.season,
			momentum=args.momentum,
			tau=args.tau,
			team_sd=args.team_sd,
			timeouts=not args.no_timeouts,
			break_decay=not args.no_break_decay,
			timeout_cancels=args.timeout_cancels,
		)
		print(write_season(cfg))
	elif args.cmd == "baseline":
		print(evaluate(load_dataset()))

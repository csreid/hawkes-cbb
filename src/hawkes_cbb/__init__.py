"""Hawkes-process models of momentum in college basketball."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from hawkes_cbb.baseline import evaluate
from hawkes_cbb.data import (
	DEFAULT_DATA_DIR,
	current_season,
	default_seasons,
	fetch_season,
	parse_seasons,
)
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
	fit_teams = sub.add_parser(
		"fit-teams", help="fit the generative model with team ratings and save it"
	)
	fit_teams.add_argument(
		"out", nargs="?", help="output .npz path (default: data/runs/teams_SEASON.npz)"
	)
	fit_teams.add_argument(
		"--season",
		type=int,
		default=current_season(),
		help="season to train on, named for the year it ends (default: current)",
	)
	fit_teams.add_argument(
		"--refresh",
		action="store_true",
		help="re-download the season's play-by-play before fitting",
	)
	fit_teams.add_argument("--beta", type=float, default=0.15)
	fit_teams.add_argument(
		"--slow", type=float, nargs="*", default=[0.01, 0.002], help="slow betas"
	)
	fit_teams.add_argument("--rho", type=float, default=0.01, help="ratings ridge")
	fit_teams.add_argument("--jobs", type=int, default=8)
	box = sub.add_parser("box", help="simulate a matchup and print its box score")
	box.add_argument("model", help=".npz written by fit-teams")
	box.add_argument("home", help="home team: name, abbreviation or ESPN id")
	box.add_argument("away", help="away team")
	box.add_argument("-n", "--games", type=int, default=1000)
	box.add_argument("--seed", type=int, default=0)
	box.add_argument(
		"--neutral", action="store_true", help="alternate home and away (neutral site)"
	)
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
	elif args.cmd == "fit-teams":
		_fit_teams(args)
	elif args.cmd == "box":
		_box(args)


def _fit_teams(args: argparse.Namespace) -> None:
	import time  # noqa: PLC0415

	from hawkes_cbb import boxscore  # noqa: PLC0415
	from hawkes_cbb.plays import (  # noqa: PLC0415
		N_TYPES,
		PlayData,
		build_plays,
		type_name,
	)

	t0 = time.time()
	out = args.out or str(DEFAULT_DATA_DIR.parent / "runs" / f"teams_{args.season}.npz")
	if args.refresh:
		print(f"refreshed {fetch_season(args.season, force=True)}", flush=True)
	d = load_dataset([args.season])
	data = PlayData(games=d.games, plays=build_plays(d.games, [args.season]))
	names = boxscore.team_names([args.season])
	print(f"{data.games.height} games, {data.plays.height} plays", flush=True)
	# An empty type fits to -inf; usually ESPN changed its play text or types.
	seen = set(data.plays["type"].unique().to_list())
	if missing := [type_name(t) for t in range(N_TYPES) if t not in seen]:
		raise SystemExit(f"no plays of type {', '.join(missing)} in {args.season}")
	m = boxscore.fit(
		data, names, args.beta, tuple(args.slow), rho=args.rho, n_jobs=args.jobs
	)
	m.save(out)
	print(f"saved {out} ({len(m.team_ids)} teams, {time.time() - t0:.0f}s)")


def _box(args: argparse.Namespace) -> None:
	import polars as pl  # noqa: PLC0415

	from hawkes_cbb import boxscore  # noqa: PLC0415

	m = boxscore.TeamModel.load(args.model)
	try:
		a, b = m.find(args.home), m.find(args.away)
	except LookupError as e:
		raise SystemExit(str(e)) from None
	sim = boxscore.matchup(m, a, b, args.games, args.seed, neutral=args.neutral)
	boom = sim.filter(pl.col("exploded"))["game_id"].n_unique()
	sim = sim.filter(~pl.col("exploded"))
	box = boxscore.box_score(sim)
	labels = [m.abbrevs[a] or m.names[a], m.abbrevs[b] or m.names[b]]
	n_ok = box["game_id"].n_unique()
	sep = "vs" if args.neutral else "at"
	where = " (neutral site)" if args.neutral else ""
	print(f"{m.names[b]} {sep} {m.names[a]}{where}: mean of {n_ok} simulated games")
	if boom:
		print(f"({boom} exploded games dropped)")
	r = boxscore.outcome(box)
	print(
		f"{labels[0]} wins {100 * r['win0']:.1f}%, margin {r['margin_mean']:+.1f}"
		f" (80% interval {r['margin_p10']:+.0f} to {r['margin_p90']:+.0f})"
	)
	with pl.Config(
		tbl_rows=40, tbl_hide_dataframe_shape=True, tbl_hide_column_data_types=True
	):
		print(boxscore.summarize(box, labels))

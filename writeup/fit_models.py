"""Nested models for the paper: every play type a target, with team ratings.

The 32-type successor of data/runs/mt_allkinds.py (same split, timescales,
timeout gaps and per-kind ridge search), plus a ``poisson_unrated`` step
(ratings pinned at zero) for the scoring-only table, whose rows are the score
kinds of these same models.

Steps, each saved as it finishes (a rerun skips finished steps):

- ``rho``: ridge penalty per kind, on a validation split of the training games
- ``poisson_unrated``, ``poisson``: time + lead baseline, without / with ratings
- ``fast``: + fast kernel from every play type
- ``fast+slow_scores``: + slow kernels driven by the score types
- ``fast+slow_all``: + slow kernels driven by every play type

usage: OPENBLAS_NUM_THREADS=1 uv run python writeup/fit_models.py [OUTDIR]
       (default data/runs/allkinds32)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from hawkes_cbb import ratings
from hawkes_cbb.baseline import split_games
from hawkes_cbb.hawkes import ClockGaps
from hawkes_cbb.plays import KINDS, N_TYPES, PlayData, build_plays
from hawkes_cbb.preprocess import load_dataset

ROOT = Path(__file__).resolve().parent.parent
BETA, SLOW, JOBS, SEASON = 0.15, (0.01, 0.002), 8, 2025
RHOS = [1e-4, 1e-3, 3e-3, 1e-2, 3e-2]
UNRATED_RHO = 1e4  # ratings pinned at zero
ALL = tuple(range(N_TYPES))
MODELS = {
	"poisson_unrated": ratings.Model(),
	"poisson": ratings.Model(),
	"fast": ratings.Model(ALL),
	"fast+slow_scores": ratings.Model(ALL, SLOW),
	"fast+slow_all": ratings.Model(ALL, SLOW, ALL),
}


def main() -> None:
	out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/runs/allkinds32"
	out.mkdir(parents=True, exist_ok=True)
	log = out / "allkinds.jsonl"

	def done() -> dict[str, dict]:
		if not log.exists():
			return {}
		return {r["step"]: r for r in map(json.loads, log.open())}

	def emit(row: dict) -> None:
		with log.open("a") as f:
			f.write(json.dumps(row) + "\n")
		print(json.dumps(row)[:300], flush=True)

	d = load_dataset([SEASON])
	data = PlayData(
		games=d.games, plays=build_plays(d.games, [SEASON]), timeouts=d.timeouts
	)
	train_ids, _ = split_games(data.games["game_id"])
	print(f"{data.games.height} games, {data.plays.height} plays", flush=True)

	if "rho" not in done():
		t0 = time.time()
		tab = ratings.choose_rho(data, RHOS, train_ids=train_ids, n_jobs=JOBS)
		best = {KINDS[k]: r for k, r in ratings.best_rho(tab).items()}
		emit(
			{
				"step": "rho",
				"best": best,
				"grid": tab.to_dicts(),
				"secs": round(time.time() - t0),
			}
		)
	best = {KINDS.index(k): r for k, r in done()["rho"]["best"].items()}
	for name, model in MODELS.items():
		if name in done():
			continue
		t0 = time.time()
		rho = dict.fromkeys(best, UNRATED_RHO) if name == "poisson_unrated" else best
		tab, zs, index = ratings.evaluate(
			data, BETA, {name: model}, rho, gaps=ClockGaps(), n_jobs=JOBS
		)
		np.savez(
			out / f"z_{name}.npz",
			team_ids=index.team_ids,
			**{KINDS[k]: z for (_, k), z in zs.items()},
		)
		emit(
			{
				"step": name,
				"by_kind": tab.select("kind", "rho", "train_ll", "test_ll").to_dicts(),
				"test_ll": float(tab["test_ll"].sum()),
				"train_ll": float(tab["train_ll"].sum()),
				"secs": round(time.time() - t0),
			}
		)


if __name__ == "__main__":
	main()

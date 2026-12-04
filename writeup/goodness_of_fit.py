"""Time-rescaling goodness of fit (Section 4.2) on the held-out games.

For each side, the fitted intensity of that side's scores is integrated between
consecutive scores along the real held-out games. Under a correct model those
integrals are i.i.d. Exp(1). Uses the saved 16-type fits of data/runs/allkinds
(fast, + slow kernels driven by scores, + slow kernels driven by every type).

usage: uv run python writeup/goodness_of_fit.py   (about a minute)
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calibration as c
import make_figures as mf
from figstyle import BLUE, COLUMN, ORANGE, save, style

from hawkes_cbb import multitype, ratings
from hawkes_cbb import plays as pp
from hawkes_cbb.baseline import split_games
from hawkes_cbb.diagnostics import intervals_from_pieces
from hawkes_cbb.hawkes import ClockGaps
from hawkes_cbb.preprocess import load_dataset


def main() -> None:
	d = load_dataset([2025])
	data = pp.PlayData(
		games=d.games, plays=pp.build_plays(d.games, [2025]), timeouts=d.timeouts
	)
	_, te = split_games(data.games["game_id"])
	old = {
		k: ("score" if k in pp.SCORE_KINDS else "miss" if k.endswith("_miss") else k)
		for k in pp.KINDS
	}
	lut = np.array(
		[mf.old_type(old[pp.KINDS[t // 2]], t % 2) for t in range(pp.N_TYPES)]
	)
	d16 = pp.PlayData(
		games=data.games,
		plays=data.plays.with_columns(
			pl.Series("type", lut[data.plays["type"].to_numpy()])
		),
		timeouts=data.timeouts,
	)
	g = data.games.filter(pl.col("game_id").is_in(te.implode())).sort("game_id")
	all_types = tuple(range(16))
	out = {}
	for name, slow, src in (
		("fast", (), ()),
		("fast+slow_scores", c.SLOW, (0, 1)),
		("fast+slow_all", c.SLOW, all_types),
	):
		z = np.load(c.ROOT / f"data/runs/allkinds/z_{name}.npz")
		idx = ratings.TeamIndex(z["team_ids"])
		n_slots = len(z["team_ids"]) + 1
		n_x = (z["score"].shape[0] - 2 * n_slots) // 2
		h = idx.slot(g["home_team_id"].to_numpy())
		a = idx.slot(g["away_team_id"].to_numpy())
		sh = multitype.shared_data(
			d16,
			c.BETA,
			all_types,
			te,
			slow_betas=slow,
			slow_sources=src or (0, 1),
			gaps=ClockGaps(),
		)
		zs = z["score"]
		o, dd = zs[2 * n_x : 2 * n_x + n_slots], zs[2 * n_x + n_slots :]
		taus = []
		for side in (0, 1):
			tg = multitype.target(sh, side)
			off = o[h] + dd[a] if side == 0 else o[a] + dd[h]
			_, integ, _ = multitype.compensator(
				zs[side * n_x : (side + 1) * n_x],
				tg,
				(off[tg.ev_game], off[sh.seg_game]),
			)
			taus.append(
				intervals_from_pieces(
					tg.ev_game, tg.ev_t, sh.seg_game, sh.seg_len, integ, tg.n_games
				)
			)
		tau = np.concatenate(taus)
		ks = stats.kstest(tau, "expon")
		out[name] = tau
		short, long_ = np.mean(tau < 0.1), np.mean(tau > 3)
		print(
			f"{name}: n={len(tau)}, KS D={ks.statistic:.4f}, mean {tau.mean():.3f}, "
			f"share < 0.1: {short:.3f} (Exp(1): {1 - np.exp(-0.1):.3f}), "
			f"share > 3: {long_:.4f} (Exp(1): {np.exp(-3):.4f})"
		)
	figure(out["fast+slow_all"])


def figure(tau: np.ndarray) -> None:
	style()
	fig, ax = plt.subplots(figsize=(COLUMN, 2.0), layout="constrained")
	ax.hist(
		tau,
		bins=np.linspace(0, 5, 41),
		density=True,
		color=BLUE,
		label="held-out scores",
	)
	grid = np.linspace(0, 5, 200)
	ax.plot(grid, np.exp(-grid), color=ORANGE, linestyle="--", label="Exp(1)")
	ax.set(
		xlim=(0, 5),
		xlabel="rescaled interval between a side's scores",
		ylabel="density",
	)
	ax.legend(loc="upper right")
	save(fig, mf.OUT / "gof.svg")


if __name__ == "__main__":
	main()

"""Build the SVG figures for the slides from the saved run outputs.

usage: uv run python preso/make_figures.py   (from the repo root)

Reads data/runs/allkinds/z_fast+slow_all.npz, data/runs/allkinds/allkinds.jsonl
and data/runs/sim/*.parquet; writes preso/fig/*.svg. Plain SVG, no plotting
library. Palette: categorical slots 1-3 of the dataviz reference palette
(validated for CVD; orange/aqua sit under 3:1 on white, so every line is
direct-labeled).
"""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

import numpy as np
import polars as pl

from hawkes_cbb import multitype
from hawkes_cbb.plays import N_TYPES, type_index

OUT = Path("preso/fig")
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"
FONT = "font-family='Source Sans Pro, Helvetica, Arial, sans-serif'"
SLOW = (0.01, 0.002)


def _ticks(lo: float, hi: float, n: int = 5) -> list[float]:
	step = (hi - lo) / n
	mag = 10 ** np.floor(np.log10(step))
	step = min((s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= step), default=mag)
	start = np.ceil(lo / step - 1e-9) * step
	vals = np.arange(start, hi + step / 2, step)
	return [round(float(v), 10) + 0.0 for v in vals if v <= hi + 1e-9]


def _fmt(v: float) -> str:
	return f"{v:g}" if abs(v) >= 1 or v == 0 else f"{v:.2g}"


def line_panel(  # noqa: PLR0913
	x0: float,
	y0: float,
	w: float,
	h: float,
	xs: np.ndarray,
	series: list[tuple[str, np.ndarray, str, str]],
	*,
	title: str,
	xlab: str,
	ylab: str,
	ylim: tuple[float, float],
	zero: bool = False,
) -> str:
	"""One panel: (label, ys, color, dash) series; labels at the right end."""
	pl_, pr, pt, pb = 70, 150, 78, 56
	iw, ih = w - pl_ - pr, h - pt - pb
	lo, hi = ylim

	def sx(v: float) -> float:
		return x0 + pl_ + (v - xs[0]) / (xs[-1] - xs[0]) * iw

	def sy(v: float) -> float:
		return y0 + pt + (hi - v) / (hi - lo) * ih

	out = [
		f"<text x='{x0 + pl_}' y='{y0 + 28}' {FONT} font-size='22' "
		f"font-weight='600' fill='{INK}'>{escape(title)}</text>"
	]
	for v in _ticks(lo, hi):
		out.append(
			f"<line x1='{x0 + pl_}' x2='{x0 + pl_ + iw}' y1='{sy(v):.1f}' "
			f"y2='{sy(v):.1f}' stroke='{GRID}' stroke-width='1'/>"
		)
		out.append(
			f"<text x='{x0 + pl_ - 10}' y='{sy(v) + 6:.1f}' {FONT} font-size='17' "
			f"text-anchor='end' fill='{MUTED}'>{_fmt(v)}</text>"
		)
	if zero:
		out.append(
			f"<line x1='{x0 + pl_}' x2='{x0 + pl_ + iw}' y1='{sy(0):.1f}' "
			f"y2='{sy(0):.1f}' stroke='{MUTED}' stroke-width='1.5'/>"
		)
	for v in _ticks(float(xs[0]), float(xs[-1]), 4):
		out.append(
			f"<text x='{sx(v):.1f}' y='{y0 + pt + ih + 26}' {FONT} font-size='17' "
			f"text-anchor='middle' fill='{MUTED}'>{_fmt(v)}</text>"
		)
	out.append(
		f"<text x='{x0 + pl_ + iw / 2}' y='{y0 + h - 6}' {FONT} font-size='18' "
		f"text-anchor='middle' fill='{MUTED}'>{escape(xlab)}</text>"
	)
	out.append(
		f"<text x='{x0 + pl_}' y='{y0 + 56}' {FONT} font-size='18' "
		f"fill='{MUTED}'>{escape(ylab)}</text>"
	)
	ends = []
	for label, ys, color, dash in series:
		pts = " ".join(f"{sx(a):.1f},{sy(b):.1f}" for a, b in zip(xs, ys, strict=True))
		d = f" stroke-dasharray='{dash}'" if dash else ""
		out.append(
			f"<polyline points='{pts}' fill='none' stroke='{color}' "
			f"stroke-width='3' stroke-linejoin='round' stroke-linecap='round'{d}>"
			f"<title>{escape(label)}</title></polyline>"
		)
		ends.append([sy(ys[-1]), label, color])
	ends.sort()
	for i in range(1, len(ends)):  # keep end labels from colliding
		ends[i][0] = max(ends[i][0], ends[i - 1][0] + 24)
	for y, label, color in ends:
		out.append(
			f"<rect x='{x0 + pl_ + iw + 10}' y='{y - 7:.1f}' width='14' height='4' "
			f"rx='2' fill='{color}'/>"
			f"<text x='{x0 + pl_ + iw + 30}' y='{y + 1:.1f}' {FONT} font-size='18' "
			f"fill='{INK}'>{escape(label)}</text>"
		)
	return "\n".join(out)


def svg(w: int, h: int, body: str, desc: str) -> str:
	return (
		f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {w} {h}' "
		f"width='{w}' height='{h}' role='img'><desc>{escape(desc)}</desc>"
		f"<rect width='{w}' height='{h}' fill='#ffffff'/>{body}</svg>"
	)


def kernel_figure() -> None:
	z = np.load("data/runs/allkinds/z_fast+slow_all.npz")
	n_x = multitype.N_THETA + N_TYPES + len(SLOW) * N_TYPES
	lag = np.linspace(0, 900, 181)

	def effect(src: str, side: int) -> np.ndarray:
		x = z["score"][:n_x]  # home scoring target
		g = x[multitype.N_THETA + N_TYPES :].reshape(len(SLOW), N_TYPES)
		j = type_index(src, side)
		return sum(g[k, j] * np.exp(-b * lag) for k, b in enumerate(SLOW))

	own = line_panel(
		0, 0, 640, 420, lag,
		[
			("made basket", effect("score", 0), BLUE, ""),
			("turnover", effect("turnover", 0), ORANGE, "8 6"),
		],
		title="Home team's own play", xlab="seconds since the play",
		ylab="change in log scoring rate", ylim=(-1.25, 0.25), zero=True,
	)
	opp = line_panel(
		640, 0, 640, 420, lag,
		[
			("opp. basket", effect("score", 1), BLUE, ""),
			("opp. turnover", effect("turnover", 1), ORANGE, "8 6"),
		],
		title="Opponent's play", xlab="seconds since the play",
		ylab="change in log scoring rate", ylim=(-0.25, 1.5), zero=True,
	)
	(OUT / "kernels.svg").write_text(
		svg(1280, 420, own + opp, "Slow-kernel effect of baskets vs turnovers on "
		    "the home team's scoring rate; the curves overlap at every lag.")
	)


def hawkes_figure() -> None:
	"""Toy univariate Hawkes process: intensity jumps at each event, then decays."""
	mu, alpha, beta, t_end = 0.25, 0.7, 1.0, 40.0
	rng = np.random.default_rng(3)
	events: list[float] = []
	t = 0.0
	while True:  # Ogata thinning; intensity only decays between events
		bound = mu + alpha * sum(np.exp(-beta * (t - s)) for s in events)
		t += rng.exponential(1 / bound)
		if t > t_end:
			break
		lam = mu + alpha * sum(np.exp(-beta * (t - s)) for s in events)
		if rng.uniform() * bound <= lam:
			events.append(t)
	grid = np.sort(np.concatenate([np.linspace(0, t_end, 800), events, np.array(events) - 1e-6]))
	ev = np.array(events)
	lam = mu + alpha * np.array(
		[np.exp(-beta * (g - ev[ev <= g])).sum() for g in grid]
	)
	top = float(np.ceil(lam.max() * 2) / 2)
	w, h = 1100, 400
	body = line_panel(
		0, 0, w, h, grid,
		[
			("Hawkes λ(t)", lam, BLUE, ""),
			("Poisson: μ", np.full_like(grid, mu), ORANGE, "8 6"),
		],
		title="Each event raises the rate of the next, then the boost fades",
		xlab="time", ylab="intensity (events per unit time)", ylim=(0, top),
	)
	# rug of event times along the baseline, using line_panel's geometry
	iw, base = w - 70 - 150, h - 56
	rug = "".join(
		f"<line x1='{70 + s / t_end * iw:.1f}' x2='{70 + s / t_end * iw:.1f}' "
		f"y1='{base}' y2='{base - 14}' stroke='{INK}' stroke-width='2'/>"
		for s in events
	)
	(OUT / "hawkes.svg").write_text(
		svg(w, h, body + rug, "A simulated Hawkes process: events cluster because "
		    "each one temporarily raises the intensity above the baseline μ.")
	)


KIND_SHORT = ("score", "miss", "dreb", "oreb", "TO", "steal", "block", "foul")


def _diverging(v: float, clip: float) -> str:
	"""Blue (inhibits) -> light gray -> orange (excites), clipped at +/-clip."""
	u = max(-1.0, min(1.0, v / clip))
	mid = np.array([0xEE, 0xEE, 0xEE])
	pole = np.array([0xF4, 0x72, 0x30] if u > 0 else [0x25, 0x7D, 0xE0])
	r, g, b = (mid + abs(u) * (pole - mid)).round().astype(int)
	return f"#{r:02x}{g:02x}{b:02x}"


def excitation_matrices() -> list[np.ndarray]:
	"""[fast alpha, slow gamma (100 s), slow gamma (500 s)], each 16x16 [target, source]."""
	z = np.load("data/runs/allkinds/z_fast+slow_all.npz")
	n_x = multitype.N_THETA + N_TYPES + len(SLOW) * N_TYPES
	mats = [np.zeros((N_TYPES, N_TYPES)) for _ in range(1 + len(SLOW))]
	for kind in multitype_kinds():
		for side in (0, 1):
			x = z[kind][side * n_x : (side + 1) * n_x]
			i = type_index(kind, side)
			mats[0][i] = x[multitype.N_THETA : multitype.N_THETA + N_TYPES]
			g = x[multitype.N_THETA + N_TYPES :].reshape(len(SLOW), N_TYPES)
			for m in range(len(SLOW)):
				mats[1 + m][i] = g[m]
	return mats


def multitype_kinds() -> list[str]:
	return ["score", "miss", "dreb", "oreb", "turnover", "steal", "block", "foul"]


def matrix_figure() -> None:
	mats = excitation_matrices()
	panels = [
		("Fast (~7 s)", mats[0], 5.0),
		("Slow, 100 s", mats[1], 2.5),
		("Slow, 500 s", mats[2], 1.0),
	]
	cell, gap, left, top, pw = 22, 2, 96, 70, 16 * 22
	sep = 44
	w = left + 3 * pw + 2 * sep + 10
	h = top + pw + 70 + 44
	labels = [f"{'HA'[s]} {k}" for k in KIND_SHORT for s in (0, 1)]
	out = []
	for p, (title, mat, clip) in enumerate(panels):
		x0 = left + p * (pw + sep)
		out.append(
			f"<text x='{x0}' y='30' {FONT} font-size='20' font-weight='600' "
			f"fill='{INK}'>{title}</text>"
		)
		for i in range(N_TYPES):
			for j in range(N_TYPES):
				v = float(mat[i, j])
				out.append(
					f"<rect x='{x0 + j * cell}' y='{top + i * cell}' width='{cell - gap}' "
					f"height='{cell - gap}' rx='2' fill='{_diverging(v, clip)}'>"
					f"<title>{labels[j]} → {labels[i]}: {v:+.2f}</title></rect>"
				)
		for j, lab in enumerate(labels):  # source labels along the bottom
			cx, cy = x0 + j * cell + cell / 2, top + pw + 6
			out.append(
				f"<text x='{cx:.1f}' y='{cy:.1f}' {FONT} font-size='12' fill='{MUTED}' "
				f"text-anchor='end' transform='rotate(-60 {cx:.1f} {cy:.1f})'>{lab}</text>"
			)
		# color key under each panel
		ky = top + pw + 70
		steps = 41
		for s in range(steps):
			v = -clip + 2 * clip * s / (steps - 1)
			out.append(
				f"<rect x='{x0 + s * pw / steps:.1f}' y='{ky}' width='{pw / steps + 0.5:.1f}' "
				f"height='12' fill='{_diverging(v, clip)}'/>"
			)
		for v, anchor in ((-clip, "start"), (0.0, "middle"), (clip, "end")):
			out.append(
				f"<text x='{x0 + (v + clip) / (2 * clip) * pw:.1f}' y='{ky + 32}' {FONT} "
				f"font-size='14' text-anchor='{anchor}' fill='{MUTED}'>"
				f"{'≤ ' if v < 0 else '≥ ' if v > 0 else ''}{_fmt(v)}</text>"
			)
	for i, lab in enumerate(labels):  # target labels down the left
		out.append(
			f"<text x='{left - 8}' y='{top + i * cell + cell / 2 + 4:.1f}' {FONT} "
			f"font-size='13' text-anchor='end' fill='{MUTED}'>{lab}</text>"
		)
	out.append(
		f"<text x='{left}' y='54' {FONT} font-size='15' fill='{MUTED}'>"
		"row = play whose rate changes · column = play that just happened · "
		"blue inhibits, orange excites</text>"
	)
	(OUT / "matrices.svg").write_text(
		svg(w, h, "\n".join(out), "Fitted 16x16 excitation matrices for the fast "
		    "kernel and the two slow kernels; H/A = home/away play types.")
	)


TITLE_GAME = 401638645  # 2024 national championship, UConn (home) vs Purdue
DUNK_REMAINING = 1001  # Heide's put-back dunk, 16:41 left in the second half


def title_game_figure() -> None:
	"""Purdue's margin through the 2024 title game, with Heide's dunk marked."""
	d = (
		pl.scan_parquet("data/raw/play_by_play_2024.parquet")
		.filter((pl.col("game_id") == TITLE_GAME) & pl.col("scoring_play"))
		.sort("game_play_number")
		.select("start_game_seconds_remaining", "away_score", "home_score")
		.collect()
	)
	t = (2400 - d["start_game_seconds_remaining"].to_numpy()) / 60
	m = d["away_score"].to_numpy() - d["home_score"].to_numpy()  # Purdue - UConn
	final = int(m[-1])
	xs = np.concatenate([[0.0], np.repeat(t, 2), [40.0]])  # step line
	ys = np.concatenate([[0.0, 0.0], np.repeat(m, 2)])

	w, h, pl_, pr, pt, pb = 1180, 440, 70, 40, 78, 56
	iw, ih = w - pl_ - pr, h - pt - pb
	lo, hi = float(np.floor(min(m.min(), 0) / 5) * 5), float(np.ceil(max(m.max(), 0) / 5) * 5)

	def sx(v: float) -> float:
		return pl_ + v / 40 * iw

	def sy(v: float) -> float:
		return pt + (hi - v) / (hi - lo) * ih

	out = [
		f"<text x='{pl_}' y='28' {FONT} font-size='22' font-weight='600' fill='{INK}'>"
		"Purdue's margin vs UConn, 2024 national championship</text>",
		f"<text x='{pl_}' y='56' {FONT} font-size='18' fill='{MUTED}'>"
		"points (Purdue − UConn)</text>",
	]
	for v in _ticks(lo, hi):
		out.append(
			f"<line x1='{pl_}' x2='{pl_ + iw}' y1='{sy(v):.1f}' y2='{sy(v):.1f}' "
			f"stroke='{MUTED if v == 0 else GRID}' stroke-width='{1.5 if v == 0 else 1}'/>"
			f"<text x='{pl_ - 10}' y='{sy(v) + 6:.1f}' {FONT} font-size='17' "
			f"text-anchor='end' fill='{MUTED}'>{_fmt(v)}</text>"
		)
	for v, lab in ((0, "0"), (10, "10"), (20, "half"), (30, "30"), (40, "40")):
		out.append(
			f"<text x='{sx(v):.1f}' y='{pt + ih + 26}' {FONT} font-size='17' "
			f"text-anchor='middle' fill='{MUTED}'>{lab}</text>"
		)
	out.append(
		f"<line x1='{sx(20):.1f}' x2='{sx(20):.1f}' y1='{pt}' y2='{pt + ih}' "
		f"stroke='{GRID}' stroke-width='1.5' stroke-dasharray='4 4'/>"
		f"<text x='{pl_ + iw / 2}' y='{h - 6}' {FONT} font-size='18' "
		f"text-anchor='middle' fill='{MUTED}'>minutes played</text>"
	)
	pts = " ".join(f"{sx(a):.1f},{sy(b):.1f}" for a, b in zip(xs, ys, strict=True))
	out.append(
		f"<polyline points='{pts}' fill='none' stroke='{BLUE}' stroke-width='3' "
		f"stroke-linejoin='round'><title>Purdue margin</title></polyline>"
	)
	i = int(np.flatnonzero(d["start_game_seconds_remaining"].to_numpy() == DUNK_REMAINING)[-1])
	dx, dy = sx(float(t[i])), sy(float(m[i]))
	out.append(
		f"<circle cx='{dx:.1f}' cy='{dy:.1f}' r='7' fill='{ORANGE}' stroke='#ffffff' "
		f"stroke-width='2'/>"
		f"<line x1='{dx:.1f}' x2='{dx:.1f}' y1='{dy - 10:.1f}' y2='{sy(hi) + 34:.1f}' "
		f"stroke='{INK}' stroke-width='1'/>"
		f"<text x='{dx + 8:.1f}' y='{sy(hi) + 30:.1f}' {FONT} font-size='18' "
		f"fill='{INK}'>Heide dunk, 16:41 2H: down {-int(m[i])}</text>"
		f"<text x='{sx(40) - 4:.1f}' y='{sy(final + 4.5):.1f}' {FONT} font-size='18' "
		f"text-anchor='end' fill='{INK}' font-weight='600' stroke='#ffffff' "
		f"stroke-width='5' paint-order='stroke'>Final: UConn 75, Purdue 60</text>"
	)
	(OUT / "title_game.svg").write_text(
		svg(w, h, "\n".join(out), "Purdue's scoring margin through the 2024 title "
		    "game; after Heide's dunk UConn scored the next six points and won by 15.")
	)


def runs_figure() -> None:
	frames = {
		"real games": pl.read_parquet("data/runs/sim/real_games.parquet"),
		"Hawkes sim": pl.read_parquet("data/runs/sim/hawkes_games.parquet"),
		"Poisson sim": pl.read_parquet("data/runs/sim/poisson_games.parquet"),
	}
	from hawkes_cbb.simulate import runs

	xs = np.arange(5, 26)
	series = []
	for (name, df), color, dash in zip(
		frames.items(), (INK, BLUE, ORANGE), ("", "8 6", ""), strict=True
	):
		best = runs(df).group_by("game_id").agg(pl.col("points").max())["points"]
		b = best.to_numpy()
		series.append((name, np.array([100 * (b >= k).mean() for k in xs]), color, dash))
	body = line_panel(
		0, 0, 1000, 460, xs.astype(float), series,
		title="Share of games with an unanswered run of at least N points",
		xlab="run length N (points)", ylab="% of games", ylim=(0, 100),
	)
	(OUT / "runs.svg").write_text(
		svg(1000, 460, body, "Real games and Hawkes simulations have the same run "
		    "distribution; Poisson simulations have far more long runs.")
	)


def gain_figure() -> None:
	rows = {r["step"]: r for r in map(json.loads, open("data/runs/allkinds/allkinds.jsonl"))}
	fast = {k["kind"]: k["test_ll"] for k in rows["fast"]["by_kind"]}
	slow = {k["kind"]: k["test_ll"] for k in rows["fast+slow_all"]["by_kind"]}
	gain = sorted(((slow[k] - fast[k], k) for k in fast), reverse=True)
	names = {"dreb": "def. rebound", "oreb": "off. rebound", "miss": "missed shot",
	         "score": "made basket", "turnover": "turnover", "steal": "steal",
	         "block": "block", "foul": "foul"}
	w, bar, gap, left, top = 1000, 34, 14, 190, 60
	vmax = 20.0
	iw = w - left - 90
	out = [
		f"<text x='{left}' y='34' {FONT} font-size='22' font-weight='600' "
		f"fill='{INK}'>Held-out log-lik gain from slow kernels (all play types), nats/game</text>"
	]
	for i, (g, k) in enumerate(gain):
		y = top + i * (bar + gap)
		bw = g / vmax * iw
		out.append(
			f"<text x='{left - 12}' y='{y + bar / 2 + 6}' {FONT} font-size='19' "
			f"text-anchor='end' fill='{INK}'>{names[k]}</text>"
			f"<path d='M{left},{y} h{bw - 4:.1f} a4,4 0 0 1 4,4 v{bar - 8} "
			f"a4,4 0 0 1 -4,4 h{-(bw - 4):.1f} z' fill='{BLUE}'>"
			f"<title>{names[k]}: +{g:.1f}</title></path>"
			f"<text x='{left + bw + 8:.1f}' y='{y + bar / 2 + 6}' {FONT} "
			f"font-size='18' fill='{INK}'>+{g:.1f}</text>"
		)
	h = top + len(gain) * (bar + gap)
	(OUT / "gains.svg").write_text(
		svg(w, h, "\n".join(out), "Slow kernels help most for rebounds and "
		    "misses: possession bookkeeping, not scoring.")
	)


if __name__ == "__main__":
	OUT.mkdir(parents=True, exist_ok=True)
	hawkes_figure()
	title_game_figure()
	matrix_figure()
	kernel_figure()
	runs_figure()
	gain_figure()
	print("wrote", sorted(p.name for p in OUT.iterdir()))

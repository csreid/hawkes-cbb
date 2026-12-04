---
title: "Is There Momentum in College Basketball? A Hawkes-Process Approach"
author: "Cameron Reid"
date: "December 2026"
fontsize: 9.5pt
geometry: margin=0.65in
document-class: report
classoption:
	- twocolumn
bibliography: docs/citations.bib
link-citations: true
colorlinks: true
header-includes:
  - \usepackage{caption}
  - \captionsetup{font=small, labelfont=bf, skip=6pt}
---

# Abstract

"Momentum" is a pervasive claim in American sports: a team that plays well is believed to play even better in the moments that follow. This project asks whether scoring in men's Division I college basketball clusters beyond what game context explains — that is, whether a scoring event raises the near-term rate of the next scoring event. I model each game's play-by-play stream as a multitype, log-link *Hawkes process* [@hawkes1971], a self-exciting point process in which every past play adds a decaying bump to the intensity of each play type. Momentum corresponds to a positive self-excitation coefficient; its absence corresponds to an ordinary Poisson process.

The data are men's Division I play-by-play events from ESPN, exposed through the `hoopR` package [@hoopR]: the 2025 season, 6,012 games, and 16 play types (eight play kinds, each by the home or away team). After controlling for team ability and, critically, for *who has the ball*, I find no evidence of scoring momentum. The one long-lag effect the model does detect — opponent fouls raising a team's scoring rate roughly 200–400 seconds later — is better explained as the scoring *bonus*, not momentum. I conclude that scoring in college basketball is strongly *anti-clustered*: possession alternation dominates, and any momentum, if it exists, would be a small effect on top of a process that already resists clustering.

# 1 Introduction

Announcers, athletes, and fans alike insist that momentum is real; in one survey, 91% of basketball fans believed a player has a better chance of making a shot after making the last two or three [@gilovich1985]. The intuition is simple: if you are playing well, you play better in the future. A dunk that cuts a deficit to single digits feels like a turning point; a run of unanswered baskets reads as a team "taking over" the game. But these narratives are stories, not measurements. To test whether momentum exists, one must model the temporal dependence in play-by-play data directly and ask a precise question: does a scoring event raise the conditional rate of the *next* scoring event?

::: {.draft}
<!-- DRAFT (Claude): citation sentences, edit or cut. -->
The best-known statistical test of this intuition is the "hot hand" study of @gilovich1985, which found that basketball players' shooting streaks were no more frequent than chance would produce.
That conclusion reached a wide audience through popular books such as *Scorecasting* [@moskowitz2011], which argued that momentum in sports is largely an illusion.
More recently, @miller2018 showed that the streak statistics used in that work are biased toward finding no effect; correcting the bias reveals a modest hot hand in the same data, a reminder that a null result is only as good as the method behind it.
:::

Hawkes processes [@hawkes1971] are the natural tool. In a Hawkes process, every past event contributes a decaying bump to the future intensity, so events cluster because each one makes the next more likely. The intensity described as follows:


$$
\lambda(t) = \mu + \sum_{t_n < t} \alpha\, e^{-\beta (t - t_n)},
$$

here, $\mu$ is the background rate at which an event occurs, $\alpha$ measures how much each event excites future events, and $\beta$ controls how fast that excitation fades. Momentum is exactly the statement $\alpha > 0$; no momentum is $\alpha = 0$, an ordinary Poisson process.

![Each event raises the rate of the next, then the boost fades. The blue line is the Hawkes intensity; the dashed orange line is the Poisson baseline.](fig/hawkes.svg){#fig:hawkes width="100%"}

College basketball is a natural setting for this question, but it poses real difficulties. A game is a contest of two teams, home and away, each scoring; the relevant question is whether *one team's* scoring excites the *same team's* future scoring. The data are noisy: several plays share a one-second ESPN clock, free-throw trips are recorded as separate events, and timeouts stop the clock. More importantly, folk wisdom holds that momentum swings on *defensive* plays as much as offensive ones, and that timeouts can break a run. Modeling only scoring plays would conflate possession mechanics with momentum.

I therefore fit a **multitype** Hawkes process: one intensity per play type, each driven by the full history of every play type, with a log link so that the model can represent inhibition (a turnover should depress, not raise, the rate of future scoring) and so the fit is convex. The model has three layers. A **baseline** captures time in the game and the current lead. **Team ratings** capture each team's ability to make (and concede) each play kind — the ability control. And two **kernel timescales** capture short-range possession mechanics and, as candidates for momentum, longer-range self-excitation that decays across timeouts and halftime.

The results tell a coherent story. First, modeling scoring alone finds a small long-lag effect that looks like momentum. A sanity check — simulating whole games — shows that real games have *fewer* big scoring runs than chance, because possession alternates. But the model does not know who has the ball, so it gives itself free credit. When the model instead predicts *every* play type, the slow kernels turn out to reconstruct possession, not momentum: a basket and a turnover — which end a possession in exactly the same way but differ only in success — have **nearly identical** downstream effects on future scoring. The one persistent long-lag effect, opponent fouls, is the scoring bonus.

This paper contributes (1) a fitted generative model of full college-basketball play-by-play, (2) a clean diagnostic for momentum that does not depend on which play just occurred, and (3) a simulation harness that reproduces the real games' distribution of scoring runs. The main conclusion is negative: after accounting for possession and ability, there is no evidence of scoring momentum in college basketball.

# 2 Data

The data are men's Division I play-by-play events from ESPN, exposed through the `hoopR` package [@hoopR], which publishes one parquet file per season. I use the 2025 season: 6,012 usable games, each with roughly 293 plays. The raw feed has about 355 rows per game; keeping the eight play kinds below and merging free-throw trips leaves about 293 plays per game, each tagged with team, period, clock, and running score.

Each play is classified into one of eight kinds — made basket, missed shot, defensive rebound, offensive rebound, turnover, steal, block, and foul — and, by the side that did it, into home or away, for **16 play types**. This is a multitype model in which every play type has its own intensity and can excite every other.

Preprocessing converts the raw stream into a point process suitable for a likelihood. Time is *game-clock* time — seconds of play elapsed since tip-off — with the halftime and overtime breaks removed by construction. Because the game clock also stops during stoppages, no wall-clock gap removal is needed; timeouts are kept separately so the model can let excitation decay across them. ESPN clocks have one-second resolution, so several plays can share a timestamp. I keep ESPN's recorded order and spread tied events evenly over the second they fall in, yielding strictly increasing times, which a continuous-time likelihood requires. Free-throw trips are merged into a single possession-level event, so one trip does not look like a burst of three scores.

I split the games 80/20 *by game* (1,246 held-out games), never by event, so the train and test sets contain disjoint games.

# 3 Model

## 3.1 A log-link Hawkes process

Every play type $i$ has an intensity, and the model factorises over the two sides. I use a **log link** rather than the additive intensity of the classic Hawkes model:

$$
\lambda_i(t) = \exp\!\Big( \mu_i(t,\ell) + \textstyle\sum_j \alpha_{ij} S_j(t)
+ \textstyle\sum_{j,m} \gamma_{ijm}\, R_{jm}(t) \Big),
$$

where $\mu_i(t,\ell)$ is the baseline, $S_j(t) = \sum_{t_n^{(j)} < t} e^{-\beta(t - t_n^{(j)})}$ is the count of plays of type $j$ decaying at rate $\beta$, and $R_{jm}(t) = \sum_{t_n^{(j)} < t} e^{-\beta_m(\tau(t) - \tau(t_n^{(j)}))}$ is the same count on a *decay clock* $\tau$ that jumps ahead at breaks. The log link keeps $\lambda_i(t) > 0$ for any sign of $\alpha_{ij}$ or $\gamma_{ijm}$, so the model can represent inhibition, and it makes the negative log-likelihood convex in the parameters.

The three layers have distinct roles and timescales.

**Baseline.** The baseline rate is a small basis in time and margin:

$$
\mu_i(t,\ell) = a[\mathrm{bin}(t)] + b_1\, c + b_2\, c^2,
$$

where $\mathrm{bin}(t)$ is one of 20 two-minute bins of the game (plus a single overtime bin) and $c$ is the side's *own* lead, clipped to $\pm 30$ and scaled by $10$. Modeling the lead is essential: being ahead changes scoring rates, and without it a lead could be mistaken for momentum.

**Team ratings.** Ability is controlled with, for each play kind $k$, two log-rate ratings per team: $o_k[T]$, how often team $T$ makes plays of kind $k$, and $d_k[O]$, how often it lets the opponent make them. A target's baseline gains $o_k[T] + d_k[O]$, shared by the home and away targets of that kind. The ratings are season-long and ridge-regularized, and with every kind fit, the summed log-likelihood is that of the whole play-by-play, not just the scores given the other plays.

**Fast kernel (possession).** The first timescale, $\beta \approx 0.15$ ($1/\beta \approx 7$ s), is integrated exactly. Its excitation enters from every play type and captures possession mechanics: a miss sets up a rebound, a score hands over the ball. It fades within a possession or two.

**Slow kernels (momentum candidates).** The two slower timescales, $\beta_1 \approx 0.01$ ($\approx 100$ s) and $\beta_2 \approx 0.002$ ($\approx 500$ s), are the momentum candidates. They carry the same decaying count, but on the decay clock $\tau$, which jumps ahead by a flat gap at each break (halftime, pre-overtime, timeouts). Because the clock advances across stoppages, a timeout lets momentum cool. These are measured *after* the fast kernel and the ratings have had their say, so any residual self-excitation they capture is the momentum hypothesis itself.

## 3.2 Likelihood and optimization

::: {.draft}
<!-- DRAFT (Claude): expanded optimization section; details checked against multitype.py, ratings.py, hawkes.py. -->
**Likelihood.** The log-likelihood of a point process is $\sum_k \log\lambda_i(t_k) - \int_0^T \lambda_i(t)\,dt$, summed over the plays $t_k$ of type $i$; the fit minimizes its negative. Because the total log-likelihood is a sum over play types, the problem splits by play kind: the home and away targets of a kind share team ratings and are fit together, and the eight kinds are independent problems, fit in parallel.

**Pieces.** Each game is cut into pieces at every play, at every two-minute bin edge and at every break, and then into pieces of at most 15 s. On a piece the baseline is constant: the time bin cannot change, and the lead moves only at scores, which are plays.

**The fast term is integrated exactly.** On a piece of length $L$, a target's log rate is $a + c\,e^{-\beta s}$, where $a$ collects the constant terms and $c = \sum_j \alpha_{ij} S_j$ is the fast excitation at the piece's start. Substituting $x = e^{-\beta s}$,
$$
\int_0^L e^{a + c\,e^{-\beta s}}\,ds
= \frac{e^{a}}{\beta}\int_u^1 \frac{e^{cx}}{x}\,dx
= \frac{e^{a}}{\beta}\big[\mathrm{Ei}(c) - \mathrm{Ei}(cu)\big],
$$
where $u = e^{-\beta L}$ and $\mathrm{Ei}$ is the exponential integral; for $|c| \le 3$ a power series is used instead, which is stable near $c = 0$. The excitation counts $S_j$ and $R_{jm}$ are updated by recursion from one play to the next, so the likelihood and its gradient cost $O(n)$ in the number of pieces.

**The slow terms are frozen on each piece.** The slow terms are held at their value at each piece's midpoint. With $\beta_m \le 0.01$ and pieces of at most 15 s, a slow term moves by less than 8% between a piece's midpoint and its ends, so the approximation error is small. In return the slow terms add only a constant to $a$ on each piece.

**Convexity.** At each play the log intensity is linear in the parameters. On each piece the integrand $\exp(a + c\,e^{-\beta s})$ is the exponential of a linear function of the parameters at every $s$, hence convex, and integrals and sums of convex functions are convex. The negative log-likelihood is therefore convex in the baseline, kernel and rating parameters jointly, and has no spurious local optima.

**Regularization.** The team ratings carry a ridge penalty $\rho_k \|(o_k, d_k)\|^2$ per play kind (per game, like the likelihood). Each $\rho_k$ is chosen from $\{10^{-4}, 10^{-3}, 3 \times 10^{-3}, 10^{-2}, 3 \times 10^{-2}\}$ by held-out likelihood on a 20% validation split of the training games, fitting from the strongest penalty to the weakest and starting each fit from the previous solution. The baseline and kernel coefficients are unpenalized; Section 7 returns to this.

**Optimizer.** The fits use L-BFGS-B, with up to 2,000 iterations. The slow features are decayed counts over 100--500 s and are roughly two orders of magnitude larger than the fast ones, so the problem is badly scaled, and unscaled L-BFGS can take thousands of iterations. Each coordinate is therefore rescaled by the square root of the diagonal of the Hessian at the starting point, which is cheap to compute because the integral is a sum of exponentials.

**Cost.** Each iteration is a few matrix-vector products over roughly two million pieces. On 8 CPU cores, a fit takes from 3 minutes (the Poisson baseline with team ratings) to 1.6 hours (slow kernels driven by every play type).
:::

Model comparisons are scored by held-out log-likelihood per game on the 80/20 split; only differences in that quantity are meaningful.

# 4 Methods

## 4.1 Model comparison

Each nested model is fit on the training games and scored on the held-out games by summed log-likelihood per game. Because the models are nested, higher is better, and the gain of each step is the difference in held-out likelihood.

## 4.2 Goodness of fit

The time-rescaling theorem [@ogata1988] gives a calibration diagnostic. If the fitted intensity is right, then for each side the integrated intensity between consecutive scores, $\tau_k = \Lambda_i(t_k) - \Lambda_i(t_{k-1})$, is an i.i.d. $\mathrm{Exp}(1)$ sample. Too many small $\tau_k$ means clustering the model misses; too many large ones means dead time it misses. I plot the pooled rescaled intervals of the held-out games as a histogram and report the Kolmogorov–Smirnov statistic against $\mathrm{Exp}(1)$ (Section 5.6).

## 4.3 Simulation

To check whether the model reproduces real games, I fit one target per play type so the fitted intensities form a full generative point process, and simulate whole games by Ogata thinning [@ogata1981]. Between plays each target's log intensity is a sum of monotone terms, which bounds the thinning window. A game that exceeds a play-count bound is flagged as exploded and dropped. I compare the simulated distribution of scoring runs and summary statistics to the real games.

# 5 Results

Three findings organize the results. First, scoring in college basketball is *anti-clustered*: real games have far fewer long scoring runs than a Poisson process would produce, and the fitted model reproduces this (Section 5.1). Second, the apparent momentum that a scoring-only model detects is an artifact of possession; once every play type is modeled, the slow kernels spend their capacity rebuilding possession rather than capturing momentum (Sections 5.2 and 5.3). Third, a direct test that compares a made basket with a turnover, two plays that end a possession in the same way but differ in success, finds no difference in their effect on future scoring (Section 5.4). The one long-lag effect that survives is the foul bonus (Section 5.5).

## 5.1 Scoring is anti-clustered

Before asking whether a score excites future scores, it is worth asking whether scores cluster at all. They do not. I simulate 500 games by Ogata thinning from a 16-type model with the fast kernel and slow kernels driven by scores (without team ratings or breaks), and compare them with the real games and with Poisson simulations:

| Model | Share of games with a $\ge 15$-point run |
|---|---:|
| Poisson | 38.4% |
| Real games | 11.4% |
| Hawkes simulation | 10.8% |

![Share of games with a $\ge 15$-point run. The Hawkes simulation matches the real games almost exactly, while Poisson simulations produce far more long runs. Any momentum effect is a small bump on strong anti-clustering, forced by possession alternation.](fig/runs.svg){#fig:runs width="100%"}

Real basketball has far *fewer* big runs than chance, and the fitted model reproduces the real rate almost exactly. The cause is possession: a basket hands the ball to the opponent, so a team's scoring rate drops right after it scores. Any momentum must therefore appear as a small bump on top of strong anti-clustering, and a model that does not know who has the ball can easily mistake one for the other.

## 5.2 Scoring-only models mistake possession for momentum

When the model predicts only scoring, the slow kernels add a small but consistent likelihood gain:

| Model (scoring only) | Held-out LL / game | Gain |
|---|---:|---:|
| Poisson | $-352.2$ | |
| + team ratings | $-351.7$ | $+0.5$ |
| + fast kernel (all play types) | $-283.4$ | $+68.3$ |
| + slow kernels (driven by scores) | $-282.2$ | $\mathbf{+1.1}$ |

The slow-kernel gain of $+1.1$ nats/game corresponds to a self-excitation of $\gamma \approx +0.13$ on the 500 s kernel. Net of the 100 s kernel, where a team's own basket has $\gamma \approx -0.32$, a recent basket raises the team's scoring rate by about 4--6% 3--7 minutes later. Taken alone, this looks like momentum.

But the scoring-only model does not know who has the ball, and its simulated games show it:

| After a missed shot, the next play is... | Real | Sim |
|---|---:|---:|
| opponent's defensive rebound | 60% | 38% |
| same team misses again | 1.0% | 8.0% |

The model lets a team shoot and miss again 8% of the time, but in real games this almost never happens (1.0%), because possession has changed. The model also gives itself free credit: 23% of baskets come about 0.3 s after an opponent foul (free throws and and-ones), and 13% come about 1 s after the same team's offensive rebound. Conditioning on these plays is legitimate, but it is not prediction, and it lets possession effects pass for excitation. Asking whether scoring excites scoring therefore requires a model that knows the game state, which means predicting every play type.

## 5.3 With every play modeled, the slow kernels track possession

Modeling all 16 play types, the slow kernels add far more than in the scoring-only model. "Slow (scores)" drives the slow kernels by scores only; "slow (all play types)" by every play type:

| Model (all 16 play types) | Held-out LL / game | Gain |
|---|---:|---:|
| Poisson + ratings | $-1665.6$ | |
| + fast kernel | $-1300.1$ | $+365.5$ |
| + slow (scores) | $-1287.7$ | $+12.4$ |
| + slow (all play types) | $-1237.7$ | $\mathbf{+50.0}$ |

Train and test likelihoods track each other for every model, so the gain is not overfitting. But the gain does not come mainly from scoring. Breaking down the gain of the full slow kernels over the fast-kernel model ($+62.4$ nats/game in total) by play kind, the largest gains are on defensive rebounds and misses, not baskets:

| Play kind | Slow-kernel gain (nats/game) |
|---|---:|
| defensive rebound | $+19.1$ |
| missed shot | $+15.8$ |
| made basket | $+7.3$ |
| offensive rebound | $+4.9$ |
| block | $+4.7$ |
| foul | $+4.6$ |
| turnover | $+3.6$ |
| steal | $+2.5$ |

![Held-out log-likelihood gain from slow kernels driven by every play type, over the fast-kernel model, by play kind. The largest gains are on defensive rebounds and misses, not baskets.](fig/gains.svg){#fig:gains width="100%"}

The fitted excitation matrices show what the slow kernels learned. The table gives entries of the 100 s slow kernel for the home team's scoring rate: the change in its log rate just after each play, before the kernel decays. (The 500 s kernel's entries for these plays are small and of opposite sign; see Appendix A on reading individual slow entries.)

| Gains the ball | | Loses the ball | |
|---|---:|---|---:|
| opp. basket | $+1.46$ | own basket | $-1.29$ |
| opp. turnover | $+1.56$ | own turnover | $-1.31$ |
| own def. rebound | $+0.98$ | opp. def. rebound | $-0.82$ |

![Fitted excitation matrices for the fast kernel and the two slow kernels. Each cell is the change in the log rate of the row play (whose rate changes) given a just-occurring column play; blue inhibits, orange excites. Rows and columns list the home team's plays, then the away team's, so the diagonal blocks are each team's effect on itself and the off-diagonal blocks are cross-team effects.](fig/matrices.svg){#fig:matrices .wide width="100%"}

The pattern is a **"who has the ball" indicator**: gaining possession excites a team's next play, and losing it inhibits it. Whatever drives the play, whether a basket, a turnover, or a rebound, only the change of possession matters. The slow kernels appear to be reconstructing game state from decaying counters rather than capturing momentum.

## 5.4 Success does not matter: basket versus turnover

Possession and momentum make different predictions about one contrast. A made basket and a turnover both end a team's possession and hand the ball to the opponent; they differ only in whether the possession *succeeded*. If only possession matters, the two should have the same effect on the team's future scoring. If momentum exists, the basket's effect should sit above the turnover's at long lags.

![Effect of a made basket (blue) versus a turnover (orange) on the home team's future scoring rate. The curves overlap at every lag: ending a possession successfully makes no difference.](fig/kernels.svg){#fig:kernels .wide width="80%"}

The two curves are **nearly identical at every lag**. A basket helps a team's future scoring about as much as a turnover does: at 400 s the own-score effect is $+0.040$ for a basket and $+0.043$ for a turnover. The model finds no sign that a successful possession carries momentum.

## 5.5 The one long-lag effect: the foul bonus

The one long-lag effect the model does detect is the opponent *foul*: it raises a team's scoring rate by about $+0.10$ roughly 200--400 s later. This appears to correspond to the "bonus", during which teams that have reached the limit of personal fouls in a half shoot free throws automatically.

## 5.6 Goodness of fit

::: {.draft}
<!-- DRAFT (Claude): numbers from writeup/goodness_of_fit.py. -->
The time-rescaling check of Section 4.2 asks whether the models miss clustering in the scores. Pooling both sides' scores over the 1,246 held-out games gives 83,233 rescaled intervals per model; the table gives the share of intervals below 0.1 and above 3:

| Model | KS $D$ | $< 0.1$ | $> 3$ |
|---|---:|---:|---:|
| Fast kernel | 0.053 | 5.8% | 4.8% |
| + slow (scores) | 0.051 | 5.8% | 4.9% |
| + slow (all types) | 0.052 | 6.8% | 5.3% |
| Exp(1) | 0 | 9.5% | 5.0% |

With this many intervals, every model fails the KS test, but in the same direction: real scores have *fewer* very short intervals than the models expect, not more. A model that missed momentum would show the opposite, an excess of short intervals, because scores would follow each other sooner than predicted. Instead real scoring is more regular than even the full model predicts, a residual of the anti-clustering of Section 5.1. The slow kernels barely change the fit.
:::

![Rescaled intervals between a side's consecutive scores on the held-out games, under the model with slow kernels driven by every play type, against the Exp(1) density a correct model would give. Too few short intervals means real scoring is more regular than the model predicts.](fig/gof.svg){#fig:gof width="100%"}

# 6 Discussion

The evidence is consistent and convergent. Scoring in college basketball is anti-clustered: possession alternation forces the ball back and forth, and real games have fewer big runs than chance. After the fast kernel and team ratings have accounted for possession and ability, the slow kernels add $+50$ nats/game, mostly by reconstructing possession rather than capturing momentum. The most direct test — a basket and a turnover, which end a possession identically but differ only in success — shows almost no difference in downstream effect. The lone long-lag effect is the bonus.

These results are evidence of absence only in a limited sense. I find no evidence that a scored basket measurably raises the rate of the next scored basket once possession and ability are accounted for, but this is one season, one model family, and point estimates without confidence intervals (Section 7). A small momentum effect could hide beneath the possession structure, and the model says nothing about whether momentum operates in ways a scoring rate does not capture. What the data do not support is momentum as large or pervasive as the folk account suggests.

# 7 Limitations and future work

Three gaps remain. First, there are **no confidence intervals** on the basket/turnover contrast or the bonus effect; the natural next step is a game-level bootstrap on that contrast. Second, the model treats possession (the "who has the ball" indicator) and the bonus indirectly, through the kernels. Modeling them directly, as baseline covariates, would leave the slow kernels only momentum to explain, making the negative result harder to misread.

::: {.draft}
<!-- DRAFT (Claude): third gap, from the calibration appendix. -->
Third, the **slow kernels driven by every play type are poorly identified**, a problem found while calibrating the model by simulation (Appendix A). Only the team ratings are penalized; the excitation coefficients are not. Misses, rebounds and blocks move together, so the fit gives them large slow coefficients of opposite sign that cancel on typical sequences but not after a burst of misses. Evaluated along real held-out games, the model's intensity spikes in about 1% of them, and simulated games run away. The fix is a ridge penalty on the slow coefficients, chosen on the validation split. Each fit of the final model takes about 1.6 hours on 8 CPU cores, but the objective is a few large matrix-vector products per iteration and should port readily to a GPU, which would make a search over the penalty cheap. The slow-kernel results of Sections 5.3--5.5 should be rechecked under that penalty.
:::

Other extensions include fitting multiple timescales jointly, extending to more seasons, and visualizing the excitation matrices with a color scale safe for color vision deficiency.

# References {-}

::: {#refs}
:::

# Appendix A: Calibration {-}

::: {.draft}
<!-- DRAFT (Claude): appendix prose, edit or cut. Numbers are from data/runs/calibration16 (writeup/calibration.py --layout 16). -->
To check that the fitted model generates realistic games, not just realistic scoring sequences, I simulate every held-out game and compare its simulated box scores with the real one. The model is the 16-type model with team ratings, the fast kernel and slow kernels driven by scores (the "+ slow (scores)" row of Section 5.3), fit on the 4,766 training games. Its slow kernels were fit on the decay clock, so the simulations use the same breaks: halftime, each overtime start, and timeouts. Timeouts are partly a response to the run of play, so they cannot be taken from the game being predicted; each simulated game instead takes the timeout times of a random training game. For each of the 1,246 held-out games, the model simulates 100 games of the same matchup, with home and away as played. Of the 124,600 simulated games, 130 (0.1%) exploded and are dropped, leaving 98--100 per held-out game.

The 16 play types count every score together, free-throw trips included, and every miss together, so field-goal and three-point percentages cannot be read off the simulations; the comparison is on points, the home margin, turnovers and fouls. For each game, team and statistic, the real value is compared with the mean of its simulations (2,492 team-games; 1,246 games for the margin). *Slope* regresses the actual value on the simulated mean: it is 1 for a calibrated model, above 1 when predictions are too compressed and below 1 when they are too spread out. *Spread* is the root-mean-square error over the typical simulated standard deviation: 1 when the simulated spread is right, above 1 when the simulations are too narrow. *80%* is the share of real values inside the simulated 10th--90th percentile range. ESPN records every turnover as a "Lost Ball Turnover", so turnovers are complete.
:::

| Statistic | Actual | Sim. | $r$ | Slope | RMSE | Spread | 80% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Points | 72.8 | 71.0 | 0.60 | 0.87 | 11.0 | 1.10 | 77% |
| Home margin | 8.1 | 7.9 | 0.70 | 1.01 | 12.4 | 1.08 | 77% |
| Turnovers | 12.1 | 12.6 | 0.48 | 0.96 | 3.6 | 1.07 | 80% |
| Fouls | 17.0 | 16.6 | 0.42 | 0.86 | 4.0 | 1.03 | 82% |

![Actual against simulated mean for every held-out game, with the line $y = x$. Points, turnovers and fouls are per team; the margin is home minus away, per game.](fig/calibration_scatter.svg){#fig:calibration-scatter .wide width="100%"}

![Probability integral transform (PIT) of each real value: the share of its simulations below it, with ties split at random. A calibrated model gives a flat histogram (dashed line); a histogram rising to the right means real values tend to exceed the simulations.](fig/calibration_pit.svg){#fig:calibration-pit .wide width="100%"}

::: {.draft}
<!-- DRAFT (Claude): interpretation of the calibration results. -->
**Margins are well calibrated.** The home margin has a slope of 1.01 and a nearly flat PIT histogram: the model predicts how lopsided each matchup will be, and its simulated home advantage (7.9 points) is close to the real one (8.1).

**Points run slightly low, and turnovers slightly high.** Simulated teams score 1.8 points fewer than real ones on average, and the PIT histogram for points rises to the right; simulated turnovers are 0.5 per team too many, and the PIT histogram for turnovers has its excess at the left. Fouls are close on average, but their slope of 0.86 means the predicted differences between matchups are somewhat too large.

**The simulations are slightly too narrow.** Spreads of 1.03--1.10 and coverage of 77--82% mean real box scores vary a little more than the simulations do, most for points and the margin, where heavier ends in the PIT histograms show real games landing outside the simulated range more often than they should.

**The final model is not calibrated here, and calibrating it exposed a problem.** The model of Sections 5.3--5.5, with slow kernels driven by every play type, cannot be simulated reliably: with the same breaks, 13% of its simulated games explode (57% without breaks). The cause is in the fitted coefficients, not the simulator. Misses, rebounds and blocks move together, so their slow coefficients are large and opposite in sign, across play types and between the two timescales (for the home offensive-rebound rate, the home team's own misses contribute about $+18$ on the 100 s kernel and $-11$ on the 500 s kernel at their peak), and they cancel along typical sequences. A short burst of misses leaves them uncancelled. This happens in real games too: evaluated along the 1,246 real held-out games, the model expects the right number of each play type in 99% of them, but in one game it expects 9,375 home blocks (there were 5). A simulated spike produces more of the plays that feed it, and the game runs away. The individual slow entries of the excitation-matrix figure should be read with this in mind; the held-out log-likelihoods of Section 5.3 already pay for these spikes. Section 7 describes the fix, a penalty on the slow coefficients.
:::

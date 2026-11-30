---
title: "Is There Momentum in College Basketball?"
subtitle: "A Hawkes-process approach"
author: "Cameron Reid — CS 594"
bibliography: ../docs/citations.bib
link-citations: true
revealjs-url: https://unpkg.com/reveal.js@4.6.1
theme: white
css: style.css
slideNumber: true
width: 1280
height: 800
---

## {#cold-open}

<iframe data-src="https://www.youtube.com/embed/CTjhXFDQVXY?rel=0&amp;playsinline=1&amp;enablejsapi=1"
  width="405" height="720" data-autoplay
  title="Cam Heide highlight (New York Post Sports)"
  allow="autoplay; encrypted-media; picture-in-picture; fullscreen"
  referrerpolicy="strict-origin-when-cross-origin"
  style="border:0; border-radius:12px;"></iframe>

::: notes
* I'm a Purdue alum
* This is the 2024 national championship game
* Purdue is down 7 after this dunk. Surely, if there is momentum, this is the shift?
:::

## The claim

- "They've got all the momentum right now."
* **Good performance begets good performance**

. . .

**Goal**: devise a model of college basketball that explicitly models momentum

::: notes
* If you follow sports, you've heard of "momentum": teams have it, big plays gain or lose it, etc. You want to have momentum.
* Announcers love to talk about it
* Athletes will *insist* that it's real
* The idea: if you're playing well, you play better in the future
:::

## Hawkes processes

Hawkes [@hawkes1971]: every past event adds a decaying bump.

$$
\lambda(t) = \mu + \sum_{t_n < t} \alpha\, e^{-\beta (t - t_n)}
$$

![](fig/hawkes.svg){width=78%}

::: notes
Originally for earthquakes: a quake makes aftershocks more likely. Also used for trades, tweets, crime. mu is the background rate; alpha is how much each event excites; beta is how fast that fades (1/beta = memory). alpha/beta < 1 keeps it from exploding: each event has fewer than one "child" on average. Momentum translates directly: does a basket raise the rate of more baskets? Poisson is the alpha = 0 null. ~1.5 min.
:::

## Why Hawkes processes fits

- **Momentum = self-excitation.** If a basket makes the next basket more likely, $\alpha > 0$; no momentum means $\alpha = 0$, a plain Poisson process.
- **Multivariate:** many event types, each exciting the others with its own $\alpha_{ij}$
- **Fit by maximum likelihood**: the log-likelihood has a closed form $$\textstyle \ell = \sum_n \log \lambda(t_n) - \int_0^T \lambda(t)\,dt$$

::: notes
The likelihood rewards high intensity where events happened and penalizes
intensity everywhere else (the compensator integral). ~1 min.
:::

## Data

- Men's D-I play-by-play from `hoopR` / ESPN [@hoopR], **2025 season**
- **6,012 games**, ~293 plays per game
- 16 play types: **8 kinds × home/away**
  - made basket, missed shot, defensive / offensive rebound,
    turnover, steal, block, foul
- Game-clock seconds; plays in the same clock second spread out in ESPN's order;
  free-throw trips merged into one scoring play
- Timeouts kept separately
- 80/20 train/test split **by game** (1,246 held-out games)

::: notes
Each play gets one of 16 types. Merging FT trips stops one trip from looking like
a burst of three scores. ~1 min.
:::

## Model: a log-link Hawkes process

Every play type $i$ has an intensity (expected plays per second):

$$
\begin{aligned}
\log \lambda_i(t) = {} & \underbrace{\mu_i(t, \text{lead})}_{\text{baseline}}
+ \underbrace{o_k[T] + d_k[O]}_{\text{team ratings}} \\
& + \underbrace{\textstyle\sum_j \alpha_{ij} S_j(t)}_{\text{fast: } \sim 7\,\text{s}}
+ \underbrace{\textstyle\sum_{j,m} \gamma_{ijm} R_{jm}(t)}_{\text{slow: } 100\,\text{s},\ 500\,\text{s}}
\end{aligned}
$$

$$
S_j(t) = \sum_{\substack{t_n < t \\ \text{type } j}} e^{-\beta (t - t_n)}
\qquad
R_{jm}(t) = \sum_{\substack{t_n < t \\ \text{type } j}} e^{-\beta_m (\tau(t) - \tau(t_n))}
$$

<small>$\tau$: the decay clock, which jumps ahead at timeouts and halftime</small>

::: notes
Left side: the log of play type i's rate at time t. Sixteen of these, one per
play type (e.g. "home team misses a shot"). Everything on the right adds on
the log scale, so each term multiplies the rate.

Baseline mu: the rate with no history. A separate level for each 2-minute
chunk of the game (end-of-half fouling and late-game pace look nothing like
minute 5), plus a smooth function of the current lead (teams play differently
up 20 than down 20). Leading the game is handled here, so it can't masquerade
as momentum.

Team ratings: o is how often team T does kind-k plays, d is how often
opponent O lets teams do them. Constant all season, shrunk toward zero. This
is the ability control: good teams score a lot, and that isn't momentum.

Fast kernel: S_j is a decaying count of recent type-j plays, with about a
7-second memory. alpha_ij says how a type-j play changes the rate of type i
right afterward: a miss makes a rebound very likely, a basket makes another
basket by the same team very unlikely. This is the mechanics of a possession.

Slow kernels: the same idea, but R_jm decays over about 100 s and about 500 s,
so it remembers the last few minutes. gamma is the momentum candidate: if
your basket raises your scoring rate minutes later, it shows up here.

S_j formula: sum over earlier type-j plays of e^(-beta * time since). It jumps
by 1 at each play and fades; beta sets the fade speed.

R_jm differs in two ways. m picks the timescale: beta_1 = 0.01 (~100 s) and
beta_2 = 0.002 (~500 s). And time is measured on the decay clock tau, not the
game clock: tau runs with the game clock but jumps ahead at each stoppage by
roughly the real time that passes (about 15 min at halftime, 30-60 s for a team
timeout, ~2 min for a TV timeout). So a timeout really does let momentum cool
off. The fast kernel stays on the game clock, since it is about possession
length.
:::

## Model: the pieces

- Classic Hawkes [@hawkes1971] is additive, so it can't express **inhibition**
  ($\alpha < 0$ makes $\lambda$ go negative). The log link fixes that and keeps
  the fit **convex**.
- **Fast** kernel: possession mechanics (a miss sets up a rebound, a score hands
  over the ball)
- **Slow** kernels: the momentum candidate. They decay **across timeouts** too.
- **Ratings:** per play kind, each team gets an *own* rating (how often it does X) and an *opponent* rating (how often it lets opponents do X)

::: notes
The fast kernel is possession plumbing. Momentum, if it exists, should show up
in the slow terms *after* the fast kernel and the ratings have had their say. The
compensator integral is exact for the fast kernel; slow terms are frozen at
piece midpoints. ~2 min.
:::

## Reading the log-likelihood

- Score = held-out log-likelihood per game (higher is better)
- **Only differences mean anything**: the absolute value shifts with the time unit
- Models are **nested**: Poisson ⊂ fast ⊂ fast + slow, each fit on the same games
- Per scoring play: going from Poisson to Hawkes moves
  $-5.27 \to -4.23$ nats, i.e. about **2.8×** more probability density on the
  moments scores actually happened

::: notes
Give people a scale before showing tables. ~1 min.
:::

## Step 1: model only scoring

| Model (scoring plays only) | Held-out LL / game | Gain |
|---|---:|---:|
| Poisson | −352.2 | |
| + team ratings | −351.7 | +0.5 |
| + fast kernel (all play types as inputs) | −283.4 | +68.3 |
| + slow kernels (driven by scores) | −282.2 | **+1.1** |

. . .

Own-score effect at ~500 s: **γ ≈ +0.13**, i.e. about **+6%** scoring rate per
recent basket, 3–7 minutes later.

**…that looks like momentum?**

::: notes
This was the exciting moment. A small but consistent positive effect that
survived the team ratings (it was +0.17 before them). ~1.5 min.
:::

## Sanity check: simulate games

![](fig/runs.svg){width=80%}

Real basketball has **fewer** big runs than chance. Possession alternation forces
the ball back and forth.

::: notes
I fit all 16 play types and simulated 500 games by thinning. The Poisson model
produces 15-point runs in 38% of games; real games 11%; Hawkes 11%. Any
momentum effect would be a small bump on strong anti-clustering. ~1.5 min.
:::

## Simulated games are plausible…

| | Real | Hawkes sim | Poisson sim |
|---|---:|---:|---:|
| Points / game | 146 | 140 | 144 |
| Home margin | +7.7 | +8.3 | +7.7 |
| Median gap between scores | 28 s | 29 s | 25 s |
| Games with a 15+ point run | 11.4% | 10.8% | 38.4% |
| Exploded games | | 0 / 500 | |

All 16 play types: per-game counts within ~10% of real.

## …but the play-by-play is wrong

| After a missed shot, the next play is… | Real | Sim |
|---|---:|---:|
| opponent's defensive rebound | 60% | 38% |
| same team misses again | 0.9% | 8.0% |

- The model **doesn't know who has the ball**.
- The scoring-only likelihood also got **free credit**:
  - 23% of baskets come ~0.3 s after an opponent foul (free throws, and-ones)
  - 13% come ~1 s after the same team's offensive rebound

**Modeling only scoring was too narrow a question.**

::: notes
This is the turn in the story. Conditioning on the foul is legitimate but it is
not prediction. So: model every play type, not just scoring. ~1.5 min.
:::

## Step 2: model every play type

| Model (all 16 play types, with ratings) | Held-out LL / game | Gain |
|---|---:|---:|
| Poisson | −1665.6 | |
| + fast kernel | −1300.1 | +365.5 |
| + slow kernels driven by scores | −1287.7 | +12.4 |
| + slow kernels driven by **all** play types | −1237.7 | **+50.0** |

No overfitting: train and test track each other for every model.

**+50 nats per game from slow kernels. Huge momentum?**

## Where the slow kernels help

![](fig/gains.svg){width=72%}

Biggest gains are **rebounds and misses**, not baskets.

::: notes
If this were momentum, you'd expect the gain on made baskets. ~1 min.
:::

## What the slow kernels actually learned

**Defensive rebound (home):**
opponent miss **+5.1**, own def. rebound **−5.5**, opponent off. rebound **−5.0**

→ a counter of *opponent misses not yet rebounded*

**Home scoring, 100 s kernel:**

| Gains the ball | | Loses the ball | |
|---|---:|---|---:|
| opp. basket | +1.46 | own basket | −1.29 |
| opp. turnover | +1.56 | own turnover | −1.31 |
| own def. rebound | +0.98 | opp. def. rebound | −0.82 |

→ a **"who has the ball"** indicator

The fast kernel fades in ~7 s, so the slow kernels were drafted to **rebuild
possession**.

::: notes
The model is reconstructing game state from decaying counters. Big likelihood
gain, zero momentum content. ~1.5 min.
:::

## The momentum test: basket vs turnover

Both **end your possession**. They differ only in whether you *succeeded*.

![](fig/kernels.svg){width=92%}

**Identical at every lag.** A basket helps your future scoring exactly as much
as a turnover does.

::: notes
This is the cleanest contrast the model offers: same possession outcome,
opposite success. Momentum predicts the blue curve sits above the orange one
at long lags. It doesn't: +0.040 vs +0.043 at 400 s. ~1.5 min.
:::

## Back to Cam Heide

![](fig/title_game.svg){width=92%}
![](fig/final_score.png){width=92%}

::: notes
* The dunk cut it to 7. UConn scored the **next 6**, led by 17 eight minutes
* Final: UConn by 15
:::

## Conclusions

- Scoring in college basketball is **anti-clustered**: possession alternation
  dominates.
- After possession mechanics and team ability: **no evidence of scoring
  momentum**. Baskets and turnovers have the same downstream effect.
- The apparent momentum (+0.13) in the scoring-only model was really
  **possession counting** in disguise.
- The one long-lag effect: opponent fouls raise your scoring ~200–400 s later
  (+0.10). That looks like the **bonus**, not momentum.

**Prior confirmed: momentum is (mostly) a story we tell.**

## Caveats and next steps

- **No confidence intervals yet:** game-level bootstrap on the basket − turnover
  contrast
- **Model possession and the bonus directly**, as baseline covariates, so the
  slow kernels only have momentum left to explain
- **Defensive momentum:** steal vs defensive rebound (both win the ball back)
- **Timeouts:** refit without decay across timeouts. Does a timeout stop a run?
- One season; season-level ratings don't capture per-night form
- Sparse or low-rank excitation (L1 / nuclear norm) for the 16×16 matrices
  [@zhou2013]

## Thanks {.unnumbered}

Code: <https://github.com/csreid/hawkes-cbb>

## References {.unnumbered}

::: {#refs}
:::

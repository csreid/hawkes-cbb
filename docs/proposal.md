---
title: "Is There Momentum in College Basketball? A Hawkes-Process Approach"
subtitle: "CS 594 Project Proposal"
author: "Cameron Reid (<creid22@uic.edu>)"
fontsize: 12pt
geometry: letterpaper, margin=0.8in
colorlinks: true
bibliography: citations.bib
link-citations: true
---

**Dataset.** Men's college basketball play-by-play from the `hoopR` package (SportsDataverse) [@hoopR], which exposes ESPN data for every NCAA D-I game: roughly 5,500 games per season and 400--500 timestamped events per game (shots, rebounds, turnovers, fouls) with team, period, clock and running score. A few seasons is a few million rows, which fits on a laptop. I also have access to a GPU workstation with 64GB of VRAM that should allow for fast iteration.

**Task.** Does scoring cluster beyond what game context explains? That is, does a scoring run raise a team's near-term scoring rate? We will take as input the history of scoring events (time, team, points) and context (margin, period). Given this, we want to predict the next scoring events. The model's $\hat y$ is the conditional intensity of each team's scoring given the history, scored by held-out log-likelihood. I will need to convert the clock to elapsed time and remove stoppage gaps; break ties between simultaneous events; and find a reasonable mapping of play text to an enumerated set of plays.

**Optimization Pipeline**: The model is a 2-dimensional (home/away scoring) Hawkes process [@hawkes1971]:

$$\lambda_i(t)=\mu_i(t)+\sum_{j}\sum_{t_k^{(j)}<t}\alpha_{ij}\,\beta\, e^{-\beta(t-t_k^{(j)})},\qquad i,j\in\{\text{home},\text{away}\}.$$

The diagonal $\alpha_{ii}$ is the momentum quantity; cross terms $\alpha_{ij}$ capture response to the opponent (likely $\le 0$, since a score hands over the ball). Unknowns: baseline $\mu$ (small basis in time and margin), $\alpha\in\mathbb{R}^{2\times 2}$, decay $\beta$. Fit by

$$\min_{\mu,\alpha}\; -\sum_i\Big[\sum_k \log\lambda_i(t_k^{(i)})-\int_0^T\lambda_i(t)\,dt\Big]+\rho\|\alpha\|_1 $$

Evidence for momentum: $\alpha_{ii}>0$ with game-level bootstrap intervals, branching ratio, likelihood gain over the baseline-only Poisson model, and time-rescaling residuals on held-out games.

**Regularization and algorithms.** The $\ell_1$ term (nuclear norm on $\alpha$, once extended to many event types [@zhou2013]) is non-differentiable, so simple gradient descent is not an option there. To cope with this I will need to explore proximal gradient methods.

<!--so I use proximal gradient/FISTA with soft-thresholding and backtracking line search, declare convergence on the proximal gradient-mapping norm (constant-step subgradient descent just oscillates at kinks), and compare to diminishing-step subgradient descent and EM. The exponential kernel gives $O(n)$ likelihood/gradient evaluations by recursion. I will study how convergence depends on $\beta$ and near-critical $\rho(\alpha)\to 1$; $\rho$ is chosen on held-out likelihood.-->

\vspace{-4pt}

## References {-}

\small

::: {#refs}
:::

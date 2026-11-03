---
geometry: margin=1in
bibliography: citations.bib
link-citations: true
colorlinks: true
---

# Is There Momentum in College Basketball? A Hawkes-Process Approach
CS 594 Progress Report — Cameron Reid

## Data and Preprocessing
<!-- hoopR / ESPN play-by-play, seasons used (2023-2025), approx. games/events. Game-clock time, tie-breaking within a second, free-throw merging, 16 play types. Mention synthetic data used for pipeline checks. -->

Data comes from `hoopR` [@hoopR], which uses ESPN play-by-play data. Currently, I'm examining the 2023-25 season. The play-by-play data is preprocessed to create a sequence of events, each with one of 8 play types each for home and away teams which enumerate the broad strokes of the types of plays that are possible: field goals, rebounds, steals, and so on. Free throws are merged into a single scoring event to avoid polluting the model.

To validate the usefulness of the learning pipeline, I've also created synthetic generators for play-by-play data. These create a sequence of scoring plays that attempt to mimic those from actual games. I intentionally do not use a point process directly, but rather a simpler model that attempts to introduce the same confounds as seen in the real data, with an optional "heat" parameter that induces momentum-like structure. These provided excellent insight during early trials with the simply 2-layer Hawkes model (discussed below): a model trained on data with momentum looks quite different from one trained on data without it, which validates the approach. However, these synthetic generators do not emit non-scoring plays, and so they've fallen out of alignment with the current modeling approach.

## Model

The initial implementation of the model used a linear Hawkes model [@hawkes1971] exclusively on scoring plays. This worked well as a proof of concept, as discussed above. However, it has some clear limitations. First, it only considers scoring plays, but folk wisdom on this topic dictates that momentum can also swing from defensive plays, and that things like timeouts can stop momentum. Even worse, the linear Hawkes model is ill-defined for the data under discussion[^1], which needs inhibitory signaling (i.e., $\alpha_{i,j} < 0$). To see this, consider the likelihood:

\begin{align*}
\lambda_i(t) &= \mu_i(t) + \sum_{k:\, t_k < t} \alpha_{i,j_k} \, \beta \, e^{-\beta (t - t_k)} \\
\ell &= \sum_{k} \log \lambda_{i_k}(t_k) - \sum_i \int_0^T \lambda_i(t) \, dt
\end{align*}

where $\lambda_i$ is the intensity for team $i$, $t_k$ and $j_k$ are the time and type of the $k$-th event, $\alpha_{i,j}$ is the excitation of $i$ by events of type $j$, and $\beta$ is the decay rate. If we admit $\alpha_{i,j}$ to be potentially negative, then $\lambda_i$ is unbounded below. This makes $\ell$ unbounded above, and so $\ell$ has no maximum value and can't meaningfully be maximized.

To start to address these issues, the current version of the model uses a log-link nonlinear Hawkes model for two scoring intensities, one for each team, with excitation coming from the play history:

\begin{align*}
\lambda_i(t) &= \exp\!\left(\mu_i(t) + \sum_{k:\, t_k < t} \alpha_{i,j_k} \, \beta \, e^{-\beta (t - t_k)}\right) \\
\ell &= \sum_{k} \log \lambda_{i_k}(t_k) - \sum_i \int_0^T \lambda_i(t) \, dt
\end{align*}

where the symbols are as above. The history still enters additively, but inside the exponential, so $\lambda_i(t) > 0$ for any sign of $\alpha_{i,j}$ and the likelihood is well-defined with inhibitory effects.

## Early Results & Remaining Work

Right now, only intensity of scoring plays is maintained. Ideally, the model should incorporate a full excitation matrix (as in multi-dimensional Hawkes models with sparse or low-rank infectivity [@zhou2013]), which should allow me to see potential momentum swings at a more granular level.

Additionally, there are some significant gaps in the play-by-play handling at the moment that may require some careful handling; for example, folk wisdom maintains that calling a timeout is necessary to stop a run. If this is true, that is an antidote to momentum that is currently unaccounted for entirely.

This exploration of the data has also revealed that there are multiple levels of self-excitation and -inhibition. To be specific, most of the structure seems to be dominated by possession changes, and it's possible that momentum shows up at a different timescale in the residuals left from that structure. My immediate next step is to try to fit the model jointly for multiple timescales, though the details of that are fuzzy for now.

## References

::: {#refs}
:::

---

<!--
OLD CONTENT (kept for reference; too verbose)

# Current Progress

The data source has been identified, and I'm working with three seasons of data (2023-20250). The Hawke's model has been implemented. After implementation, some issues were discovered that require iteration on the base model.

Primarily, a linear Hawke's process is insufficient to model the game data. To see this, consider a simple Hawke's model of one team's scoring plays:

$$
\lambda(t) = \mu(t) + \sum_{\alpha_{i,j}} \cdot \beta \operatorname{exp}(-\beta\cdot (t - t_k))
$$

and the likelihood of points $t$ under this model:

$$
L(t) = \sum \log \lambda(t_k) - \int \lambda \text{dt}
$$

Further consider that immediately upon scoring, the rate of scoring for the team we're modeling drops sharply due to the change of possession. Thus, our intensity $\alpha$ needs to be negative. Notice that with negative $\alpha$, the sum in $\lambda$ can be negative, which allows $-\int \lambda \text{dt}$ to become unboundedly large.
-->

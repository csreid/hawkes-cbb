# Is There Momentum in College Basketball? A Hawkes-Process Approach
CS 594 Progress Report — Cameron Reid

## Data and Preprocessing
<!-- hoopR / ESPN play-by-play, seasons used (2023-2025), approx. games/events. Game-clock time, tie-breaking within a second, free-throw merging, 16 play types. Mention synthetic data used for pipeline checks. -->

Data comes from `hoopR`, which uses ESPN play-by-play data. Currently, I'm examining the 2023-25 season. The play-by-play data is preprocessed to create a sequence of events, each with one of 8 play types each for home and away teams which enumerate the broad strokes of the types of plays that are possible: field goals, rebounds, steals, and so on. Free throws are merged into a single scoring event to avoid polluting the model.

To validate the usefulness of the learning pipeline, I've also created synthetic generators for play-by-play data. These allow me to confirm that self-excitation will show up as I expect it to in the learned model.

## Model

The initial implementation of the model used a linear Hawkes model exclusively on scoring plays.

The current version of the model uses a log-link nonlinear Hawke's model for two scoring intensities, one for each team, with excitation coming from the play history.

## Early Results & Remaining Work

Right now, only intensity of scoring plays is maintained. Ideally, the model should incorporate a full excitation matrix, which should allow me to see potential momentum swings at a more granular level.

Additionally, there are some significant gaps in the play-by-play handling at the moment that may require some careful handling; for example, folk wisdom maintains that calling a timeout is necessary to stop a run. If this is true, that is an antidote to momentum that is currently unaccounted for entirely.

## References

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

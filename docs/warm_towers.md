# Warm-Temperature Kresling Towers: Harmonic Approximation vs. `PT-CHMC`

27 December 2026. Computed with `manifold_chmc.eval.warm_towers` using the same tower geometry, energy, crossing guard, and sampler implementation as the main paper.

## Summary of Results

Across all four Kresling towers, `PT-CHMC` reproduces exact branch occupancies at warm temperatures where the harmonic (Laplace) approximation breaks down. At the cold endpoint ($\beta = 3.0$), the harmonic formula remains accurate.

![Warm-temperature tower occupancies](warm_towers.png)

*All-collapsed occupancy across inverse temperature $\beta$. Error bars show 95% confidence intervals across 24 independent chains.*

All-collapsed occupancy near $\beta \approx 0.15$ (barrier height $\approx 1.5\,k_B T$ on the symmetric towers):

| Tower | $\beta$ | Laplace | Importance-sampling ref. | `PT-CHMC` ($\pm 1\text{ SE}$) |
|---|---:|---:|---:|---:|
| 1-story | 0.150 | 0.692 | 0.562 | 0.567 $\pm$ 0.012 |
| 2-story | 0.150 | 0.572 | 0.381 | 0.392 $\pm$ 0.011 |
| Asymmetric 2-story | 0.169 | 0.559 | 0.390 | 0.385 $\pm$ 0.011 |
| 3-story | 0.153 | 0.411 | 0.229 | 0.244 $\pm$ 0.016 |

Total variation distance from the independent importance-sampling reference over all branches (0 = exact):

| Tower | $\beta$ | Laplace | `PT-CHMC` |
|---|---:|---:|---:|
| 1-story | 0.150 | 0.130 | 0.005 |
| 2-story | 0.150 | 0.191 | 0.021 |
| Asymmetric 2-story | 0.169 | 0.169 | 0.005 |
| 3-story | 0.153 | 0.199 | 0.026 |
| 1-story | 3.0 | 0.000 | 0.025 |
| 2-story | 3.0 | 0.001 | 0.028 |
| Asymmetric 2-story | 3.0 | 0.001 | 0.007 |

At all four warm settings, a multi-state Hotelling $T^2$ test rejects the harmonic Laplace formula ($p < 2 \times 10^{-8}$) and fails to reject the importance-sampling reference. Across all 31 tower-temperature settings, `PT-CHMC` differs from the reference at $p < 0.05$ once (3-story, $\beta = 0.073$, $p = 0.03$), consistent with random variation (note that temperatures on the same tower are correlated via replica swaps).

## Cold-Temperature Convergence Improvements ($\beta = 3.0$)

Using 24 chains initialized symmetrically (half deployed, half collapsed) with longer burn-in also reduces cold-endpoint variance relative to the earlier 8-chain runs:

- 2-story TV distance from Laplace: 0.080 in the 8-chain run, **0.028** here.
- Asymmetric 2-story TV distance from Laplace: 0.050 in the 8-chain run, **0.007** here.
- Entropic boost of the fully collapsed state (`CC`): 2.41$\times$ in the 8-chain run, **2.60 $\pm$ 0.15$\times$** here (reference: 2.61$\times$).

## Scope and Caveats

- The harmonic well assumption holds at low temperature and fails at warm temperatures; `PT-CHMC` stays consistent with the independent importance-sampling reference in both regimes.
- On towers of this dimension (1–3 stories), direct importance sampling around the equilibria is more precise than MCMC, though its effective sample fraction drops with dimension (lowest effective fraction falls from 54% at 1 story to 3% at 3 stories).
- Below $\beta \approx 0.1$, barrier heights fall below $1\,k_B T$, so "collapsed" and "deployed" become geometric height partitions rather than distinct metastable basins; $\beta \approx 0.15$ is the cleanest regime for comparison.
- $\beta$ remains dimensionless in the current reduced-unit energy model and still needs a physical temperature mapping for real cardstock/polymer sheets.
- The 3-story tower was evaluated only across its seven warmest replicas. At the two coldest of those replicas, maximum single-branch $\hat{R}$ is 1.054 and 1.064 (slightly above the 1.05 threshold), so those two points should not be cited as converged.

## Experimental Details

- **Sampler:** Published replica ladders and step settings, 24 chains per tower (12 started deployed, 12 collapsed). Rounds (burn-in): 1-story 3,000 (1,000), both 2-story towers 2,000 (500), 3-story 1,000 (250).
- **Independent reference:** Adapted multivariate-$t$ importance sampling on tangent charts of the exact constraint manifold using the same energy and crossing guard. Two independent proposal configurations agree within TV $\le 0.014$, and chart coverage reaches 100% of checked sampler states.
- **Verification:** Zero panel crossings across 21,240 checked states; maximum constraint residual $10^{-11}$. `tests/test_warm_towers.py` and the sampler/tower unit tests pass.
- **Checkpointing:** Because JAX compiled-loop memory grew during long 2-story runs, `warm_towers.py` checkpoints and resumes every 500 rounds.

## Files

- `src/manifold_chmc/eval/warm_towers.py`: runner, importance-sampling reference, and merger.
- `tests/test_warm_towers.py`: unit and archived-agreement checks.
- `docs/warm_towers.json`: complete per-state and per-temperature metrics.
- `docs/warm_towers.png`: summary plot across all four towers.
- Manuscript integration target: `docs/paper.md` Section 5.2 (following the equilibrium-distribution paragraph).

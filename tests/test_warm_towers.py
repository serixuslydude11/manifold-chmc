"""Checks of the warm-tower state probabilities and their independent reference."""

import json
from pathlib import Path

import jax
import numpy as np

from manifold_chmc.eval import warm_towers as wt

jax.config.update("jax_enable_x64", True)


def test_warm_towers_reference_and_archived_agreement():
    # The independent reference must reproduce the harmonic formula where the wells are harmonic.
    prob, branch_fn, exact, betas = wt._build("s1")
    wells, lift = wt._charts(prob, exact)
    p, se, _ = wt._importance(wells, lift, branch_fn, betas[-1], np.random.default_rng(0), 2000, 5, 1.5)
    assert np.allclose(p, [0.308, 0.692], atol=5 * se.max()) and se.max() < 0.02

    # The agreement test accepts the true mean and rejects a shifted one.
    x = np.random.default_rng(0).dirichlet([30, 20, 40, 50], 24)
    mean = np.array([30, 20, 40, 50]) / 140
    assert wt.hotelling_p(x, mean) > 0.01 > wt.hotelling_p(x, mean + [0.1, -0.1, 0.0, 0.0])

    data = json.loads(Path("docs/warm_towers.json").read_text(encoding="utf-8"))
    assert set(data) == set(wt.TOWERS)
    for tower in data.values():
        hot = tower["temperatures"][0]
        assert all(t["n_crossed"] == 0 for t in tower["temperatures"])
        assert hot["tv_ptchmc_reference"] < 0.5 * hot["tv_laplace_reference"]

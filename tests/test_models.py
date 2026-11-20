import numpy as np
import pandas as pd
import pytest

from src import models


def test_poisson_deviance_zero_at_truth_and_positive():
    y = np.array([0, 1, 3, 0, 2])
    assert models.poisson_deviance(y, np.where(y > 0, y, 1e-12)) == pytest.approx(0, abs=1e-8)
    assert models.poisson_deviance(y, np.full(5, y.mean())) > 0


def test_glm_offset_recovers_coefficients():
    rng = np.random.default_rng(0)
    n = 20_000
    df = pd.DataFrame({"x": rng.normal(size=n), "snaps": rng.uniform(100, 1000, n)})
    df["y"] = rng.poisson(np.exp(-7 + 0.3 * df["x"]) * df["snaps"])
    fit = models.fit_count_glm(df, "y ~ x")
    assert fit.params["Intercept"] == pytest.approx(-7, abs=0.05)
    assert fit.params["x"] == pytest.approx(0.3, abs=0.03)


def test_lorenz_gini_perfect_vs_random():
    y = np.array([0, 0, 0, 1, 5.0])
    assert models.lorenz_gini(y, y)[2] > models.lorenz_gini(y, -y)[2]


def test_em_lognormal_mixture_recovers_and_monotone():
    rng = np.random.default_rng(1)
    z = np.concatenate([rng.normal(0.5, 0.3, 3000), rng.normal(2.0, 0.4, 1500)])
    fit = models.em_lognormal_mixture(np.exp(z), K=2)
    assert np.all(np.diff(fit["history"]) > -1e-6)            # vraisemblance croissante
    assert np.sort(fit["mu"]) == pytest.approx([0.5, 2.0], abs=0.08)
    assert np.sort(fit["w"]) == pytest.approx([1 / 3, 2 / 3], abs=0.05)


def test_temporal_split_disjoint():
    df = pd.DataFrame({"season": [2020, 2022, 2023, 2024]})
    tr, te = models.temporal_split(df)
    assert set(tr.season) == {2020, 2022} and set(te.season) == {2023, 2024}

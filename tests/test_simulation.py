import numpy as np
import pytest
from scipy import stats

from src import simulation as sim


@pytest.fixture
def e():
    return np.random.default_rng(0).uniform(100, 1000, 2000)


def test_poisson_mle_unbiased_and_cramer_rao(e):
    lam = 7e-4
    rng = np.random.default_rng(1)
    Y = sim.simulate_poisson(lam, e, R=4000, rng=rng)
    est = sim.poisson_rate_mle(Y, e)
    assert abs(est.mean() - lam) < 4 * est.std() / np.sqrt(est.size)
    crb = 1 / sim.poisson_fisher_info(lam, e)
    assert est.var() == pytest.approx(crb, rel=0.1)  # efficace : atteint la borne


def test_nb_simulation_variance(e):
    lam, k = 1e-3, 2.0
    Y = sim.simulate_nb(lam, e[:1], k, R=200_000, rng=np.random.default_rng(2))[:, 0]
    mu = lam * e[0]
    assert Y.mean() == pytest.approx(mu, rel=0.02)
    assert Y.var() == pytest.approx(mu + mu ** 2 / k, rel=0.05)


def test_nb_mle_and_moments_recover_k(e):
    lam, k = 2e-3, 1.5
    y = sim.simulate_nb(lam, e, k, R=1, rng=np.random.default_rng(3))[0]
    y = np.concatenate([y] * 3); ee = np.concatenate([e] * 3)
    fit = sim.nb_mle(y, ee)
    assert fit["k"] == pytest.approx(k, rel=0.3)
    assert sim.nb_moments(y, ee)[1] == pytest.approx(k, rel=0.4)


def test_lrt_overdispersion_size_under_h0(e):
    rng = np.random.default_rng(4)
    p = [sim.lrt_overdispersion(y, e)["p_value"] for y in sim.simulate_poisson(5e-4, e, 300, rng)]
    rej = np.mean(np.array(p) < 0.05)
    assert rej < 0.05 + 3 * sim.mc_se_proportion(0.05, 300)


@pytest.mark.parametrize("method", ["wald", "lr", "garwood"])
def test_rate_ci_contains_estimate(method):
    lo, hi = sim.rate_ci(30, 10_000, method=method)
    assert lo < 30 / 10_000 < hi


def test_garwood_coverage_at_least_nominal():
    rng = np.random.default_rng(5)
    lam, E = 3e-3, 1000.0
    ys = rng.poisson(lam * E, 2000)
    ci = np.array([sim.rate_ci(y, E, method="garwood") for y in ys])
    assert sim.coverage(ci[:, 0], ci[:, 1], lam)["coverage"] >= 0.94


def test_mc_estimator_study_shape():
    df = sim.mc_estimator_study(lambda n, R, rng: rng.poisson(2.0, (R, n)),
                                lambda Y: Y.mean(axis=1), 2.0, ns=[10, 100], R=500, seed=0)
    assert list(df["n"]) == [10, 100]
    assert df["mse"].iloc[1] < df["mse"].iloc[0]


def test_empirical_bayes_and_shrinkage():
    rng = np.random.default_rng(6)
    a, b = 4.0, 4000.0
    e_g = rng.uniform(5_000, 50_000, 300)
    y_g = rng.poisson(rng.gamma(a, 1 / b, 300) * e_g)
    a_hat, b_hat = sim.empirical_bayes_gamma(y_g, e_g)
    assert a_hat / b_hat == pytest.approx(a / b, rel=0.15)
    post = sim.gamma_poisson_posterior(y_g, e_g, a_hat, b_hat)
    assert np.all((post["shrinkage"] > 0) & (post["shrinkage"] < 1))


def test_aggregate_loss_compound_poisson_mean():
    rng = np.random.default_rng(7)
    S = sim.simulate_aggregate(lambda n, r: r.poisson(3.0, n), lambda m, r: r.exponential(2.0, m),
                               200_000, rng)
    assert S.mean() == pytest.approx(6.0, rel=0.02)          # E[N]E[X]
    assert S.var() == pytest.approx(3.0 * 8.0, rel=0.05)     # E[N]E[X²]
    r = sim.var_tvar(S, 0.995)
    assert r["TVaR"] >= r["VaR"] >= r["mean"]

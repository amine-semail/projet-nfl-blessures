"""Fonctions Monte Carlo et d'inférence pour le projet Stat (testées dans tests/).

Conventions
-----------
* Chaque expérience reçoit son propre ``np.random.Generator``
  (``np.random.default_rng(seed)``) : jamais d'état global.
* Code vectorisé : les simulations renvoient des matrices ``R × n``.
* Modèle de fréquence : Y_i ~ Poisson(λ e_i) ou NB2 de moyenne μ_i = λ e_i et
  de taille k (Var = μ + μ²/k) ; e_i = exposition (snaps).
"""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
import pandas as pd
from scipy import optimize, special, stats


# --------------------------------------------------------------------------- #
# Simulation des comptages
# --------------------------------------------------------------------------- #
def simulate_poisson(lam: float | np.ndarray, e: np.ndarray, R: int, rng: np.random.Generator) -> np.ndarray:
    """Matrice R × n de Y_i ~ Poisson(λ e_i)."""
    mu = np.broadcast_to(np.asarray(lam) * np.asarray(e, float), (R, len(e)))
    return rng.poisson(mu)


def simulate_nb(lam: float | np.ndarray, e: np.ndarray, k: float, R: int, rng: np.random.Generator) -> np.ndarray:
    """Matrice R × n de NB2(μ = λ e, k) via le mélange Gamma-Poisson."""
    mu = np.broadcast_to(np.asarray(lam) * np.asarray(e, float), (R, len(e)))
    return rng.poisson(mu * rng.gamma(shape=k, scale=1.0 / k, size=mu.shape))


# --------------------------------------------------------------------------- #
# Estimateurs
# --------------------------------------------------------------------------- #
def poisson_rate_mle(y: np.ndarray, e: np.ndarray, axis: int = -1) -> np.ndarray:
    """MLE de λ : Σy / Σe (Σy est exhaustive). Vectorisé sur ``axis``."""
    return np.sum(y, axis=axis) / np.sum(np.broadcast_to(e, np.shape(y)), axis=axis)


def poisson_fisher_info(lam: float, e: np.ndarray) -> float:
    """Information de Fisher I(λ) = Σe / λ ; borne de Cramér-Rao = λ / Σe."""
    return float(np.sum(e) / lam)


def nb_moments(y: np.ndarray, e: np.ndarray) -> tuple[float, float]:
    """Estimateurs des moments (λ, k) pour NB2 avec exposition.

    λ̂ = Σy/Σe ; E[(Y-μ)² - Y] = μ²/k  =>  1/k̂ = Σ[(y-μ̂)² - y] / Σμ̂².
    Renvoie k = inf si pas de surdispersion estimée."""
    y, e = np.asarray(y, float), np.asarray(e, float)
    lam = y.sum() / e.sum()
    mu = lam * e
    inv_k = np.sum((y - mu) ** 2 - y) / np.sum(mu ** 2)
    return lam, (1.0 / inv_k if inv_k > 0 else np.inf)


def nb_loglik(lam: float, k: float, y: np.ndarray, e: np.ndarray) -> float:
    mu = lam * e
    return float(np.sum(
        special.gammaln(y + k) - special.gammaln(k) - special.gammaln(y + 1)
        + k * np.log(k / (k + mu)) + y * np.log(mu / (k + mu))
    ))


def nb_mle(y: np.ndarray, e: np.ndarray) -> dict:
    """MLE de (λ, k) pour NB2 avec exposition (paramétrage log pour l'optimiseur).

    λ̂ = Σy/Σe exactement (équation de score en λ), donc seule k est optimisée."""
    y, e = np.asarray(y, float), np.asarray(e, float)
    lam = y.sum() / e.sum()
    res = optimize.minimize_scalar(lambda lk: -nb_loglik(lam, np.exp(lk), y, e),
                                   bounds=(-8, 12), method="bounded")
    k = float(np.exp(res.x))
    return {"lam": lam, "k": k, "loglik": -res.fun, "converged": res.success}


def poisson_loglik(lam: float, y: np.ndarray, e: np.ndarray) -> float:
    mu = lam * np.asarray(e, float)
    return float(np.sum(y * np.log(mu) - mu - special.gammaln(np.asarray(y) + 1)))


# --------------------------------------------------------------------------- #
# Tests et intervalles
# --------------------------------------------------------------------------- #
def lrt_overdispersion(y: np.ndarray, e: np.ndarray) -> dict:
    """LRT H0 : Poisson (1/k = 0) vs NB2. Le paramètre est au bord sous H0 :
    loi limite ½δ₀ + ½χ²₁, d'où p = ½ P(χ²₁ > LR)."""
    lam = np.sum(y) / np.sum(e)
    ll0 = poisson_loglik(lam, y, e)
    nb = nb_mle(y, e)
    lr = max(0.0, 2 * (nb["loglik"] - ll0))
    return {"LR": lr, "p_value": 0.5 * stats.chi2.sf(lr, 1) if lr > 0 else 1.0, "k": nb["k"]}


def rate_ci(y_sum: float, e_sum: float, alpha: float = 0.05, method: str = "garwood") -> tuple[float, float]:
    """IC pour un taux de Poisson λ = Y/E : ``wald``, ``lr`` (profil) ou ``garwood`` (exact)."""
    z = stats.norm.ppf(1 - alpha / 2)
    lam = y_sum / e_sum
    if method == "wald":
        se = np.sqrt(y_sum) / e_sum
        return max(0.0, lam - z * se), lam + z * se
    if method == "garwood":
        lo = 0.0 if y_sum == 0 else stats.chi2.ppf(alpha / 2, 2 * y_sum) / (2 * e_sum)
        hi = stats.chi2.ppf(1 - alpha / 2, 2 * y_sum + 2) / (2 * e_sum)
        return lo, hi
    if method == "lr":
        crit = stats.chi2.ppf(1 - alpha, 1)

        def dev(l):  # 2[ℓ(λ̂) − ℓ(λ)]
            t = y_sum * np.log(lam / l) if y_sum > 0 else 0.0
            return 2 * (t - (lam - l) * e_sum) - crit

        lo = 0.0 if y_sum == 0 else optimize.brentq(dev, 1e-12 * max(lam, 1e-12), lam)
        hi = optimize.brentq(dev, max(lam, 1e-12) * (1 + 1e-9), (lam + 10 * (y_sum + 1) / e_sum) * 10)
        return lo, hi
    raise ValueError(method)


def mc_se_proportion(p: float, R: int) -> float:
    """Erreur Monte Carlo d'une proportion estimée : √(p(1−p)/R)."""
    return float(np.sqrt(p * (1 - p) / R))


def coverage(lower: np.ndarray, upper: np.ndarray, truth: float) -> dict:
    hit = (np.asarray(lower) <= truth) & (truth <= np.asarray(upper))
    p = float(hit.mean())
    return {"coverage": p, "mc_se": mc_se_proportion(p, hit.size)}


# --------------------------------------------------------------------------- #
# Étude MC générique d'un estimateur
# --------------------------------------------------------------------------- #
def mc_estimator_study(simulate: Callable[[int, int, np.random.Generator], np.ndarray],
                       estimator: Callable[[np.ndarray], np.ndarray],
                       truth: float, ns: list[int], R: int, seed: int) -> pd.DataFrame:
    """Biais, variance, MSE (et erreurs MC) d'un estimateur pour chaque n.

    ``simulate(n, R, rng)`` renvoie une matrice R × n ; ``estimator`` la réduit
    en un vecteur de R estimations (vectorisé sur les lignes)."""
    rows = []
    for n in ns:
        rng = np.random.default_rng([seed, n])
        t0 = time.perf_counter()
        est = np.asarray(estimator(simulate(n, R, rng)), float)
        est = est[np.isfinite(est)]
        err = est - truth
        rows.append({
            "n": n, "R_eff": est.size, "mean": est.mean(), "bias": err.mean(),
            "bias_mc_se": err.std(ddof=1) / np.sqrt(est.size),
            "var": est.var(ddof=1), "mse": np.mean(err ** 2),
            "mse_mc_se": np.std(err ** 2, ddof=1) / np.sqrt(est.size),
            "seconds": time.perf_counter() - t0,
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Gamma-Poisson (bayésien par groupe)
# --------------------------------------------------------------------------- #
def gamma_poisson_posterior(y_g: np.ndarray, e_g: np.ndarray, a: float, b: float) -> dict:
    """Prior λ_g ~ Gamma(a, b) (taux b) ; posterior Gamma(a + y_g, b + e_g)."""
    a_post, b_post = a + np.asarray(y_g, float), b + np.asarray(e_g, float)
    return {"a": a_post, "b": b_post, "mean": a_post / b_post,
            "shrinkage": b / b_post}  # poids du prior dans la moyenne a posteriori


def empirical_bayes_gamma(y_g: np.ndarray, e_g: np.ndarray) -> tuple[float, float]:
    """(a, b) par maximum de vraisemblance marginale (Y_g ~ NB(a, b/(b+e_g)))."""
    y_g, e_g = np.asarray(y_g, float), np.asarray(e_g, float)

    def nll(theta):
        a, b = np.exp(theta)
        return -np.sum(special.gammaln(a + y_g) - special.gammaln(a) - special.gammaln(y_g + 1)
                       + a * np.log(b / (b + e_g)) + y_g * np.log(e_g / (b + e_g)))

    m = y_g.sum() / e_g.sum()
    res = optimize.minimize(nll, x0=np.log([1.0, 1.0 / m]), method="Nelder-Mead",
                            options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 5000})
    a, b = np.exp(res.x)
    return float(a), float(b)


# --------------------------------------------------------------------------- #
# Modèle collectif : fréquence × sévérité (étape 11)
# --------------------------------------------------------------------------- #
def simulate_aggregate(freq_sampler: Callable[[int, np.random.Generator], np.ndarray],
                       sev_sampler: Callable[[int, np.random.Generator], np.ndarray],
                       n_periods: int, rng: np.random.Generator) -> np.ndarray:
    """S = Σ_{j=1}^{N} X_j pour ``n_periods`` périodes, vectorisé.

    ``freq_sampler(n, rng)`` -> N (entiers, taille n) ;
    ``sev_sampler(m, rng)`` -> m montants i.i.d."""
    N = np.asarray(freq_sampler(n_periods, rng), dtype=np.int64)
    X = sev_sampler(int(N.sum()), rng)
    idx = np.repeat(np.arange(n_periods), N)
    return np.bincount(idx, weights=X, minlength=n_periods)


def var_tvar(S: np.ndarray, q: float = 0.995) -> dict:
    """VaR_q (quantile empirique) et TVaR_q = E[S | S ≥ VaR_q]."""
    S = np.asarray(S, float)
    v = float(np.quantile(S, q))
    return {"mean": float(S.mean()), "VaR": v, "TVaR": float(S[S >= v].mean())}

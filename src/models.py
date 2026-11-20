"""Outils de modélisation partagés (Stat et ML).

* Stat : déviance Poisson, GLM Poisson/NB avec offset log(e), Lorenz/Gini,
  EM « à la main » pour un mélange de log-normales (sévérités).
* ML : split temporel figé, préprocesseur sans fuite (ColumnTransformer),
  baseline et métriques adaptées au déséquilibre.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

SEED = 2024
TEST_SEASONS = (2023, 2024)  # split temporel figé : test = 2 dernières saisons


# --------------------------------------------------------------------------- #
# Stat
# --------------------------------------------------------------------------- #
def poisson_deviance(y: np.ndarray, mu: np.ndarray) -> float:
    """Déviance Poisson moyenne 2·mean[y log(y/μ) − (y − μ)] (perte de l'ERM)."""
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    t = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0.0)
    return float(2 * np.mean(t - (y - mu)))


def fit_count_glm(df: pd.DataFrame, formula: str, exposure: str = "snaps",
                  family: str = "poisson", cov_type: str = "nonrobust"):
    """GLM de comptage avec offset log(exposition), via statsmodels.

    ``family`` : ``poisson``, ``nb`` (NB2, α estimé par MLE) ou ``quasi``
    (Poisson avec échelle de Pearson). ``cov_type="HC0"`` pour le sandwich."""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    offset = np.log(df[exposure].astype(float))
    if family == "nb":
        return smf.negativebinomial(formula, df, offset=offset).fit(disp=0, maxiter=200)
    fam = sm.families.Poisson()
    if family == "quasi":
        return smf.glm(formula, df, family=fam, offset=offset).fit(scale="X2")
    return smf.glm(formula, df, family=fam, offset=offset).fit(cov_type=cov_type)


def lorenz_gini(y: np.ndarray, pred_rate: np.ndarray, exposure: np.ndarray | None = None):
    """Courbe de Lorenz ordonnée par risque prédit croissant et indice de Gini.

    Renvoie (part cumulée d'exposition, part cumulée des sinistres, gini)."""
    y = np.asarray(y, float)
    e = np.ones_like(y) if exposure is None else np.asarray(exposure, float)
    o = np.argsort(pred_rate, kind="mergesort")
    x = np.concatenate([[0], np.cumsum(e[o]) / e.sum()])
    l = np.concatenate([[0], np.cumsum(y[o]) / y.sum()])
    trapz = getattr(np, "trapezoid", None) or np.trapz  # numpy < 2.0 (Colab ancien)
    gini = 1 - 2 * trapz(l, x)
    return x, l, float(gini)


def em_lognormal_mixture(x: np.ndarray, K: int, n_iter: int = 500, tol: float = 1e-8,
                         seed: int = SEED) -> dict:
    """EM à la main pour un mélange de K log-normales (= gaussiennes sur log x).

    Renvoie poids, μ, σ (sur l'échelle log), log-vraisemblance (échelle x),
    BIC et historique de la log-vraisemblance (doit être croissant)."""
    z = np.log(np.asarray(x, float))
    n = z.size
    rng = np.random.default_rng(seed)
    mu = np.sort(rng.choice(z, K, replace=False)) + rng.normal(0, 1e-3, K)
    sd = np.full(K, z.std())
    w = np.full(K, 1.0 / K)
    hist = []
    for _ in range(n_iter):
        logp = np.log(w) + stats.norm.logpdf(z[:, None], mu, sd)        # E
        m = logp.max(axis=1, keepdims=True)
        ll = float(np.sum(m.ravel() + np.log(np.exp(logp - m).sum(axis=1))))
        r = np.exp(logp - m)
        r /= r.sum(axis=1, keepdims=True)
        nk = r.sum(axis=0)                                               # M
        w = nk / n
        mu = (r * z[:, None]).sum(axis=0) / nk
        sd = np.sqrt((r * (z[:, None] - mu) ** 2).sum(axis=0) / nk)
        sd = np.maximum(sd, 1e-3)
        hist.append(ll - z.sum())  # jacobien : densité de x = densité de z / x
        if len(hist) > 1 and abs(hist[-1] - hist[-2]) < tol * abs(hist[-2]):
            break
    n_par = 3 * K - 1
    return {"w": w, "mu": mu, "sigma": sd, "loglik": hist[-1],
            "bic": -2 * hist[-1] + n_par * np.log(n), "history": np.array(hist)}


# --------------------------------------------------------------------------- #
# ML
# --------------------------------------------------------------------------- #
def temporal_split(df: pd.DataFrame, test_seasons=TEST_SEASONS):
    """Split figé : train = saisons < test, test = ``test_seasons``."""
    test = df["season"].isin(test_seasons)
    return df[~test].copy(), df[test].copy()


def make_preprocessor(num_cols: list[str], cat_cols: list[str]):
    """ColumnTransformer sans fuite (à mettre DANS un Pipeline).

    Numériques : imputation médiane + indicateur de NaN + standardisation.
    Catégorielles : imputation « missing » + one-hot (modalités inconnues ignorées)."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    num = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
    cat = make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"),
                        OneHotEncoder(handle_unknown="ignore", min_frequency=20))
    return ColumnTransformer([("num", num, num_cols), ("cat", cat, cat_cols)])


def prepare_ml_frame(ml: pd.DataFrame, num_cols: list[str], cat_cols: list[str], target: str):
    """X (catégorielles en str), y, groupes ; lignes à cible connue uniquement."""
    d = ml[ml[target].notna()]
    X = d[num_cols + cat_cols].copy()
    for c in cat_cols:
        X[c] = X[c].astype("string").fillna("missing").astype(str)
    for c in num_cols:
        X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
    return X, d[target].astype(int).to_numpy(), d


def classification_report_imbalanced(y_true, proba, threshold: float = 0.5) -> dict:
    from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                                 precision_score, recall_score, roc_auc_score)
    pred = (np.asarray(proba) >= threshold).astype(int)
    return {
        "pr_auc": average_precision_score(y_true, proba),
        "pr_auc_baseline": float(np.mean(y_true)),
        "roc_auc": roc_auc_score(y_true, proba),
        "brier": brier_score_loss(y_true, proba),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
    }

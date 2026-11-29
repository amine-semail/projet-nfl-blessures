# NFL Player Injury Risk — Statistics & Machine Learning

Two university projects (EDC Paris Business School, MSc Data Science & Business Intelligence, team of 2) built on the same data, answering the same business problem from two angles.

| Project | Question | Approach |
|---|---|---|
| **Statistics & Monte Carlo** | How many injury episodes should we expect per NFL player next season, given snaps played, age and position? How many games missed does that mean for a team, and how uncertain is the forecast? | Count models (Poisson, negative binomial, GLM with exposure offset, empirical Bayes) and Monte Carlo simulation |
| **Machine Learning** | Can we predict, before kick-off, whether a player will get injured in this game, from his recent workload, game context and profile? | Leak-free scikit-learn pipeline, 4+ model families, PR-AUC, SHAP |

> **Status: in progress.** Data pipeline, data sheet and exploratory analysis are done; modelling is under way.

## Data

Official NFL data from [nflverse](https://github.com/nflverse/nflverse-data), regular seasons 2013–2024:

- weekly official injury reports (status, body part, practice participation)
- snap counts per player and game (Pro Football Reference)
- weekly rosters, including reserve lists (IR, PUP, NFI)
- player profiles (age, height, weight, draft) and schedules (surface, roof, weather, rest days)

Raw data is not versioned: `src/data.py` downloads it. Attribution: nflverse, NFL, Pro Football Reference.

## Analysis tables

| Table | Unit | Rows |
|---|---|---|
| `pg` | player × game played | 284,908 |
| `episodes` | injury episode (games missed) | 10,691 |
| `ps` | player × season (Statistics project) | 24,887 |
| `ml` | player × game, pre-game features (ML project) | 267,570 |

An **injury episode** is a run of consecutive team games a player misses through injury (listed Out or on a reserve list, and did not play). Non-medical absences (illness, personal reasons, COVID lists) are excluded.

## First findings

- Baseline rate: **0.72 injury episodes per 1,000 snaps**.
- 73% of player-seasons have no injury episode, and counts are strongly **overdispersed** (Pearson χ²/df ≈ 4): a negative binomial model fits better than a plain Poisson.
- For the ML target, only **2.6%** of player-games are positive. The project handles this heavy imbalance with PR-AUC (baseline 0.026), class weighting and cross-validation grouped by player to avoid leakage.

## Methods

**Statistics:** maximum likelihood (by hand and with scipy), Monte Carlo studies of estimator bias, variance and confidence-interval coverage, likelihood-ratio tests, empirical Bayes shrinkage by franchise, Poisson GLM with an exposure offset, regularised GLMs, model comparison (GLM, trees, gradient boosting), and a 100,000-season simulation of total games missed (mean, 99.5% quantile, TVaR).

**Machine Learning:** missing-value mechanisms and outliers, `Pipeline` + `ColumnTransformer` without leakage, logistic regression, SVM, kNN, random forest and LightGBM, nested cross-validation for hyperparameters, class-imbalance handling, SHAP explanations and fairness checks by position and age. Final evaluation on a frozen temporal test set (2023–2024 seasons).

## Repository structure

```
src/
  data.py         # nflverse download + load_data()
  features.py     # injury episodes, player × season and player × game tables
  simulation.py   # Monte Carlo and inference functions (tested)
  models.py       # GLM with offset, deviance, Lorenz/Gini, EM log-normal mixture, ML preprocessing
tests/            # pytest
notebooks/
  stat/01_data_sheet_poisson.ipynb
  ml/01_eda.ipynb
```

## How to run

```bash
pip install -r requirements.txt
python -m src.data       # downloads ~40 files into data/raw/ (cached)
python -m src.features   # builds the tables and prints data checks
python -m pytest -q tests
```

Notebooks run from their own folder and rebuild the tables in about 15 seconds. On Google Colab: *File → Open notebook → GitHub*, paste this repository's URL, then *Runtime → Run all*.

```python
from src.data import load_data
from src.features import build_tables

t = build_tables(load_data())
ps = t["ps"]              # player × season: injury count, snaps (exposure), covariates
episodes = t["episodes"]  # one row per injury episode: games_missed, censored
ml = t["ml"]              # player × game: pre-game features + target `injured`
```

## Author

[Amine Semail](https://www.linkedin.com/in/amine-semail96461265/), with a project partner — EDC Paris Business School.

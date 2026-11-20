# Projet : Risque de blessure des joueurs NFL

Deux projets universitaires en binôme (EDC Paris), **même dataset, même sujet, deux angles** :
1. **Stat / Inférence & Monte Carlo** — modélisation de comptages (Poisson, NB, GLM, bayésien, MC).
2. **Machine Learning** — classification supervisée (pipeline sklearn, ≥ 4 familles de modèles).

Langage : Python (numpy, scipy, pandas, statsmodels, scikit-learn, lightgbm, shap ; PyMC optionnel).

---

## Données

- **Source** : nflverse — releases GitHub de https://github.com/nflverse/nflverse-data
  - `injuries/injuries_{y}.csv` : rapports de blessure officiels hebdomadaires (statut Out/Doubtful/Questionable, localisation, participation à l'entraînement)
  - `snap_counts/snap_counts_{y}.csv` : snaps joués par joueur × match (Pro Football Reference)
  - `weekly_rosters/roster_weekly_{y}.csv` : effectifs hebdomadaires (statut `RES` = réserve : IR, PUP, NFI…)
  - `players/players.csv` : ids croisés (`gsis_id` ↔ `pfr_id`, 99,9 % de correspondance), naissance, taille (pouces), poids (livres), draft
  - `schedules/games.csv` : calendrier, surface, toit, température, vent, jours de repos
- **Fenêtre** : saisons régulières **2013–2024** (le fichier de snaps 2012 publié est vide ; import des blessures 2025 signalé cassé).
- **Attribution** : nflverse, NFL, Pro Football Reference. Licence des données à vérifier et citer dans les rapports.
- **Ne jamais committer les données brutes** : `src/data.py` les télécharge dans `data/raw/` (gitignoré).

### Définitions (implémentées dans `src/features.py`)
- **Indisponible pour blessure** (joueur × match de son équipe) : `Out` sur le rapport (hors motifs non médicaux : illness, personal, COVID, rest…) **ou** statut `RES` (hors codes `R59`/`R62` = listes COVID 2020-21), **et** le joueur n'a pas joué ce match (l'effectif est un instantané : ~7 % des `RES` sont contredits par les snaps).
- **Épisode** : matchs consécutifs de l'équipe (bye sauté) où le joueur est indisponible. `games_missed` = longueur. `censored` = court jusqu'à la fin de saison (censure à droite, ~35 % des épisodes).
- **Épisode en saison** (`in_season`) : le joueur a joué ≥ 1 snap avant dans la saison. Seuls ceux-là entrent dans Y (un joueur qui démarre sur l'IR s'est blessé hors exposition).
- `Questionable`/`Doubtful` ne sont **pas** des blessures : ce sont des features pré-match.
- Limites : `RES` n'est pas 100 % médical ; codes détaillés seulement depuis ~2016 ; 26 % des épisodes en saison commencent directement sur l'IR sans localisation (`Unknown (Reserve)`).

---

## Tables d'analyse (`build_tables(load_data())`)

| Table | Unité | Taille |
|---|---|---|
| `tg` | équipe × match (`game_idx` = n° de match, surface, repos…) | 6 270 |
| `pg` | joueur × match joué (snaps) | 284 908 |
| `episodes` | épisode de blessure (montant `games_missed`) | 10 691 (8 020 en saison) |
| `ps` | joueur × saison (projet Stat, cible ML saisonnière) | 24 887 |
| `ml` | joueur × match joué, features pré-match (projet ML) | 267 570 avec cible |

### Projet Stat (`ps`)
| Rôle | Variable |
|---|---|
| Y_i (comptage) | `y` = nb d'épisodes en saison (moyenne 0,32 ; 73 % de zéros) |
| e_i (exposition) | `snaps` (offense + défense + équipes spéciales) ; fallback `games_played` |
| Continues | `age`, `height`, `weight`, `bmi`, `experience`, `draft_pick`, `snaps_per_game`, `share_turf` |
| Catégorielles | `pos_group` (9 : QB, RB, WR, TE, OL, DL, LB, DB, ST), `undrafted`, surface dominante |
| Groupe (≥ 10 niveaux) | `franchise` (32, déménagements fusionnés) ; alternative `position` |
| Montant par événement | `episodes.games_missed` (discret 1–17, censuré à droite en fin de saison) |

Constats de l'étape 1 : λ̂ = 0,722 épisode / 1000 snaps ; Pearson/ddl ≈ 4, k̂_NB ≈ 1 → surdispersion forte.

### Projet ML (`ml`)
- **Cible** `injured` : un épisode en saison commence au match suivant de l'équipe (blessure au match t). Positifs **2,6 %** → fort déséquilibre. NaN au dernier match de la saison.
- **Features** (`ML_FEATURES_NUM`, `ML_FEATURES_CAT`) : uniquement de l'info **avant le coup d'envoi** : snaps des matchs t−1 et t−3…t−1, cumul saison, saison précédente, historique de blessures, retour de blessure, statut du rapport et de l'entraînement de la semaine, surface, repos (semaine courte), toit, météo, profil.
- **Fuite à éviter** : jamais les snaps du match t (un blessé sort tôt) ; `GroupKFold` sur `gsis_id` ; test temporel figé = saisons **2023–2024** (`src.models.temporal_split`, `SEED = 2024`).
- Cible alternative : `ps.injured_next` (blessé la saison suivante, 30 % de positifs, NaN si le joueur quitte la ligue → biais de survie).

---

## Projet 1 — Stat / Monte Carlo

**Question** : *How many injury episodes should we expect per NFL player next season, given snaps played, age and position? How many games missed does this represent for a team / the league, and how uncertain is that forecast?*

Exigences : ≥ 5 000 lignes, ≥ 6 covariables (2 continues, 2 catégorielles), groupe ≥ 10 niveaux, montants par événement.

12 étapes :
1. Chargement, descriptifs, taux bruts Σy/Σe par modalité ; Y_i ~ Poisson(λ e_i), statistique exhaustive. **(fait : `notebooks/stat/01`)**
2. MLE (à la main + scipy.optimize), moments, binomiale négative (moments + MLE).
3. MC#1 : biais/variance/MSE du MLE pour n ∈ {200, 1000, 5000, N}, R = 5000, borne de Cramér-Rao, QQ-plots ; idem dispersion NB.
4. LRT équidispersion (mélange ½δ₀ + ½χ²₁), IC Wald/LR/Garwood, Bonferroni/BH par franchise ; MC#2 : bootstrap paramétrique, couverture, FWER/FDR/puissance.
5. Gamma-Poisson par franchise (prior expert + empirical Bayes), shrinkage ; MC : couverture, effet Stein, prédictive a posteriori.
6. Déviance Poisson = ERM, split 70/30, oracle (GBM Poisson), décomposition de l'excès de risque.
7. MC#3 biais-variance (polynômes/splines en âge, R = 500).
8. Ridge/Lasso Poisson, MAP gaussien/laplacien, choix par CV/AIC/BIC ; MC#4 support recovery (R = 300).
9. GLM Poisson avec offset log(snaps), tests Wald/LR, diagnostics, quasi-Poisson/sandwich/NB GLM ; MC#5 couverture sous surdispersion.
10. GLM vs GLM régularisé vs arbre vs GBM Poisson vs kNN ; Lorenz/Gini, learning curves ; MC#6 CV répétée R = 50 + bootstrap apparié.
11. Matchs manqués : EM à la main pour mélange de log-normales (`src.models.em_lognormal_mixture`), GaussianMixture, BIC. Sévérité discrète → la traiter comme durée continue latente (`games_missed − U(0,1)`), et discuter la censure (épisodes `censored`). MC#7 : 100 000 saisons, S = matchs manqués totaux (`src.simulation.simulate_aggregate`), moyenne, quantile 99,5 %, TVaR, incertitude paramétrique.
12. Synthèse.

Protocole MC commun : monde de référence écrit, `np.random.default_rng(seed)` par expérience, R ≥ 1000, erreur MC rapportée (√(p̂(1−p̂)/R)), code vectorisé (R × n), temps d'exécution.

Jalons : data sheet (sem. 1-2), M1 étapes 1–5 (sem. 3), M2 étapes 6–9 (sem. 5), final (sem. 8, rapport ≤ 20 p.).

---

## Projet 2 — Machine Learning

**Question** : *Can we predict, before kick-off, whether a player will suffer an injury in this game, from his recent workload, game context and profile, to help coaching staffs manage playing time?*

Exigences : ≥ 2 000 obs, ≥ 8 features dont ≥ 1 catégorielle, vraies difficultés — ici : NaN (`draft_pick` MNAR = non drafté, `temp`/`wind` MAR = stades couverts), outliers (charges extrêmes), déséquilibre (2,6 %).

Jalons :
1. EDA, ≥ 2 tests stat (χ² poste × blessure, Mann-Whitney/KS sur la charge), split figé temporel. **(fait : `notebooks/ml/01`)**
2. Mécanisme des NaN, outliers, encodage, Pipeline + ColumnTransformer **sans fuite** (`src.models.make_preprocessor`), sélection de features.
3. Baseline naïve, régression logistique/LDA/NB, SVM (sous-échantillonner : 220 k lignes), kNN, section mathématique.
4. Arbre élagué (ccp_alpha), Random Forest (OOB, MDI vs permutation), boosting (LightGBM), (bonus stacking OOF).
5. Métrique principale PR-AUC (baseline = 0,026) / rappel, justifiée par le coût métier (manquer une blessure ≫ fausse alerte), `GroupKFold` par joueur, nested CV, recherche d'hyperparamètres ≥ 2 modèles, déséquilibre (class_weight, seuil, matrice de coûts).
6. Analyse complémentaire (PCA/clustering de profils de charge, anomalies).
7. SHAP, équité (par poste, par âge, drafté vs non drafté), évaluation finale sur test **une seule fois**, esquisse de déploiement (score hebdomadaire par joueur).

---

## Structure du dépôt

```
CLAUDE.md
README.md               # comment tout relancer
requirements.txt
src/
  data.py               # téléchargement nflverse + load_data()
  features.py           # épisodes, joueur×saison, joueur×match ML
  simulation.py         # fonctions Monte Carlo et inférence (testées)
  models.py             # GLM/offset, déviance, Lorenz/Gini, EM log-normales, split, préprocesseur ML
tests/                  # pytest : features (mini-saison synthétique), simulation, models
notebooks/
  stat/01_data_sheet_poisson.ipynb
  ml/01_eda.ipynb
data/                   # gitignoré
```

Règles : seeds fixées, chemins relatifs, code vectorisé, fonctions de simulation testées (pytest), README qui relance tout.

## Prochaine étape
Stat : étapes 2–3 (MLE NB à la main, MC#1). ML : jalon 2 (NaN, outliers, Pipeline sans fuite).

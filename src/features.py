"""Construction des tables d'analyse NFL.

Pipeline (``build_tables`` enchaîne tout)
-----------------------------------------
    raw (src.data.load_data)
      -> team_games()          1 ligne = équipe × match : n° de match, surface, toit, repos
      -> player_games()        1 ligne = joueur × match joué : snaps (exposition)
      -> unavailable_weeks()   semaines où le joueur est indisponible pour blessure
      -> injury_episodes()     épisodes = matchs manqués consécutifs ; montant = nb de matchs manqués
      -> build_player_season() Y_i, e_i, covariables, montants      (projet Stat)
      -> build_player_game_ml()features pré-match + cible           (projet ML)

Définitions (à reprendre dans les rapports)
-------------------------------------------
* **Indisponible pour blessure** (joueur × match de son équipe) si :
  - statut ``Out`` sur le rapport officiel de la semaine, hors motifs non
    médicaux (``Not injury related``, ``Illness``, ``Personal``, COVID…) ; OU
  - statut ``RES`` (réserve : IR, PUP, NFI…) dans l'effectif hebdomadaire,
    hors codes ``R59``/``R62`` (listes COVID, n'existent qu'en 2020-2021).
  Les ``Questionable``/``Doubtful`` ne sont PAS des indisponibilités (ce sont
  des features pré-match pour le ML).
* **Épisode** : suite de matchs *de l'équipe* consécutifs (la semaine de bye
  est sautée) où le joueur est indisponible. ``games_missed`` = longueur.
  ``censored`` = l'épisode court jusqu'au dernier match de la saison (durée
  réelle inconnue, censure à droite).
* **Épisode en saison** (``in_season``) : le joueur a joué ≥ 1 snap plus tôt
  dans la saison. Seuls ceux-là comptent dans Y_i : un joueur qui commence la
  saison sur l'IR s'est blessé hors de la période d'exposition.
* **Exposition** e_i = snaps joués (attaque + défense + équipes spéciales).
* Le statut ``RES`` couvre surtout des blessures, mais pas uniquement
  (suspension, etc.) ; les codes ne sont détaillés qu'à partir de ~2016.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import FRANCHISE

# --------------------------------------------------------------------------- #
# Constantes
# --------------------------------------------------------------------------- #
NON_INJURY = r"not injury|illness|personal|covid|rest|suspen|discipline|travel|team decision|birth"
NON_INJURY_RES_CODES = {"R59", "R62"}

POSITION_GROUP = {
    "QB": "QB",
    "RB": "RB", "HB": "RB", "FB": "RB",
    "WR": "WR",
    "TE": "TE",
    "T": "OL", "G": "OL", "C": "OL", "OL": "OL", "OT": "OL", "OG": "OL",
    "DE": "DL", "DT": "DL", "NT": "DL", "DL": "DL",
    "LB": "LB", "OLB": "LB", "ILB": "LB", "MLB": "LB",
    "CB": "DB", "S": "DB", "FS": "DB", "SS": "DB", "DB": "DB",
    "K": "ST", "P": "ST", "LS": "ST",
}

ARTIFICIAL = {"fieldturf", "astroturf", "sportturf", "matrixturf", "astroplay", "a_turf"}


def position_group(pos: pd.Series) -> pd.Series:
    """Regroupe les postes PFR (dont « C/G », « DE/L »…) en 9 groupes."""
    first = pos.astype("string").str.split("/").str[0].str.strip()
    return first.map(POSITION_GROUP)


# --------------------------------------------------------------------------- #
# 1. Équipe × match
# --------------------------------------------------------------------------- #
def team_games(games: pd.DataFrame) -> pd.DataFrame:
    """Format long : 2 lignes par match (une par équipe), avec ``game_idx``
    = n° du match de l'équipe dans la saison (1..17/18, la semaine de bye
    n'a pas de numéro)."""
    g = games.copy()
    g["turf"] = g["surface"].isin(ARTIFICIAL).astype(float).where(g["surface"].notna())
    g["indoor"] = g["roof"].isin(["dome", "closed"]).astype(float)
    common = ["game_id", "season", "week", "gameday", "weekday", "div_game", "roof",
              "surface", "turf", "indoor", "temp", "wind"]
    home = g[common].assign(team=g["home_team"], opponent=g["away_team"], home=1.0,
                            rest_days=g["home_rest"])
    away = g[common].assign(team=g["away_team"], opponent=g["home_team"], home=0.0,
                            rest_days=g["away_rest"])
    away.loc[g["location"].eq("Neutral").to_numpy(), "home"] = 0.5
    home.loc[g["location"].eq("Neutral").to_numpy(), "home"] = 0.5
    tg = pd.concat([home, away], ignore_index=True).sort_values(["season", "team", "week"])
    tg["game_idx"] = tg.groupby(["season", "team"]).cumcount() + 1
    tg["n_team_games"] = tg.groupby(["season", "team"])["game_idx"].transform("max")
    tg["short_week"] = (tg["rest_days"] <= 5).astype(float)
    # Températures manquantes = stades couverts (toit fermé) -> NaN informatif
    return tg.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 2. Joueur × match joué (exposition)
# --------------------------------------------------------------------------- #
def player_games(snaps: pd.DataFrame, players: pd.DataFrame, tg: pd.DataFrame) -> pd.DataFrame:
    """Snaps par joueur × match, avec ``gsis_id`` (via ``players.pfr_id``) et
    le contexte du match. Ne garde que les lignes avec ≥ 1 snap."""
    ids = players[["pfr_id", "gsis_id"]].dropna().drop_duplicates("pfr_id")
    s = snaps.merge(ids, left_on="pfr_player_id", right_on="pfr_id", how="inner")
    s["snaps_off"] = s["offense_snaps"].fillna(0)
    s["snaps_def"] = s["defense_snaps"].fillna(0)
    s["snaps_st"] = s["st_snaps"].fillna(0)
    s["snaps"] = s["snaps_off"] + s["snaps_def"] + s["snaps_st"]
    s["snap_share"] = s[["offense_pct", "defense_pct"]].max(axis=1)
    s = s[s["snaps"] > 0]
    s = s.drop_duplicates(["gsis_id", "game_id"])
    s["pos_group"] = position_group(s["position"])
    cols = ["gsis_id", "game_id", "team", "position", "pos_group", "snaps", "snaps_off",
            "snaps_def", "snaps_st", "snap_share"]
    pg = s[cols].merge(tg, on=["game_id", "team"], how="inner")
    return pg.sort_values(["gsis_id", "season", "game_idx"]).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 3. Indisponibilités pour blessure
# --------------------------------------------------------------------------- #
def unavailable_weeks(injuries: pd.DataFrame, rosters: pd.DataFrame, tg: pd.DataFrame,
                      pg: pd.DataFrame | None = None) -> pd.DataFrame:
    """Une ligne par (joueur, saison, match de son équipe) où il est indisponible
    pour blessure. Colonnes ``on_report_out``, ``on_reserve``, ``injury``.

    Si ``pg`` est fourni, on retire les semaines où le joueur a en fait joué
    (l'effectif hebdomadaire est un instantané pris avant les réactivations :
    ~7 % des lignes RES sont contredites par les snaps)."""
    inj = injuries.copy()
    reason = inj["report_primary_injury"].fillna("").str.lower()
    out = inj[inj["report_status"].eq("Out") & ~reason.str.contains(NON_INJURY, regex=True)]
    out = out[["gsis_id", "season", "week", "team", "report_primary_injury"]].rename(
        columns={"report_primary_injury": "injury"})
    out["on_report_out"] = True

    r = rosters[rosters["status"].eq("RES")
                & ~rosters["status_description_abbr"].isin(NON_INJURY_RES_CODES)]
    res = r[["gsis_id", "season", "week", "team"]].assign(on_reserve=True)

    u = out.merge(res, on=["gsis_id", "season", "week", "team"], how="outer")
    u = u.dropna(subset=["gsis_id"])
    u["on_report_out"] = u["on_report_out"].fillna(False).astype(bool)
    u["on_reserve"] = u["on_reserve"].fillna(False).astype(bool)
    # Ne garder que les semaines où l'équipe joue (le bye disparaît)
    u = u.merge(tg[["season", "team", "week", "game_idx", "n_team_games"]],
                on=["season", "team", "week"], how="inner")
    u = (u.sort_values(["gsis_id", "season", "game_idx", "injury"])
           .drop_duplicates(["gsis_id", "season", "game_idx"]))
    if pg is not None:
        played = pg[["gsis_id", "season", "game_idx"]].assign(_played=True)
        u = u.merge(played, on=["gsis_id", "season", "game_idx"], how="left")
        u = u[u["_played"].isna()].drop(columns="_played")
    return u.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 4. Épisodes de blessure (événements + montants)
# --------------------------------------------------------------------------- #
def injury_episodes(unavail: pd.DataFrame, pg: pd.DataFrame) -> pd.DataFrame:
    """Regroupe les indisponibilités en épisodes (matchs consécutifs de l'équipe).

    Colonnes : ``start_idx``, ``end_idx``, ``games_missed``, ``injury``
    (1re localisation renseignée), ``started_on_reserve``, ``censored``,
    ``in_season`` (a joué avant dans la saison), ``last_played_idx``.
    """
    u = unavail.sort_values(["gsis_id", "season", "game_idx"]).copy()
    grp = u.groupby(["gsis_id", "season"])
    u["new"] = grp["game_idx"].diff().ne(1)
    u["episode"] = u.groupby(["gsis_id", "season"])["new"].cumsum()
    ep = u.groupby(["gsis_id", "season", "episode"], sort=True).agg(
        team=("team", "first"),
        start_idx=("game_idx", "min"),
        end_idx=("game_idx", "max"),
        games_missed=("game_idx", "size"),
        injury=("injury", "first"),
        started_on_reserve=("on_reserve", "first"),
        any_reserve=("on_reserve", "max"),
        n_team_games=("n_team_games", "first"),
    ).reset_index()
    ep["censored"] = ep["end_idx"] >= ep["n_team_games"]

    # Dernier match joué avant l'épisode (même saison)
    first_play = pg.groupby(["gsis_id", "season"])["game_idx"].min().rename("first_played_idx")
    ep = ep.merge(first_play.reset_index(), on=["gsis_id", "season"], how="left")
    ep["in_season"] = ep["first_played_idx"] < ep["start_idx"]
    played = pg[["gsis_id", "season", "game_idx"]].rename(columns={"game_idx": "last_played_idx"})
    ep = pd.merge_asof(
        ep.assign(_k=ep["start_idx"] - 1).sort_values("_k"),
        played.sort_values("last_played_idx"),
        left_on="_k", right_on="last_played_idx", by=["gsis_id", "season"], direction="backward",
    ).drop(columns="_k")
    ep["injury"] = ep["injury"].fillna("Unknown (reserve)")
    ep["body_part"] = ep["injury"].str.split(r"[,/]").str[0].str.strip().str.title()
    return ep.sort_values(["gsis_id", "season", "start_idx"]).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 5. Joueur × saison (projet Stat + cible ML saisonnière)
# --------------------------------------------------------------------------- #
def _mode(x: pd.Series):
    x = x.dropna()
    return x.mode().iloc[0] if len(x) else pd.NA


def player_profile(players: pd.DataFrame) -> pd.DataFrame:
    p = players[["gsis_id", "display_name", "birth_date", "height", "weight", "draft_round",
                 "draft_pick", "rookie_season", "draft_year"]].drop_duplicates("gsis_id").copy()
    p["undrafted"] = p["draft_pick"].isna()
    p["bmi"] = 703.0 * p["weight"] / p["height"] ** 2  # pouces / livres
    return p


def build_player_season(pg: pd.DataFrame, episodes: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par joueur × saison avec ≥ 1 snap.

    Y_i = ``y`` (épisodes en saison), e_i = ``snaps`` (fallback ``games_played``),
    montants : ``games_missed_total`` (somme des épisodes comptés dans y).
    """
    g = pg.groupby(["gsis_id", "season"], sort=True)
    ps = g.agg(
        team=("team", "last"),
        pos_group=("pos_group", _mode),
        position=("position", _mode),
        snaps=("snaps", "sum"),
        snaps_off=("snaps_off", "sum"),
        snaps_def=("snaps_def", "sum"),
        snaps_st=("snaps_st", "sum"),
        games_played=("game_id", "nunique"),
        mean_snap_share=("snap_share", "mean"),
        n_teams=("team", "nunique"),
        n_team_games=("n_team_games", "first"),
    ).reset_index()

    # Parts de snaps sur gazon artificiel / en intérieur, matchs sur semaine courte
    w = pg.assign(turf_snaps=pg["snaps"] * pg["turf"].fillna(0),
                  indoor_snaps=pg["snaps"] * pg["indoor"])
    ctx = w.groupby(["gsis_id", "season"]).agg(
        turf_snaps=("turf_snaps", "sum"), indoor_snaps=("indoor_snaps", "sum"),
        n_short_weeks=("short_week", "sum")).reset_index()
    ps = ps.merge(ctx, on=["gsis_id", "season"], how="left")
    ps["share_turf"] = ps.pop("turf_snaps") / ps["snaps"]
    ps["share_indoor"] = ps.pop("indoor_snaps") / ps["snaps"]

    e = episodes[episodes["in_season"]]
    agg = e.groupby(["gsis_id", "season"]).agg(
        y=("episode", "size"),
        games_missed_total=("games_missed", "sum"),
        n_censored=("censored", "sum"),
    ).reset_index()
    ps = ps.merge(agg, on=["gsis_id", "season"], how="left")
    for c in ("y", "games_missed_total", "n_censored"):
        ps[c] = ps[c].fillna(0).astype(int)

    ps = ps.merge(player_profile(players), on="gsis_id", how="left")
    ps["age"] = (pd.to_datetime(ps["season"].astype(str) + "-09-01") - ps["birth_date"]).dt.days / 365.25
    ps["experience"] = ps["season"] - ps["rookie_season"]
    ps["franchise"] = ps["team"].replace(FRANCHISE)
    ps["snaps_per_game"] = ps["snaps"] / ps["games_played"]
    ps = ps.drop(columns=["birth_date"])
    return add_next_season_target(ps)


def add_next_season_target(ps: pd.DataFrame) -> pd.DataFrame:
    """``injured_next`` = 1{y(t+1) ≥ 1} si le joueur joue en t+1, sinon NaN
    (sortie de la ligue : biais de survie). Historique : ``y_prev``, ``cum_y``."""
    ps = ps.sort_values(["gsis_id", "season"]).reset_index(drop=True)
    nxt = ps[["gsis_id", "season", "y", "snaps"]].rename(columns={"y": "y_next", "snaps": "snaps_next"})
    nxt["season"] -= 1
    ps = ps.merge(nxt, on=["gsis_id", "season"], how="left")
    ps["injured_next"] = (ps["y_next"] >= 1).astype(float).where(ps["y_next"].notna())
    g = ps.groupby("gsis_id")
    consecutive = g["season"].shift(1).eq(ps["season"] - 1)
    ps["y_prev"] = g["y"].shift(1).where(consecutive, 0).fillna(0)
    ps["cum_y"] = g["y"].cumsum()
    ps["seasons_in_data"] = g.cumcount() + 1
    return ps


# --------------------------------------------------------------------------- #
# 6. Joueur × match (projet ML)
# --------------------------------------------------------------------------- #
def _window_sum(group_key: np.ndarray, t: np.ndarray, values: np.ndarray,
                lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Somme de ``values`` sur les lignes du même groupe avec t ∈ [lo, hi).

    Les lignes doivent être triées par (group_key, t). Vectorisé (searchsorted
    sur une clé composite)."""
    M = int(t.max() + 10 - min(0, lo.min())) * 2
    key = group_key * M + t
    c = np.concatenate([[0.0], np.cumsum(values)])
    a = np.searchsorted(key, group_key * M + lo, side="left")
    b = np.searchsorted(key, group_key * M + hi, side="left")
    return c[b] - c[a]


def build_player_game_ml(pg: pd.DataFrame, episodes: pd.DataFrame, injuries: pd.DataFrame,
                         players: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par joueur × match joué ``t``.

    Cible ``injured`` = un épisode de blessure commence au match suivant de son
    équipe (t+1) : blessure subie pendant le match t ou la semaine qui suit.
    NaN pour le dernier match de la saison (t+1 inobservable).

    Les features n'utilisent QUE de l'information disponible avant le coup
    d'envoi du match t : historique de snaps jusqu'à t−1, contexte du match
    (surface, repos, toit, météo prévue), statut sur le rapport de la semaine t
    (publié avant le match), profil du joueur. Les snaps du match t ne sont
    PAS utilisés (un joueur blessé sort tôt : fuite).
    """
    d = pg.copy()
    pcode = d["gsis_id"].astype("category").cat.codes.to_numpy().astype(np.int64)
    sk = pcode * 10_000 + (d["season"].to_numpy() - 2000)  # clé joueur×saison
    t = d["game_idx"].to_numpy().astype(np.int64)
    snaps = d["snaps"].to_numpy().astype(float)
    one = np.ones(len(d))

    d["snaps_prev1"] = _window_sum(sk, t, snaps, t - 1, t)
    d["snaps_prev3"] = _window_sum(sk, t, snaps, t - 3, t)
    d["games_prev3"] = _window_sum(sk, t, one, t - 3, t)
    d["snaps_season_before"] = _window_sum(sk, t, snaps, np.zeros_like(t), t)
    d["games_season_before"] = _window_sum(sk, t, one, np.zeros_like(t), t)
    d["played_prev_game"] = d["games_prev3"].gt(0) & (_window_sum(sk, t, one, t - 1, t) > 0)

    # Saison précédente (charge cumulée)
    prev = pg.groupby(["gsis_id", "season"])["snaps"].sum().rename("snaps_prev_season").reset_index()
    prev["season"] += 1
    d = d.merge(prev, on=["gsis_id", "season"], how="left")
    d["snaps_prev_season"] = d["snaps_prev_season"].fillna(0)

    # Historique de blessures strictement antérieur au match t
    ep = episodes.copy()
    ep_in = ep[ep["in_season"]]
    tgt = ep_in[["gsis_id", "season", "start_idx"]].assign(injured=1.0)
    tgt["game_idx"] = tgt["start_idx"] - 1
    d = d.merge(tgt[["gsis_id", "season", "game_idx", "injured"]].drop_duplicates(),
                on=["gsis_id", "season", "game_idx"], how="left")
    d["injured"] = d["injured"].fillna(0.0)
    d.loc[d["game_idx"] >= d["n_team_games"], "injured"] = np.nan

    # Nb d'épisodes antérieurs (toutes saisons) : épisodes commençant avant t
    d["_time"] = d["season"] * 100 + d["game_idx"]
    ep["_time"] = ep["season"] * 100 + ep["start_idx"]
    ep["_end"] = ep["season"] * 100 + ep["end_idx"]
    cats = pd.Index(sorted(set(d["gsis_id"]) | set(ep["gsis_id"])))
    dk = pd.Categorical(d["gsis_id"], categories=cats).codes.astype(np.int64)
    ek = pd.Categorical(ep["gsis_id"], categories=cats).codes.astype(np.int64)
    order = np.lexsort((ep["_time"].to_numpy(), ek))
    ekey = ek[order] * 10_000_000 + ep["_time"].to_numpy()[order]
    dkey = dk * 10_000_000 + d["_time"].to_numpy()
    d["prior_episodes"] = (np.searchsorted(ekey, dkey, side="left")
                           - np.searchsorted(ekey, dk * 10_000_000, side="left"))
    gm = ep["games_missed"].to_numpy()[order].astype(float)
    cgm = np.concatenate([[0.0], np.cumsum(gm)])
    d["prior_games_missed"] = (cgm[np.searchsorted(ekey, dkey, side="left")]
                               - cgm[np.searchsorted(ekey, dk * 10_000_000, side="left")])

    # Retour de blessure : nb de matchs depuis la fin du dernier épisode (même saison)
    last_end = ep[["gsis_id", "season", "end_idx"]].sort_values("end_idx")
    d = pd.merge_asof(
        d.assign(_k=d["game_idx"] - 1).sort_values("_k"), last_end,
        left_on="_k", right_on="end_idx", by=["gsis_id", "season"], direction="backward",
    ).drop(columns="_k")
    d["games_since_return"] = d["game_idx"] - d["end_idx"]
    d["first_game_back"] = d["games_since_return"].eq(1)
    d = d.drop(columns=["end_idx", "_time"])

    # Rapport de blessure de la semaine t (publié avant le match)
    rep = injuries[["gsis_id", "season", "week", "report_status", "practice_status"]].drop_duplicates(
        ["gsis_id", "season", "week"])
    d = d.merge(rep, on=["gsis_id", "season", "week"], how="left")
    d["report_status"] = d["report_status"].fillna("None")
    d["practice_status"] = (d["practice_status"].fillna("None")
                            .str.replace(r" Participation in Practice| In Practice", "", regex=True))

    prof = player_profile(players)
    d = d.merge(prof, on="gsis_id", how="left")
    d["age"] = (d["gameday"] - d["birth_date"]).dt.days / 365.25
    d["experience"] = d["season"] - d["rookie_season"]
    d["franchise"] = d["team"].replace(FRANCHISE)
    d = d.drop(columns=["birth_date"])
    return d.sort_values(["gsis_id", "season", "game_idx"]).reset_index(drop=True)


ML_FEATURES_NUM = [
    "snaps_prev1", "snaps_prev3", "games_prev3", "snaps_season_before", "games_season_before",
    "snaps_prev_season", "prior_episodes", "prior_games_missed", "games_since_return",
    "rest_days", "temp", "wind", "age", "height", "weight", "bmi", "draft_pick", "experience",
    "game_idx",
]
ML_FEATURES_CAT = [
    "pos_group", "report_status", "practice_status", "turf", "indoor", "home", "short_week",
    "div_game", "first_game_back", "played_prev_game",
]
ML_TARGET = "injured"
ML_GROUP = "gsis_id"


# --------------------------------------------------------------------------- #
# Tout-en-un
# --------------------------------------------------------------------------- #
def build_tables(raw: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Renvoie ``{"tg", "pg", "unavail", "episodes", "ps", "ml"}``."""
    tg = team_games(raw["games"])
    pg = player_games(raw["snap_counts"], raw["players"], tg)
    unavail = unavailable_weeks(raw["injuries"], raw["rosters"], tg, pg)
    episodes = injury_episodes(unavail, pg)
    ps = build_player_season(pg, episodes, raw["players"])
    ml = build_player_game_ml(pg, episodes, raw["injuries"], raw["players"])
    return {"tg": tg, "pg": pg, "unavail": unavail, "episodes": episodes, "ps": ps, "ml": ml}


def summary(t: dict[str, pd.DataFrame]) -> None:
    """Contrôles rapides des tables."""
    ps, ep, ml, pg = t["ps"], t["episodes"], t["ml"], t["pg"]
    e = ep[ep["in_season"]]
    print(f"Joueur×match joué  : {len(pg):,}")
    print(f"Joueur×saison      : {len(ps):,}  (joueurs {ps['gsis_id'].nunique():,}, "
          f"franchises {ps['franchise'].nunique()}, groupes de poste {ps['pos_group'].nunique()})")
    print(f"Y : moyenne {ps['y'].mean():.3f}, variance {ps['y'].var():.3f}, P(Y=0) {(ps['y'] == 0).mean():.1%}")
    print(f"Taux brut Σy/Σe    : {ps['y'].sum() / ps['snaps'].sum() * 1000:.3f} épisode / 1000 snaps")
    print(f"Épisodes           : {len(ep):,} dont en saison {len(e):,}; censurés {e['censored'].mean():.1%}")
    print(f"Matchs manqués     : médiane {e['games_missed'].median():.0f}, moyenne {e['games_missed'].mean():.2f}, "
          f"q90 {e['games_missed'].quantile(.9):.0f}, max {e['games_missed'].max()}")
    print("Localisations      :", e["body_part"].value_counts().head(6).to_dict())
    print("NaN (ps, %)        :", (ps[["age", "height", "weight", "draft_pick", "experience"]]
                                   .isna().mean() * 100).round(1).to_dict())
    print(f"ML saison          : {ps['injured_next'].notna().sum():,} obs, positifs {ps['injured_next'].mean():.1%}")
    print(f"ML match           : {ml['injured'].notna().sum():,} obs, positifs {ml['injured'].mean():.2%}")


if __name__ == "__main__":
    from src.data import load_data

    summary(build_tables(load_data()))

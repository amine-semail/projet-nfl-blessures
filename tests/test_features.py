"""Tests de src/features.py sur une mini-saison synthétique.

Équipe A : matchs semaines 1, 2, 4, 5 (bye en semaine 3) -> game_idx 1..4.
  p1 : joue S1, S2 ; Out (Knee) S4, réserve S5      -> 1 épisode en saison, 2 matchs manqués, censuré
  p2 : réserve S1 (début de saison sur l'IR), joue S2 -> épisode hors saison (non compté dans y)
  p3 : joue S1 ; Out « Illness » S2 ; joue S4, S5        -> pas une blessure
  p4 : réserve S1 mais a joué S1 (instantané d'effectif périmé) -> ignoré
"""
import numpy as np
import pandas as pd
import pytest

from src.features import build_tables, position_group


def _raw():
    games = pd.DataFrame(
        [(1, "A", "B"), (1, "C", "D"), (2, "A", "C"), (2, "B", "D"), (3, "B", "C"),
         (4, "A", "D"), (4, "B", "C"), (5, "A", "B"), (5, "C", "D")],
        columns=["week", "home_team", "away_team"])
    games["season"] = 2020
    games["game_type"] = "REG"
    games["game_id"] = "2020_" + games["week"].astype(str) + "_" + games["away_team"] + "_" + games["home_team"]
    games["gameday"] = pd.to_datetime("2020-09-13") + pd.to_timedelta((games["week"] - 1) * 7, "D")
    games["weekday"] = "Sunday"; games["gametime"] = "13:00"; games["location"] = "Home"
    games["home_rest"] = 7; games["away_rest"] = 7; games["div_game"] = 0
    games["roof"] = "outdoors"; games["surface"] = "grass"; games["temp"] = 60.0; games["wind"] = 5.0
    games["stadium_id"] = "X"
    gid = games.set_index(["week", "home_team"])["game_id"]

    def snap(pfr, week, team, opp_home, n=50):
        return {"game_id": gid[(week, opp_home)], "season": 2020, "game_type": "REG", "week": week,
                "pfr_player_id": pfr, "position": "WR", "team": team, "offense_snaps": n,
                "offense_pct": 0.8, "defense_snaps": 0, "defense_pct": 0.0, "st_snaps": 0}

    snaps = pd.DataFrame([
        snap("P1", 1, "A", "A"), snap("P1", 2, "A", "A"),
        snap("P2", 2, "A", "A"),
        snap("P3", 1, "A", "A"), snap("P3", 4, "A", "A"), snap("P3", 5, "A", "A"),
        snap("P4", 1, "A", "A"),
    ])
    players = pd.DataFrame({
        "gsis_id": ["g1", "g2", "g3", "g4"], "pfr_id": ["P1", "P2", "P3", "P4"],
        "display_name": ["p1", "p2", "p3", "p4"],
        "birth_date": pd.to_datetime(["1995-01-01"] * 4), "position": "WR", "position_group": "WR",
        "height": 72.0, "weight": 200.0, "draft_year": 2017, "draft_round": [1, np.nan, 3, 4],
        "draft_pick": [10, np.nan, 80, 120], "rookie_season": 2017})
    inj = pd.DataFrame([
        ("g1", 4, "Out", "Knee"), ("g3", 2, "Out", "Illness"),
    ], columns=["gsis_id", "week", "report_status", "report_primary_injury"])
    inj = inj.assign(season=2020, game_type="REG", team="A", practice_status="Did Not Participate In Practice")
    ros = pd.DataFrame([
        ("g1", 5, "RES", "R01"), ("g2", 1, "RES", "R01"), ("g4", 1, "RES", "R01"),
    ], columns=["gsis_id", "week", "status", "status_description_abbr"])
    ros = ros.assign(season=2020, game_type="REG", team="A")
    return {"games": games, "snap_counts": snaps, "players": players, "injuries": inj, "rosters": ros}


@pytest.fixture(scope="module")
def t():
    return build_tables(_raw())


def test_bye_week_skipped(t):
    a = t["tg"][t["tg"].team.eq("A")].sort_values("week")
    assert a["game_idx"].tolist() == [1, 2, 3, 4]
    assert a["week"].tolist() == [1, 2, 4, 5]


def test_episode_spans_bye_and_is_censored(t):
    ep = t["episodes"].set_index("gsis_id")
    e1 = ep.loc["g1"]
    assert e1["games_missed"] == 2 and e1["start_idx"] == 3 and bool(e1["censored"])
    assert bool(e1["in_season"]) and e1["last_played_idx"] == 2
    assert e1["body_part"] == "Knee"


def test_non_injury_and_stale_reserve_excluded(t):
    ep = t["episodes"]
    assert "g3" not in set(ep.gsis_id)          # Illness
    assert "g4" not in set(ep.gsis_id)          # a joué malgré RES
    assert not ep.set_index("gsis_id").loc["g2", "in_season"]  # début sur l'IR


def test_player_season_counts(t):
    ps = t["ps"].set_index("gsis_id")
    assert ps.loc["g1", "y"] == 1 and ps.loc["g1", "games_missed_total"] == 2
    assert ps.loc["g2", "y"] == 0                # épisode hors exposition
    assert ps.loc["g1", "snaps"] == 100
    assert bool(ps.loc["g2", "undrafted"])


def test_ml_target_and_no_leakage(t):
    ml = t["ml"].set_index(["gsis_id", "game_idx"])
    assert ml.loc[("g1", 2), "injured"] == 1.0   # blessé au match 2 -> absent au match 3
    assert ml.loc[("g1", 1), "injured"] == 0.0
    assert ml.loc[("g1", 1), "snaps_prev1"] == 0  # rien avant le 1er match
    assert ml.loc[("g1", 2), "snaps_prev1"] == 50 # uniquement le match précédent
    assert ml.loc[("g3", 3), "snaps_prev1"] == 0  # n'a pas joué le match 2 (Illness)
    assert ml.loc[("g3", 3), "snaps_prev3"] == 50
    assert ml.loc[("g3", 4), "snaps_prev1"] == 50
    assert np.isnan(ml.loc[("g3", 4), "injured"])  # dernier match de la saison


def test_position_group():
    assert position_group(pd.Series(["C/G", "FS", "NT", "LS"])).tolist() == ["OL", "DB", "DL", "ST"]

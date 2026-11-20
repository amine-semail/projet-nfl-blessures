"""Téléchargement et chargement des données NFL (nflverse).

Sources (releases GitHub de https://github.com/nflverse/nflverse-data) :
  - ``injuries_{y}.csv``       rapports de blessure officiels hebdomadaires (NFL)
  - ``snap_counts_{y}.csv``    snaps joués par joueur et par match (Pro Football Reference)
  - ``roster_weekly_{y}.csv``  effectifs hebdomadaires, dont statut RES (réserve blessés)
  - ``players.csv``            table des joueurs (ids croisés, naissance, taille, poids, draft)
  - ``games.csv``              calendrier : surface, toit, météo, jours de repos

Le fichier de snaps 2012 publié par nflverse est vide : les snaps ne sont
exploitables qu'à partir de 2013 -> fenêtre par défaut 2013-2024
(l'import des blessures 2025 était signalé cassé côté nflverse).

Les fichiers bruts sont mis en cache dans ``data/raw/`` (gitignoré) ; seul ce
script est versionné. Attribution : nflverse, NFL, Pro Football Reference.

Usage
-----
>>> from src.data import load_data
>>> raw = load_data()          # dict de DataFrames
>>> raw["injuries"].shape

En ligne de commande : ``python -m src.data --start 2013 --end 2024``
"""

from __future__ import annotations

import argparse
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Iterable

import pandas as pd

RELEASES = "https://github.com/nflverse/nflverse-data/releases/download"

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"

DEFAULT_YEARS = range(2013, 2025)

# Fichiers par saison : nom logique -> (tag de release, motif de fichier)
SEASON_FILES = {
    "injuries": ("injuries", "injuries_{year}.csv"),
    "snap_counts": ("snap_counts", "snap_counts_{year}.csv"),
    "rosters": ("weekly_rosters", "roster_weekly_{year}.csv"),
}
STATIC_FILES = {
    "players": ("players", "players.csv"),
    "games": ("schedules", "games.csv"),
}

# Colonnes conservées (les fichiers d'effectifs ont ~36 colonnes d'ids inutiles)
USECOLS = {
    "rosters": ["season", "week", "game_type", "team", "position", "gsis_id", "full_name",
                "status", "status_description_abbr", "years_exp"],
    "players": ["gsis_id", "pfr_id", "display_name", "birth_date", "position", "position_group",
                "height", "weight", "draft_year", "draft_round", "draft_pick", "rookie_season"],
    "games": ["game_id", "season", "game_type", "week", "gameday", "weekday", "gametime",
              "away_team", "home_team", "away_rest", "home_rest", "location", "div_game",
              "roof", "surface", "temp", "wind", "stadium_id"],
}

# Déménagements de franchises -> code actuel (pour le groupe « équipe »)
FRANCHISE = {"OAK": "LV", "SD": "LAC", "STL": "LA"}


# --------------------------------------------------------------------------- #
# Téléchargement
# --------------------------------------------------------------------------- #
def _download(url: str, dest: Path, retries: int = 4, timeout: int = 120) -> bool:
    """Télécharge `url` vers `dest` (écriture atomique). False si 404."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    err: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                content = resp.read()
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(content)
            tmp.replace(dest)
            return True
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return False
            err = e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            err = e
        time.sleep(2 ** attempt)
    raise RuntimeError(f"Échec du téléchargement de {url} : {err}")


def raw_path(name: str, year: int | None = None) -> Path:
    if name in SEASON_FILES:
        return RAW_DIR / name / SEASON_FILES[name][1].format(year=year)
    return RAW_DIR / STATIC_FILES[name][1]


def download(years: Iterable[int] = DEFAULT_YEARS, force: bool = False, verbose: bool = True) -> None:
    """Télécharge (avec cache) tous les fichiers nécessaires."""
    jobs = [(n, y) for n in SEASON_FILES for y in years] + [(n, None) for n in STATIC_FILES]
    for name, year in jobs:
        dest = raw_path(name, year)
        if dest.exists() and not force:
            continue
        tag, pattern = SEASON_FILES.get(name) or STATIC_FILES[name]
        ok = _download(f"{RELEASES}/{tag}/{pattern.format(year=year)}", dest)
        if verbose:
            print(f"{'ok ' if ok else '404'} {dest.relative_to(RAW_DIR)}")


# --------------------------------------------------------------------------- #
# Chargement
# --------------------------------------------------------------------------- #
def _read(name: str, years: Iterable[int] | None = None) -> pd.DataFrame:
    usecols = USECOLS.get(name)
    if name in STATIC_FILES:
        return pd.read_csv(raw_path(name), usecols=usecols, low_memory=False)
    frames = [
        pd.read_csv(p, usecols=usecols, low_memory=False)
        for y in years if (p := raw_path(name, y)).exists()
    ]
    if not frames:
        raise FileNotFoundError(f"Aucun fichier {name} dans {RAW_DIR}")
    return pd.concat(frames, ignore_index=True)


def load_data(years: Iterable[int] = DEFAULT_YEARS, download_missing: bool = True,
              regular_season_only: bool = True) -> dict[str, pd.DataFrame]:
    """Charge les 5 tables brutes, filtrées sur la saison régulière.

    Renvoie ``{"injuries", "snap_counts", "rosters", "players", "games"}``.
    Nettoyages minimaux seulement (types, saison régulière, franchise) ; la
    construction des variables d'analyse est dans ``src.features``.
    """
    years = list(years)
    if download_missing:
        download(years, verbose=False)

    raw = {n: _read(n, years) for n in SEASON_FILES}
    raw.update({n: _read(n) for n in STATIC_FILES})

    g = raw["games"]
    raw["games"] = g[g["season"].isin(years)].reset_index(drop=True)
    if regular_season_only:
        for n in ("injuries", "snap_counts", "rosters", "games"):
            raw[n] = raw[n][raw[n]["game_type"].eq("REG")].reset_index(drop=True)

    g = raw["games"]
    g["gameday"] = pd.to_datetime(g["gameday"])
    g["surface"] = g["surface"].str.strip().replace("", pd.NA)
    p = raw["players"]
    p["birth_date"] = pd.to_datetime(p["birth_date"], errors="coerce")
    return raw


def main() -> None:
    ap = argparse.ArgumentParser(description="Télécharge les données NFL (nflverse).")
    ap.add_argument("--start", type=int, default=DEFAULT_YEARS.start)
    ap.add_argument("--end", type=int, default=DEFAULT_YEARS.stop - 1)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    download(range(a.start, a.end + 1), force=a.force)


if __name__ == "__main__":
    main()

"""Datasets and feature sets used by the clustering project.

- ``group_games``: every game of the group's teams (Knicks and Suns) — Parts 1 and 2.
- ``league_teams``: one row per team with its per-game averages — Part 3 (team focus).
- ``league_games``: every game of every team — Part 3, game-level view of the whole league.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from ... import config
from ...data import get_dataset
from ...formatting import MONTHS_PT


@dataclass(frozen=True)
class Dataset:
    key: str
    label: str
    short: str
    unit_singular: str
    unit_plural: str
    is_team_level: bool
    description: str


DATASETS = {
    "group_games": Dataset(
        key="group_games",
        label="Jogos de Knicks e Suns",
        short="jogos do grupo",
        unit_singular="jogo",
        unit_plural="jogos",
        is_team_level=False,
        description="Cada ponto é uma partida do New York Knicks ou do Phoenix Suns (desempenho do time no jogo).",
    ),
    "league_teams": Dataset(
        key="league_teams",
        label="Times da liga (perfil médio por jogo)",
        short="times",
        unit_singular="time",
        unit_plural="times",
        is_team_level=True,
        description="Cada ponto é um dos 30 times, representado pelas médias por jogo das sete estatísticas.",
    ),
    "league_games": Dataset(
        key="league_games",
        label="Jogos de todos os times",
        short="jogos da liga",
        unit_singular="jogo",
        unit_plural="jogos",
        is_team_level=False,
        description="Cada ponto é uma partida de qualquer time da liga; a análise por time vem da composição dos clusters.",
    ),
}

FEATURE_SETS = {
    "all": {
        "label": "Todas as 7 variáveis",
        "variables": config.VARIABLE_KEYS,
    },
    "offense": {
        "label": "Ofensivas (PTS, AST, FG3M)",
        "variables": ["points", "assists", "three_pointers_made"],
    },
    "defense": {
        "label": "Defensivas e físicas (REB, STL, BLK, PF)",
        "variables": ["rebounds", "steals", "blocks", "personal_fouls"],
    },
}


def month_label(timestamp):
    return f"{MONTHS_PT[timestamp.month]}/{str(timestamp.year)[2:]}"


def _game_frame(df):
    frame = df[
        ["game_id", "game_date", "team", "team_name", "opponent", "matchup", "is_home", "win"] + config.VARIABLE_KEYS
    ].copy()
    frame["month"] = frame["game_date"].dt.to_period("M").dt.to_timestamp()
    frame["label"] = frame["matchup"] + " — " + frame["game_date"].dt.strftime("%d/%m/%Y")
    return frame.reset_index(drop=True)


@lru_cache(maxsize=None)
def get_frame(dataset_key):
    """Rows to cluster plus the metadata used to describe each cluster."""
    df = get_dataset()
    if dataset_key == "group_games":
        return _game_frame(df[df["team"].isin(config.TEAM_CODES)])
    if dataset_key == "league_games":
        return _game_frame(df)
    if dataset_key == "league_teams":
        grouped = df.groupby(["team", "team_name"])
        frame = grouped[config.VARIABLE_KEYS].mean()
        frame["games"] = grouped.size()
        frame["win_pct"] = grouped["win"].mean()
        frame = frame.reset_index()
        frame["label"] = frame["team_name"]
        return frame.sort_values("team").reset_index(drop=True)
    raise KeyError(dataset_key)


@lru_cache(maxsize=None)
def team_month_frame():
    """Per-team, per-month averages: used to follow team-level clusters through the season."""
    df = get_dataset().copy()
    df["month"] = df["game_date"].dt.to_period("M").dt.to_timestamp()
    grouped = df.groupby(["team", "month"])
    frame = grouped[config.VARIABLE_KEYS].mean()
    frame["games"] = grouped.size()
    return frame.reset_index()


def standardize(values):
    """z-score with the population standard deviation (the StandardScaler convention)."""
    values = np.asarray(values, dtype=float)
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    std[std == 0] = 1.0
    return (values - mean) / std, mean, std


def month_order(frame):
    months = sorted(pd.unique(frame["month"]))
    return months, [month_label(pd.Timestamp(m)) for m in months]

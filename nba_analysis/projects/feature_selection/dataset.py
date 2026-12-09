"""Modeling tables for any team and target.

Two framings are offered:
- ``next`` (default): predict the target of a game using only information available before it —
  moving averages of the team's previous games plus pre-game context (home court, rest, records,
  what the opponent usually concedes). This is the framing of the assignment ("prever pontos do
  próximo jogo") and has no data leakage by construction.
- ``same``: explain the target with the other statistics of the same game (explanatory analysis);
  exact box-score identities that reveal the target are removed later, in preprocessing.
"""

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd

from ...data import get_dataset
from .variables import (
    CONTEXT,
    FEATURE_STATS,
    SEASON_MIN_GAMES,
    STATS,
    WINDOWS,
)

BOX_SCORE = [s for s in STATS if s not in ("opp_points", "plus_minus")]


@dataclass
class ModelFrame:
    team: str
    team_name: str
    target: str
    mode: str
    window: str
    X: pd.DataFrame
    y: pd.Series
    meta: pd.DataFrame
    features: dict
    rows_total: int
    rows_dropped: int
    imputed: dict = field(default_factory=dict)

    @property
    def n(self):
        return len(self.y)


@lru_cache(maxsize=1)
def enriched_games():
    """Every team-game with opponent statistics, pre-game records and what each team concedes."""
    df = get_dataset().copy()
    opponent = df[["game_id", "team"] + BOX_SCORE].rename(columns={"team": "opponent_row"})
    opponent = opponent.rename(columns={stat: f"opp_{stat}" for stat in BOX_SCORE})
    merged = df.merge(opponent, on="game_id")
    merged = merged[merged["team"] != merged["opponent_row"]].drop(columns="opponent_row")
    merged["plus_minus"] = merged["points"] - merged["opp_points"]
    merged["opp_plus_minus"] = -merged["plus_minus"]
    merged = merged.sort_values(["team", "game_date"]).reset_index(drop=True)
    grouped = merged.groupby("team")
    # Record before the game: the season counters include the game itself, so use the previous row.
    merged["win_pct_prior"] = grouped["season_win_pct"].shift(1)
    # What each team concedes, averaged over its previous games only (shift excludes the current game).
    # For each statistic, the value obtained *against* the team (opponent points for points, the team's own
    # points for "points conceded", and so on).
    allowed_column = {stat: f"opp_{stat}" for stat in BOX_SCORE}
    allowed_column.update({"opp_points": "points", "plus_minus": "opp_plus_minus"})
    for stat in STATS:
        merged[f"allowed_prior_{stat}"] = grouped[allowed_column[stat]].transform(lambda s: s.shift(1).expanding().mean())
    # Bring the opponent's pre-game values to each row.
    columns = ["game_id", "team", "win_pct_prior"] + [f"allowed_prior_{stat}" for stat in STATS]
    opp_prior = merged[columns].rename(columns={"team": "opponent", "win_pct_prior": "opp_win_pct_prior"})
    opp_prior = opp_prior.rename(columns={f"allowed_prior_{s}": f"opp_allowed_prior_{s}" for s in STATS})
    return merged.merge(opp_prior, on=["game_id", "opponent"], how="left")


def team_choices():
    df = get_dataset()
    names = df.groupby("team")["team_name"].first().sort_values()
    return list(names.items())


def window_label(window):
    return WINDOWS[window]


def feature_key(stat, mode):
    return f"{stat}_prev" if mode == "next" else stat


def _feature_meta(stat, mode, window, target):
    if stat in CONTEXT:
        meta = CONTEXT[stat]
        label = meta["label"]
        if stat == "opp_allowed_prior":
            label = f"{STATS[target]['label']} cedidos pelo adversário (média antes do jogo)"
        return {"label": label, "abbr": meta["abbr"], "group": "Contexto pré-jogo", "stat": stat, "unit": meta["unit"]}
    meta = FEATURE_STATS[stat]
    if mode == "next":
        suffix = {"1": "ant", "season": "temp"}.get(window, f"m{window}")
        label = f"{meta['label']} — {WINDOWS[window].lower()}"
        return {"label": label, "abbr": f"{meta['abbr']}_{suffix}", "group": "Desempenho recente do time",
                "stat": stat, "unit": meta["unit"]}
    return {"label": f"{meta['label']} (mesmo jogo)", "abbr": meta["abbr"], "group": "Estatística do mesmo jogo",
            "stat": stat, "unit": meta["unit"]}


@lru_cache(maxsize=512)
def build(team, target, mode="next", window="5"):
    games = enriched_games()
    rows = games[games["team"] == team].sort_values("game_date").reset_index(drop=True)
    total = len(rows)
    features = {}
    columns = {}
    imputed = {}

    if mode == "next":
        for stat in FEATURE_STATS:
            shifted = rows[stat].shift(1)
            if window == "season":
                values = shifted.expanding(min_periods=SEASON_MIN_GAMES).mean()
            else:
                k = int(window)
                values = shifted.rolling(k, min_periods=k).mean()
            key = feature_key(stat, mode)
            columns[key] = values
            features[key] = _feature_meta(stat, mode, window, target)
    else:
        for stat in FEATURE_STATS:
            if stat == target:
                continue
            columns[stat] = rows[stat].astype(float)
            features[stat] = _feature_meta(stat, mode, window, target)

    league_allowed = games[target].mean()
    context_values = {
        "is_home": rows["is_home"].astype(float),
        "days_since_previous_game": rows["days_since_previous_game"].astype(float),
        "is_back_to_back": rows["is_back_to_back"].astype(float),
        "game_number": rows["game_number"].astype(float),
        "win_pct_prior": rows["win_pct_prior"],
        "opp_win_pct_prior": rows["opp_win_pct_prior"],
        "opp_allowed_prior": rows[f"opp_allowed_prior_{target}"],
    }
    fills = {"win_pct_prior": 0.5, "opp_win_pct_prior": 0.5, "opp_allowed_prior": league_allowed}
    for key, values in context_values.items():
        if key in fills:
            imputed[key] = int(values.isna().sum())
            values = values.fillna(fills[key])
        columns[key] = values
        features[key] = _feature_meta(key, mode, window, target)

    X = pd.DataFrame(columns)
    y = rows[target].astype(float)
    meta = rows[["game_date", "matchup", "opponent", "win"]].copy()
    valid = X.notna().all(axis=1)
    X, y, meta = X[valid].reset_index(drop=True), y[valid].reset_index(drop=True), meta[valid].reset_index(drop=True)
    return ModelFrame(
        team=team,
        team_name=rows["team_name"].iloc[0],
        target=target,
        mode=mode,
        window=window,
        X=X.astype(float),
        y=y,
        meta=meta,
        features=features,
        rows_total=total,
        rows_dropped=int(total - valid.sum()),
        imputed={k: v for k, v in imputed.items() if v},
    )


def standardize(X):
    values = np.asarray(X, dtype=float)
    mean = values.mean(axis=0)
    std = values.std(axis=0, ddof=0)
    std[std == 0] = 1.0
    return (values - mean) / std

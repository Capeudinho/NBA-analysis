"""Treatment applied before any ranking: leakage, low variability and exact linear dependence.

The result is the *candidate pool* shared by every selection method. Redundancy that is strong but
not exact is kept in the pool (so the rankings show it) and handled in the final selection.
"""

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import stats as sps

from ...formatting import number
from .dataset import build, standardize
from .variables import LEAKAGE_CORRELATION, LEAKAGE_IDENTITIES, LOW_VARIANCE_SHARE

INFINITE_VIF = 1e6
# Linear identities of the box score (they also hold for averages over the same games).
IDENTITY_GROUPS = [
    ("rebounds", ["offensive_rebounds", "defensive_rebounds"], "REB = OREB + DREB"),
    ("points", ["field_goals_made", "three_pointers_made", "free_throws_made"], "PTS = 2·FGM + FG3M + FTM"),
    ("plus_minus", ["points", "opp_points"], "PLUS_MINUS = PTS − OPP_PTS"),
]


@dataclass
class Pool:
    frame: object
    features: list
    removed: list = field(default_factory=list)

    @property
    def X(self):
        return self.frame.X[self.features]

    @property
    def y(self):
        return self.frame.y


def vif_table(X):
    """VIF_j = 1 / (1 − R²_j), R²_j from regressing feature j on all the others (standardized)."""
    Z = standardize(X)
    n, p = Z.shape
    values = []
    for j in range(p):
        others = np.delete(Z, j, axis=1)
        if others.shape[1] == 0:
            values.append(1.0)
            continue
        design = np.column_stack([np.ones(n), others])
        coef, *_ = np.linalg.lstsq(design, Z[:, j], rcond=None)
        residual = Z[:, j] - design @ coef
        ss_tot = float(((Z[:, j] - Z[:, j].mean()) ** 2).sum())
        r2 = 1 - float((residual**2).sum()) / ss_tot if ss_tot > 0 else 1.0
        values.append(np.inf if r2 >= 1 - 1e-10 else 1 / (1 - r2))
    return pd.Series(values, index=list(X.columns))


def relevance(X, y):
    """|Spearman| with the target: the tie-break used whenever one of two variables must go."""
    return X.apply(lambda col: abs(sps.spearmanr(col, y)[0]) if col.std() > 0 else 0.0).fillna(0.0)


@lru_cache(maxsize=512)
def build_pool(team, target, mode="next", window="5"):
    frame = build(team, target, mode, window)
    X, y = frame.X, frame.y
    features = list(X.columns)
    removed = []

    def drop(feature, stage, reason):
        features.remove(feature)
        removed.append({"feature": feature, "stage": stage, "reason": reason})

    # 1. Data leakage (same-game mode only: next-game features are lagged by construction).
    if mode == "same":
        identity = LEAKAGE_IDENTITIES.get(target)
        if identity:
            for feature in identity["vars"]:
                if feature in features:
                    drop(feature, "Vazamento de dados", f"Identidade exata do box score: {identity['rule']}.")
        for feature in list(features):
            r = abs(np.corrcoef(X[feature], y)[0, 1]) if X[feature].std() > 0 else 0
            if r >= LEAKAGE_CORRELATION:
                drop(feature, "Vazamento de dados",
                     f"Correlação de {number(r)} com o alvo no mesmo jogo (≥ {number(LEAKAGE_CORRELATION)}): "
                     "praticamente revela o alvo.")

    # 2. Low variability: constant or almost constant variables carry no information.
    for feature in list(features):
        column = X[feature]
        top_share = column.value_counts(normalize=True).iloc[0]
        if column.std() == 0:
            drop(feature, "Baixa variabilidade", "Variável constante.")
        elif top_share >= LOW_VARIANCE_SHARE:
            drop(feature, "Baixa variabilidade",
                 f"{number(top_share * 100, 0)}% das observações têm o mesmo valor (limite: {number(LOW_VARIANCE_SHARE * 100, 0)}%).")

    # 3. Exact linear dependence (infinite VIF). Known box-score identities are resolved one at a time,
    #    dropping the member least related to the target; anything else falls back to the same rule.
    rel = relevance(X[features], y)
    suffix = "_prev" if mode == "next" else ""
    while True:
        vif = vif_table(X[features])
        infinite = vif[vif > INFINITE_VIF]
        if infinite.empty:
            break
        group = None
        for total, parts, rule in IDENTITY_GROUPS:
            members = [m + suffix for m in [total] + parts]
            if all(m in features for m in members):
                group = (members, rule)
                break
        if group:
            members, rule = group
            victim = min(members, key=lambda f: rel[f])
            reason = (f"As médias também obedecem à identidade {rule}" if mode == "next" else f"Identidade {rule}") + (
                ": uma das variáveis é combinação linear exata das outras (VIF infinito). Removida a de menor relação "
                "com o alvo entre " + ", ".join(frame.features[m]["abbr"] for m in members) + ".")
        else:
            victim = min(infinite.index, key=lambda f: rel[f])
            reason = "Combinação linear exata de outras variáveis (VIF infinito); removida a de menor relação com o alvo."
        drop(victim, "Dependência linear exata", reason)
    return Pool(frame=frame, features=features, removed=removed)

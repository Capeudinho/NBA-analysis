"""Common interface of the selection techniques.

Each technique lives in its own module and exposes a ``METHOD`` (metadata: name, category, criteria,
formula, limitations) and a ``run(context)`` function returning a ``MethodResult`` whose table has one
row per candidate variable and a ``rank`` column (1 = most important).
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import TimeSeriesSplit

from ..dataset import standardize


@dataclass(frozen=True)
class Method:
    key: str
    label: str
    short: str
    category: str
    summary: str
    score_label: str
    criteria: tuple
    formula: str
    limitations: tuple
    relevance: bool = True  # False for diagnostics such as VIF (not a measure of relation with the target)


@dataclass
class MethodContext:
    X: pd.DataFrame
    y: pd.Series
    labels: dict
    random_state: int = 42
    fast: bool = False

    @property
    def features(self):
        return list(self.X.columns)

    @property
    def Xz(self):
        return pd.DataFrame(standardize(self.X), columns=self.X.columns)

    @property
    def yz(self):
        y = self.y.to_numpy(dtype=float)
        return (y - y.mean()) / (y.std() or 1.0)


@dataclass
class MethodResult:
    key: str
    table: pd.DataFrame
    score_column: str
    notes: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)

    @property
    def order(self):
        return list(self.table.sort_values("rank").index)

    def top(self, k):
        return self.order[:k]


def rank_by(scores, ascending=False, tiebreak=None):
    """1 = best. Ties broken by a secondary score (higher is better) when given."""
    values = np.asarray(scores, dtype=float)
    primary = values if ascending else -values
    if tiebreak is None:
        return rankdata(primary, method="min").astype(int)
    order = np.lexsort((-np.asarray(tiebreak, dtype=float), primary))
    ranks = np.empty(len(values), dtype=int)
    ranks[order] = np.arange(1, len(values) + 1)
    return ranks


def strength(value):
    """Cohen's (1988) reading of a correlation coefficient."""
    magnitude = abs(value)
    if magnitude >= 0.5:
        return "forte"
    if magnitude >= 0.3:
        return "moderada"
    if magnitude >= 0.1:
        return "fraca"
    return "desprezível"


def correlation_class(value, p_value, alpha=0.05):
    if p_value >= alpha:
        return "Sem relação significativa"
    direction = "positiva" if value > 0 else "negativa"
    return f"Relação {direction} {strength(value)}"


def temporal_cv(n, splits):
    """Expanding-window validation in which every fold trains on at least ~half of the season:
    the model is always fitted on earlier games and tested on the games that follow."""
    return TimeSeriesSplit(n_splits=splits, test_size=max(4, n // (2 * splits)))

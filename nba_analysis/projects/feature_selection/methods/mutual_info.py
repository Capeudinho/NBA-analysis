"""Mutual information: any kind of dependence (linear or not) between a variable and the target."""

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression

from .base import Method, MethodResult, rank_by

NEIGHBORS = 3
SEEDS = 5
NEAR_ZERO = 0.01
NONLINEAR_MI = 0.05
LOW_R = 0.20

METHOD = Method(
    key="mutual_info",
    label="Informação mútua",
    short="Inf. mútua",
    category="Baseado em correlação (dependência não linear)",
    summary="Quanto conhecer a variável reduz a incerteza sobre o alvo. É zero só quando são independentes, por isso "
            "capta relações não lineares que a correlação de Pearson não vê.",
    score_label="IM (nats)",
    criteria=(
        ("TOP 1, TOP 5, TOP 10", "Ordenação decrescente da informação mútua estimada (média de 5 sementes do estimador)."),
        ("Variável irrelevante", "IM < 0,01 nat (indistinguível de zero com esta amostra)."),
        ("Possível relação não linear", "IM ≥ 0,05 nat com |r| de Pearson < 0,20."),
        ("Estimador", "k-vizinhos mais próximos de Kraskov-Stögbauer-Grassberger (k = 3), variáveis padronizadas."),
    ),
    formula="I(X; Y) = ∬ p(x, y)·ln[p(x, y) / (p(x)·p(y))] dx dy = H(Y) − H(Y | X) ≥ 0; I = 0 ⇔ X e Y independentes",
    limitations=(
        "É uma estimativa: com cerca de 70 jogos tem variância alta (por isso a média de várias sementes).",
        "Não informa o sentido da relação (positiva ou negativa).",
        "Univariada: variáveis redundantes recebem informação mútua parecida.",
    ),
)


def run(context):
    Xz = context.Xz.to_numpy()
    y = context.y.to_numpy(dtype=float)
    seeds = 1 if context.fast else SEEDS
    estimates = np.array([
        mutual_info_regression(Xz, y, n_neighbors=NEIGHBORS, random_state=context.random_state + s)
        for s in range(seeds)
    ])
    mi = estimates.mean(axis=0)
    spread = estimates.std(axis=0) if seeds > 1 else np.zeros_like(mi)
    pearson = np.array([abs(np.corrcoef(context.X[f], y)[0, 1]) if context.X[f].std() > 0 else 0 for f in context.features])
    table = pd.DataFrame({"mi": mi, "mi_std": spread, "abs_r": pearson}, index=context.features)
    table.index.name = "feature"
    total = table["mi"].clip(lower=0).sum()
    table["share"] = table["mi"].clip(lower=0) / total * 100 if total > 0 else 0.0
    table["irrelevant"] = table["mi"] < NEAR_ZERO
    table["nonlinear"] = (table["mi"] >= NONLINEAR_MI) & (table["abs_r"] < LOW_R)
    table["rank"] = rank_by(table["mi"], tiebreak=table["abs_r"])
    notes = [f"{int(table['irrelevant'].sum())} variável(is) com informação mútua praticamente nula (< 0,01 nat)."]
    if table["nonlinear"].any():
        notes.append(f"{int(table['nonlinear'].sum())} variável(is) com indício de relação não linear (IM alta e |r| baixo).")
    return MethodResult(key=METHOD.key, table=table.sort_values("rank"), score_column="mi", notes=notes)

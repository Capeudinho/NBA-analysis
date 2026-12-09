"""Variance Inflation Factor: multicollinearity among the independent variables.

VIF does not measure relation with the target; it is used to decide which variables can coexist in a
model. Here it drives an iterative elimination (largest VIF first) until every VIF ≤ 5.
"""

import numpy as np
import pandas as pd

from ..preprocessing import relevance, vif_table
from .base import Method, MethodResult, rank_by

THRESHOLD = 5.0
SEVERE = 10.0

METHOD = Method(
    key="vif",
    label="VIF (Variance Inflation Factor)",
    short="VIF",
    category="Método estatístico (multicolinearidade)",
    summary="Quanto a variância do coeficiente de uma variável é inflada pela sua relação com as demais "
            "independentes. Usado para remover redundância, não para medir relação com o alvo.",
    score_label="VIF inicial (menor é melhor)",
    criteria=(
        ("Leitura do VIF", "VIF ≤ 5: aceitável; 5 < VIF ≤ 10: multicolinearidade moderada; VIF > 10: severa."),
        ("Eliminação iterativa", "Remove a variável de maior VIF, recalcula todos e repete até que todos fiquem ≤ 5 "
                                 "(empate: sai a de menor |Spearman| com o alvo)."),
        ("TOP 1, TOP 5, TOP 10", "Variáveis mantidas, ordenadas pela relação com o alvo (|Spearman|); depois as removidas, "
                                 "da última para a primeira a sair."),
        ("Papel no ranking híbrido", "Por padrão o VIF não vota no híbrido (não mede relevância); ele é aplicado como filtro "
                                     "na seleção definitiva."),
    ),
    formula="VIFⱼ = 1 / (1 − R²ⱼ), onde R²ⱼ vem da regressão de xⱼ sobre todas as outras variáveis independentes",
    limitations=(
        "Não diz nada sobre a relação com o alvo: uma variável irrelevante e isolada tem VIF ≈ 1.",
        "O resultado depende do conjunto de variáveis: remover uma muda o VIF de todas as outras.",
        "Detecta apenas dependência linear entre as independentes.",
    ),
    relevance=False,
)


def run(context):
    X = context.X
    initial = vif_table(X)
    rel = relevance(X, context.y)
    remaining = list(X.columns)
    removed = []
    while len(remaining) > 1:
        vif = vif_table(X[remaining])
        top = vif.max()
        if top <= THRESHOLD:
            break
        candidates = vif[vif == top].index
        victim = min(candidates, key=lambda f: rel[f])
        removed.append((victim, float(top)))
        remaining.remove(victim)
    final = vif_table(X[remaining]) if remaining else pd.Series(dtype=float)
    rows = []
    for feature in X.columns:
        value = float(initial[feature])
        row = {
            "feature": feature,
            "vif_initial": value,
            "class": "aceitável" if value <= THRESHOLD else ("moderada" if value <= SEVERE else "severa"),
            "relevance": float(rel[feature]),
        }
        if feature in remaining:
            row.update(status="Mantida", vif_final=float(final[feature]), step=np.nan, order_score=1000 + float(rel[feature]))
        else:
            step = next(k for k, (name, _) in enumerate(removed, start=1) if name == feature)
            row.update(status=f"Removida no passo {step}", vif_final=np.nan, step=step, order_score=step)
        rows.append(row)
    table = pd.DataFrame(rows).set_index("feature")
    table["rank"] = rank_by(table["order_score"])
    severe = int((table["vif_initial"] > SEVERE).sum())
    return MethodResult(
        key=METHOD.key,
        table=table.sort_values("rank"),
        score_column="vif_initial",
        notes=[
            f"{severe} variável(is) com VIF inicial acima de 10 (multicolinearidade severa).",
            f"A eliminação iterativa removeu {len(removed)} e manteve {len(remaining)} variáveis com VIF ≤ 5.",
        ],
        extra={"kept": remaining, "removed": removed},
    )

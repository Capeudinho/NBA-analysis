"""Pearson correlation: strength of the *linear* relation between each variable and the target."""

import numpy as np
import pandas as pd
from scipy import stats as sps

from .base import Method, MethodResult, correlation_class, rank_by

METHOD = Method(
    key="pearson",
    label="Correlação de Pearson",
    short="Pearson",
    category="Baseado em correlação",
    summary="Mede a força e o sentido da relação linear entre cada variável e o alvo.",
    score_label="|r|",
    criteria=(
        ("TOP 1, TOP 5, TOP 10", "Ordenação decrescente de |r| (o sinal indica o sentido, não a importância)."),
        ("Desempate", "Menor valor-p."),
        ("Relação linear forte", "|r| ≥ 0,50 e p < 0,05 (positiva se r > 0, negativa se r < 0)."),
        ("Relação moderada / fraca", "0,30 ≤ |r| < 0,50 / 0,10 ≤ |r| < 0,30, com p < 0,05 (Cohen, 1988)."),
        ("Ausência de relação linear significativa", "p ≥ 0,05 no teste t de H₀: ρ = 0."),
        ("Intervalo de confiança", "IC de 95% pela transformação z de Fisher."),
    ),
    formula=(
        "r = Σ(xᵢ − x̄)(yᵢ − ȳ) / √[Σ(xᵢ − x̄)² · Σ(yᵢ − ȳ)²] &nbsp;·&nbsp; t = r·√(n − 2) / √(1 − r²) ~ t<sub>n−2</sub>"
        " &nbsp;·&nbsp; IC: tanh(atanh(r) ± 1,96/√(n − 3))"
    ),
    limitations=(
        "Só captura relações lineares: uma relação em U ou de saturação pode ter r ≈ 0.",
        "Sensível a outliers, que podem criar ou esconder correlações.",
        "Univariado: ignora redundância entre as variáveis (duas variáveis quase iguais recebem posições vizinhas).",
    ),
)


def run(context):
    n = len(context.y)
    rows = []
    for feature in context.features:
        x = context.X[feature]
        if x.std() == 0:
            r, p = 0.0, 1.0
        else:
            r, p = sps.pearsonr(x, context.y)
        z = np.arctanh(np.clip(r, -0.999999, 0.999999))
        half = 1.96 / np.sqrt(max(n - 3, 1))
        rows.append(
            {
                "feature": feature,
                "r": float(r),
                "abs_r": abs(float(r)),
                "p_value": float(p),
                "ci_low": float(np.tanh(z - half)),
                "ci_high": float(np.tanh(z + half)),
                "class": correlation_class(r, p),
            }
        )
    table = pd.DataFrame(rows).set_index("feature")
    table["rank"] = rank_by(table["abs_r"], tiebreak=-table["p_value"])
    significant = int((table["p_value"] < 0.05).sum())
    return MethodResult(
        key=METHOD.key,
        table=table.sort_values("rank"),
        score_column="abs_r",
        notes=[f"{significant} de {len(table)} variáveis têm correlação linear significativa (p < 0,05) com o alvo."],
    )

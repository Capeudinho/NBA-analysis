"""Spearman correlation: monotonic association computed on ranks."""

import pandas as pd
from scipy import stats as sps

from .base import Method, MethodResult, correlation_class, rank_by

NONLINEAR_GAP = 0.10

METHOD = Method(
    key="spearman",
    label="Correlação de Spearman",
    short="Spearman",
    category="Baseado em correlação",
    summary="Correlação entre os postos (ranks): detecta associações monotônicas, mesmo quando não são lineares.",
    score_label="|ρ|",
    criteria=(
        ("TOP 1, TOP 5, TOP 10", "Ordenação decrescente de |ρ|."),
        ("Desempate", "Menor valor-p."),
        ("Classificação", "Mesmas faixas de Cohen usadas no Pearson (forte ≥ 0,50; moderada ≥ 0,30; fraca ≥ 0,10) e p < 0,05."),
        ("Relação monotônica não linear", "|ρ| − |r| ≥ 0,10: a ordem acompanha o alvo melhor do que uma reta."),
    ),
    formula="ρ = r(posto(x), posto(y)) &nbsp;·&nbsp; sem empates: ρ = 1 − 6·Σdᵢ² / [n(n² − 1)], dᵢ = diferença entre os postos",
    limitations=(
        "Captura relações monotônicas, mas não relações que sobem e depois descem (não monotônicas).",
        "Muitos empates (variáveis discretas com poucos valores) reduzem a precisão do teste.",
        "Também é univariado: não trata redundância.",
    ),
)


def run(context):
    rows = []
    for feature in context.features:
        x = context.X[feature]
        if x.std() == 0:
            rho, p, r = 0.0, 1.0, 0.0
        else:
            rho, p = sps.spearmanr(x, context.y)
            r = sps.pearsonr(x, context.y)[0]
        rows.append(
            {
                "feature": feature,
                "rho": float(rho),
                "abs_rho": abs(float(rho)),
                "p_value": float(p),
                "gap": abs(float(rho)) - abs(float(r)),
                "class": correlation_class(rho, p),
            }
        )
    table = pd.DataFrame(rows).set_index("feature")
    table["monotonic_nonlinear"] = (table["gap"] >= NONLINEAR_GAP) & (table["p_value"] < 0.05)
    table["rank"] = rank_by(table["abs_rho"], tiebreak=-table["p_value"])
    nonlinear = table.index[table["monotonic_nonlinear"]].tolist()
    notes = [f"{int((table['p_value'] < 0.05).sum())} de {len(table)} variáveis têm associação monotônica significativa."]
    if nonlinear:
        notes.append(f"{len(nonlinear)} variável(is) com relação monotônica mais forte que a linear (|ρ| − |r| ≥ 0,10).")
    return MethodResult(key=METHOD.key, table=table.sort_values("rank"), score_column="abs_rho", notes=notes,
                        extra={"nonlinear": nonlinear})

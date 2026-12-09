"""Statistical significance (p-value) in a multiple linear regression, plus backward elimination.

Each coefficient is tested *given the other variables in the model* (t test of H₀: βⱼ = 0). Backward
elimination then removes, one at a time, the variable with the largest p-value above α.
"""

import numpy as np
import pandas as pd
from scipy import stats as sps

from ....formatting import number
from .base import Method, MethodResult, rank_by

ALPHA = 0.05

METHOD = Method(
    key="significance",
    label="Teste de significância (valor-p)",
    short="Valor-p",
    category="Seleção estatística de modelos",
    summary="Regressão linear múltipla com todas as variáveis: o teste t de cada coeficiente diz se a variável "
            "contribui significativamente considerando as demais; a eliminação backward produz o modelo final.",
    score_label="|t| no modelo final",
    criteria=(
        ("Contribuição significativa", "p < 0,05 no teste t do coeficiente (H₀: βⱼ = 0), dadas as demais variáveis."),
        ("Eliminação backward", "Enquanto houver p > 0,05, remove a variável de maior p e reajusta o modelo."),
        ("TOP 1, TOP 5, TOP 10", "Primeiro as variáveis mantidas, por |t| decrescente no modelo final; depois as eliminadas, "
                                 "da última para a primeira a sair (quem resistiu mais tempo fica à frente)."),
        ("Escala", "Coeficientes padronizados (variáveis em z-score): β = variação do alvo, em desvios-padrão, por 1 DP da variável."),
    ),
    formula=(
        "ŷ = β₀ + Σ βⱼ xⱼ &nbsp;·&nbsp; β̂ = (XᵀX)⁻¹Xᵀy &nbsp;·&nbsp; EP(β̂ⱼ) = √[s²·(XᵀX)⁻¹ⱼⱼ], s² = SQR/(n − p − 1)"
        " &nbsp;·&nbsp; tⱼ = β̂ⱼ / EP(β̂ⱼ) ~ t<sub>n−p−1</sub>"
    ),
    limitations=(
        "Supõe relação linear, erros independentes, homocedásticos e aproximadamente normais.",
        "Com variáveis correlacionadas os erros-padrão inflam (multicolinearidade) e variáveis relevantes podem parecer "
        "não significativas no modelo completo.",
        "Com poucos jogos e muitas variáveis o teste perde poder; a eliminação backward faz muitos testes e o valor-p "
        "final é otimista (seleção e inferência nos mesmos dados).",
    ),
)


def ols(Z, y):
    n, p = Z.shape
    design = np.column_stack([np.ones(n), Z])
    xtx_inv = np.linalg.pinv(design.T @ design)
    beta = xtx_inv @ design.T @ y
    residual = y - design @ beta
    dof = max(n - p - 1, 1)
    s2 = float(residual @ residual) / dof
    se = np.sqrt(np.clip(np.diag(xtx_inv) * s2, 1e-300, None))
    t = beta / se
    pvalues = 2 * sps.t.sf(np.abs(t), dof)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - float(residual @ residual) / ss_tot if ss_tot else 0.0
    adj = 1 - (1 - r2) * (n - 1) / dof
    return {"beta": beta[1:], "se": se[1:], "t": t[1:], "p": pvalues[1:], "r2": r2, "adj_r2": adj, "dof": dof}


def run(context):
    Z = context.Xz
    y = context.yz
    features = context.features
    full = ols(Z.to_numpy(), y)
    remaining = list(features)
    eliminated = []
    while len(remaining) > 1:
        fit = ols(Z[remaining].to_numpy(), y)
        worst = int(np.argmax(fit["p"]))
        if fit["p"][worst] <= ALPHA:
            break
        eliminated.append((remaining[worst], float(fit["p"][worst])))
        remaining.pop(worst)
    final = ols(Z[remaining].to_numpy(), y)
    final_stats = {f: (final["beta"][i], final["t"][i], final["p"][i]) for i, f in enumerate(remaining)}
    rows = []
    for i, feature in enumerate(features):
        row = {
            "feature": feature,
            "beta_full": float(full["beta"][i]),
            "se_full": float(full["se"][i]),
            "t_full": float(full["t"][i]),
            "p_full": float(full["p"][i]),
        }
        if feature in final_stats:
            beta, t, p = final_stats[feature]
            row.update(beta_final=float(beta), t_final=float(t), p_final=float(p), step=np.nan,
                       status="Mantida no modelo final" if p <= ALPHA else "Mantida (única restante)")
            row["order_score"] = 1000 + abs(float(t))
        else:
            step = next(k for k, (name, _) in enumerate(eliminated, start=1) if name == feature)
            row.update(beta_final=np.nan, t_final=np.nan, p_final=np.nan, step=step,
                       status=f"Eliminada no passo {step} (p = {number(eliminated[step - 1][1], 3)})")
            row["order_score"] = step
        rows.append(row)
    table = pd.DataFrame(rows).set_index("feature")
    table["rank"] = rank_by(table["order_score"])
    notes = [
        f"Modelo completo: {len(features)} variáveis, n = {len(y)}, R² = {number(full['r2'], 3)}, R² ajustado = "
        f"{number(full['adj_r2'], 3)}; {int((table['p_full'] < ALPHA).sum())} coeficiente(s) significativo(s) a 5%.",
        f"Após a eliminação backward restaram {len(remaining)} variável(is) (R² = {number(final['r2'], 3)}, R² ajustado = "
        f"{number(final['adj_r2'], 3)}).",
    ]
    return MethodResult(
        key=METHOD.key,
        table=table.sort_values("rank"),
        score_column="order_score",
        notes=notes,
        extra={"full": full, "final": final, "kept": remaining, "eliminated": eliminated},
    )

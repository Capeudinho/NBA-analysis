"""LASSO regression (L1 regularization): shrinks coefficients and sets some of them exactly to zero."""

import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LassoCV, lasso_path

from ....formatting import number
from .base import Method, MethodResult, rank_by, temporal_cv

SPLITS = 5

METHOD = Method(
    key="lasso",
    label="Regressão LASSO",
    short="LASSO",
    category="Machine Learning (método embutido com regularização)",
    summary="Regressão linear com penalidade L1: quanto maior λ, mais coeficientes vão a exatamente zero. As variáveis "
            "que sobrevivem no λ escolhido por validação cruzada são as selecionadas.",
    score_label="|coeficiente| (unid. do alvo por 1 DP)",
    criteria=(
        ("Variável selecionada", "Coeficiente diferente de zero no λ que minimiza o erro de validação cruzada temporal."),
        ("TOP 1, TOP 5, TOP 10", "Selecionadas por |coeficiente| decrescente; depois as zeradas, pela ordem em que entrariam "
                                 "no modelo ao diminuir λ (caminho do LASSO)."),
        ("Escala", "Variáveis padronizadas: o coeficiente é a variação do alvo (na unidade dele) por 1 desvio-padrão da variável."),
        ("Validação", f"LassoCV com {SPLITS} divisões temporais em janela crescente e 100 valores de λ."),
    ),
    formula="β̂ = argmin<sub>β</sub> { (1/2n)·Σ(yᵢ − β₀ − Σⱼ βⱼxᵢⱼ)² + λ·Σⱼ |βⱼ| }",
    limitations=(
        "Entre variáveis muito correlacionadas, escolhe uma de forma quase arbitrária e zera as outras.",
        "Supõe relação linear; os coeficientes são encolhidos (viesados em direção a zero).",
        "Com poucos jogos, o λ escolhido varia bastante entre amostras (seleção instável).",
    ),
)


def run(context):
    Xz = context.Xz.to_numpy()
    y = context.y.to_numpy(dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        # Explicit λ grid (100 values, log-spaced from the smallest λ that zeroes every coefficient).
        alpha_max = float(np.max(np.abs(Xz.T @ (y - y.mean()))) / len(y)) or 1.0
        grid = np.logspace(np.log10(alpha_max), np.log10(alpha_max * 1e-3), 100)
        model = LassoCV(cv=temporal_cv(len(y), SPLITS), alphas=grid, max_iter=50000,
                        random_state=context.random_state).fit(Xz, y)
        alphas, coefs, _ = lasso_path(Xz, y - y.mean(), alphas=grid, max_iter=50000)
    entry = []
    for j in range(Xz.shape[1]):
        nonzero = np.where(np.abs(coefs[j]) > 1e-10)[0]
        entry.append(float(alphas[nonzero[0]]) if nonzero.size else 0.0)
    coef = model.coef_
    table = pd.DataFrame({"coef": coef, "abs_coef": np.abs(coef), "entry_alpha": entry}, index=context.features)
    table.index.name = "feature"
    table["selected"] = table["abs_coef"] > 1e-10
    order_score = np.where(table["selected"], 1e6 + table["abs_coef"], table["entry_alpha"])
    table["rank"] = rank_by(order_score)
    selected = int(table["selected"].sum())
    return MethodResult(
        key=METHOD.key,
        table=table.sort_values("rank"),
        score_column="abs_coef",
        notes=[f"λ escolhido por validação cruzada temporal: {number(model.alpha_, 4)}; {selected} de {len(table)} "
               "coeficientes diferentes de zero."],
        extra={"alpha": float(model.alpha_), "path_alphas": alphas, "path_coefs": coefs,
               "path_features": list(context.features)},
    )

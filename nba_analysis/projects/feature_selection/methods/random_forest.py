"""Random Forest feature importance (mean decrease in impurity)."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from ....formatting import number
from .base import Method, MethodResult, rank_by

TREES = 500
TREES_FAST = 150
MIN_LEAF = 3
CUMULATIVE = 80.0

METHOD = Method(
    key="random_forest",
    label="Random Forest — importância das variáveis",
    short="Random Forest",
    category="Machine Learning",
    summary="Conjunto de árvores de decisão: a importância de uma variável é quanto ela reduz o erro quadrático, em média, "
            "nas divisões em que é usada. Captura relações não lineares e interações.",
    score_label="Importância (%)",
    criteria=(
        ("TOP 1, TOP 5, TOP 10", "Ordenação decrescente da importância por redução de impureza (MDI), normalizada para somar 100%."),
        ("Núcleo de importância", "Menor grupo de variáveis que acumula 80% da importância total."),
        ("Acima do acaso", "Importância maior que a de uma divisão uniforme (100% / número de variáveis)."),
        ("Configuração", f"{TREES} árvores, max_features = 1/3 das variáveis, min_samples_leaf = {MIN_LEAF}, random_state = 42; "
                         "R² fora da amostra estimado pelas amostras out-of-bag."),
    ),
    formula=(
        "Imp(xⱼ) = (1/T) Σ<sub>árvores</sub> Σ<sub>nós que dividem em xⱼ</sub> (Nₜ/N)·[MSE(t) − (N<sub>e</sub>/Nₜ)MSE(e) − "
        "(N<sub>d</sub>/Nₜ)MSE(d)], normalizada para Σ = 100%"
    ),
    limitations=(
        "A importância por impureza favorece variáveis contínuas com muitos valores possíveis.",
        "Com variáveis correlacionadas a importância se divide entre elas (cada uma parece menos importante).",
        "É calculada nos dados de treino: não garante desempenho fora da amostra (ver importância por permutação).",
    ),
)


def run(context):
    trees = TREES_FAST if context.fast else TREES
    model = RandomForestRegressor(
        n_estimators=trees, max_features=1 / 3, min_samples_leaf=MIN_LEAF, oob_score=True,
        random_state=context.random_state, n_jobs=-1,
    ).fit(context.X, context.y)
    importance = model.feature_importances_ * 100
    per_tree = np.array([tree.feature_importances_ for tree in model.estimators_]) * 100
    table = pd.DataFrame({"importance": importance, "importance_std": per_tree.std(axis=0)}, index=context.features)
    table.index.name = "feature"
    table["rank"] = rank_by(table["importance"])
    table = table.sort_values("rank")
    table["cumulative"] = table["importance"].cumsum()
    table["core"] = (table["cumulative"] - table["importance"]) < CUMULATIVE
    table["above_uniform"] = table["importance"] > 100 / len(table)
    oob = float(model.oob_score_)
    return MethodResult(
        key=METHOD.key,
        table=table,
        score_column="importance",
        notes=[
            f"{int(table['core'].sum())} variáveis concentram 80% da importância; {int(table['above_uniform'].sum())} ficam acima "
            "da divisão uniforme.",
            f"R² out-of-bag da floresta: {number(oob, 3)}" + (
                " (negativo: com estas variáveis a floresta prevê pior que a média — o alvo é pouco previsível)." if oob < 0 else "."),
        ],
        extra={"oob_r2": oob},
    )

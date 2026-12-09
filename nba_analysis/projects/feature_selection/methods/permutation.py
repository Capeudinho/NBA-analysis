"""Permutation importance measured out of sample (time-ordered validation).

Chosen as the extra technique "of our interest": unlike the impurity importance it is computed on games
the model did not see, so it shows which variables really help to predict.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from .base import Method, MethodResult, rank_by, temporal_cv

SPLITS = 3
TREES = 200
TREES_FAST = 100
REPEATS = 10
REPEATS_FAST = 4

METHOD = Method(
    key="permutation",
    label="Importância por permutação",
    short="Permutação",
    category="Machine Learning (técnica extra escolhida pelo grupo)",
    summary="Embaralha os valores de uma variável nos jogos de validação e mede quanto o erro do modelo aumenta. "
            "Se o erro não muda, o modelo não depende daquela variável para prever.",
    score_label="Aumento do MAE (unid. do alvo)",
    criteria=(
        ("TOP 1, TOP 5, TOP 10", "Ordenação decrescente do aumento médio do erro absoluto (MAE) ao embaralhar a variável."),
        ("Variável útil", "Aumento médio do MAE > 0 nos jogos de validação."),
        ("Variável inútil ou prejudicial", "Aumento ≤ 0: embaralhar não piora (ou até melhora) a previsão."),
        ("Validação", f"{SPLITS} divisões temporais em janela crescente (treina em pelo menos metade da temporada e valida "
                      f"nos jogos seguintes), {REPEATS} embaralhamentos por variável; Random Forest de {TREES} árvores."),
    ),
    formula="PIⱼ = (1/K) Σₖ [MAE(modelo; xⱼ embaralhada) − MAE(modelo; dados originais)] nos jogos de validação",
    limitations=(
        "Mais lenta e com variância alta em amostras pequenas (poucos jogos por divisão de validação).",
        "Variáveis correlacionadas se 'cobrem': embaralhar uma não pesa porque a outra carrega a mesma informação.",
        "Depende do modelo usado (aqui, Random Forest).",
    ),
)


def _permutation_increase(model, X_test, y_test, repeats, rng):
    """Same quantity as sklearn's permutation_importance (MAE scoring), but every shuffled copy of a
    variable is predicted in a single call, which is much faster for a forest."""
    X_test = np.asarray(X_test, dtype=float)
    y_test = np.asarray(y_test, dtype=float)
    base = np.mean(np.abs(y_test - model.predict(X_test)))
    n, p = X_test.shape
    increases = np.empty((p, repeats))
    for j in range(p):
        stacked = np.repeat(X_test[None, :, :], repeats, axis=0)
        for r in range(repeats):
            stacked[r, :, j] = X_test[rng.permutation(n), j]
        predictions = model.predict(stacked.reshape(repeats * n, p)).reshape(repeats, n)
        increases[j] = np.mean(np.abs(y_test[None, :] - predictions), axis=1) - base
    return increases.mean(axis=1)


def run(context):
    trees = TREES_FAST if context.fast else TREES
    repeats = REPEATS_FAST if context.fast else REPEATS
    X = context.X
    y = context.y
    rng = np.random.default_rng(context.random_state)
    folds = []
    for train, test in temporal_cv(len(y), SPLITS).split(X):
        model = RandomForestRegressor(
            n_estimators=trees, max_features=1 / 3, min_samples_leaf=3, random_state=context.random_state, n_jobs=-1,
        ).fit(X.iloc[train].to_numpy(), y.iloc[train].to_numpy())
        model.set_params(n_jobs=1)  # many small predictions: thread start-up would dominate
        folds.append(_permutation_increase(model, X.iloc[test], y.iloc[test], repeats, rng))
    folds = np.array(folds)
    table = pd.DataFrame({"increase": folds.mean(axis=0), "increase_std": folds.std(axis=0),
                          "folds_positive": (folds > 0).sum(axis=0)}, index=context.features)
    table.index.name = "feature"
    table["useful"] = table["increase"] > 0
    table["rank"] = rank_by(table["increase"])
    return MethodResult(
        key=METHOD.key,
        table=table.sort_values("rank"),
        score_column="increase",
        notes=[f"{int(table['useful'].sum())} de {len(table)} variáveis pioram a previsão quando embaralhadas (contribuição "
               "positiva fora da amostra)."],
    )

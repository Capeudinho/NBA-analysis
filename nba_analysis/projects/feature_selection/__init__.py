"""Projeto 3 — feature selection (choice of independent variables for a target)."""

from ..base import Project, nav
from .routes import bp

PROJECT = Project(
    number=3,
    slug="feature_selection",
    title="Seleção de variáveis",
    summary="Quais variáveis independentes usar para prever cada alvo, time a time.",
    description=(
        "Para qualquer um dos 30 times e qualquer estatística alvo: Pearson, Spearman, valor-p, VIF, informação mútua, "
        "Random Forest, permutação e LASSO como módulos independentes, ranking híbrido, seleção definitiva, diagnóstico "
        "de problemas (vazamento, multicolinearidade, overfitting…) e comparação entre times."
    ),
    overview_endpoint="feature_selection.overview",
    blueprint=bp,
    nav=nav(
        ("Introdução", [("feature_selection.overview", "0", "Contextualização e preparação")]),
        (
            "Seleção de variáveis",
            [
                ("feature_selection.explorer", "1", "Rankings por time e alvo"),
                ("feature_selection.methods_page", "2", "Critérios de cada técnica"),
            ],
        ),
        (
            "Qualidade da seleção",
            [
                ("feature_selection.diagnostics", "3", "Problemas e tratamento"),
                ("feature_selection.teams", "4", "Comparação entre times"),
            ],
        ),
        ("Conclusões", [("feature_selection.report", "5", "Relatório técnico")]),
    ),
    highlights=("8 técnicas", "Ranking híbrido", "Qualquer time", "Vazamento e overfitting"),
)

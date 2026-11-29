"""Projeto 2 — clustering analysis."""

from ..base import Project, nav
from .routes import bp

PROJECT = Project(
    number=2,
    slug="clustering",
    title="Clustering",
    summary="Descoberta de perfis de jogos e de equipes com algoritmos de agrupamento.",
    description=(
        "K-Means, agrupamento hierárquico, DBSCAN, GMM e clustering espectral aplicados às sete estatísticas: "
        "jogos de Knicks e Suns (Partes 1 e 2) e todos os times da liga (Parte 3), com silhouette, comparação "
        "entre algoritmos e a teoria de cada método."
    ),
    overview_endpoint="clustering.overview",
    blueprint=bp,
    nav=nav(
        ("Introdução", [("clustering.overview", "0", "Visão geral e preparação")]),
        (
            "Parte 1 · K-Means (Knicks e Suns)",
            [
                ("clustering.kmeans", "1.1", "Agrupamento K-Means"),
                ("clustering.kmeans_theory", "1.2", "Teoria do K-Means"),
            ],
        ),
        (
            "Parte 2 · Outros algoritmos",
            [
                ("clustering.algorithms", "2.1", "Hierárquico, DBSCAN, GMM e espectral"),
                ("clustering.comparison", "2.2", "Comparação dos algoritmos"),
                ("clustering.algorithms_theory", "2.3", "Teoria dos algoritmos"),
            ],
        ),
        (
            "Parte 3 · Todos os times",
            [
                ("clustering.league", "3.1", "Agrupamento das equipes"),
                ("clustering.league_comparison", "3.2", "Comparação na liga"),
            ],
        ),
        ("Conclusões", [("clustering.answers", "4", "Respostas e síntese")]),
    ),
    highlights=("K-Means", "Hierárquico, DBSCAN, GMM, espectral", "Silhouette", "Todos os times"),
)

"""Projeto 1 — exploratory analysis and data quality."""

from ..base import Project, nav
from .routes import bp

PROJECT = Project(
    number=1,
    slug="exploratory",
    title="Análise exploratória",
    summary="Estrutura da base, qualidade dos dados e estatística descritiva univariada.",
    description=(
        "Dicionário de dados, tratamento da base, valores especiais, ausentes e outliers, e as medidas "
        "descritivas (tendência central, dispersão, assimetria, CV e IQR) das sete estatísticas dos dois times."
    ),
    overview_endpoint="exploratory.overview",
    blueprint=bp,
    nav=nav(
        ("Introdução", [("exploratory.overview", "0", "Visão geral")]),
        (
            "Base de dados",
            [
                ("exploratory.dataset", "1", "Estrutura e tratamento"),
                ("exploratory.dictionary", "2", "Dicionário de dados"),
            ],
        ),
        (
            "Qualidade dos dados",
            [
                ("exploratory.special", "3.1", "Valores especiais e consistência"),
                ("exploratory.missing_values", "3.2", "Valores ausentes"),
                ("exploratory.outliers_page", "3.3", "Outliers e inconsistências"),
            ],
        ),
        (
            "Estatística descritiva",
            [
                ("exploratory.descriptive", "4.1", "Medidas, boxplot e barras"),
                ("exploratory.skewness", "4.2", "Assimetria"),
                ("exploratory.cv", "4.3", "Coeficiente de variação"),
                ("exploratory.iqr", "4.4", "Intervalo interquartil"),
            ],
        ),
        ("Conclusões", [("exploratory.synthesis", "5", "Síntese e interpretação")]),
    ),
    highlights=("Dicionário de dados", "Qualidade e outliers", "Estatística descritiva"),
)

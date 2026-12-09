"""Hybrid ranking: combines the positions given by the chosen methods (Borda count / mean rank)."""

import numpy as np
import pandas as pd

from .base import Method

TOP_VOTE = 5

METHOD = Method(
    key="hybrid",
    label="Ranking híbrido",
    short="Híbrido",
    category="Método híbrido",
    summary="Combina os rankings dos métodos escolhidos pelo usuário: a variável que aparece consistentemente nas primeiras "
            "posições, em métodos de naturezas diferentes, fica à frente.",
    score_label="Posição média",
    criteria=(
        ("Escore híbrido", "Média das posições da variável nos métodos escolhidos (contagem de Borda); menor é melhor."),
        ("Desempate", f"1º: em quantos métodos a variável está no TOP {TOP_VOTE}; 2º: melhor posição obtida em algum método."),
        ("TOP 1, TOP 5, TOP 10", "Ordenação crescente da posição média, com os desempates acima."),
        ("Consenso", f"Variáveis no TOP {TOP_VOTE} de pelo menos metade dos métodos escolhidos."),
    ),
    formula="H(xⱼ) = (1/M) Σ<sub>m=1..M</sub> posiçãoₘ(xⱼ); &nbsp; votosⱼ = #{m : posiçãoₘ(xⱼ) ≤ 5}",
    limitations=(
        "Dá o mesmo peso a todos os métodos escolhidos, mesmo que alguns sejam parecidos entre si (Pearson e Spearman).",
        "Posições não dizem quanto uma variável é melhor que a seguinte.",
        "Herda a redundância dos métodos univariados: por isso a seleção definitiva aplica filtros de redundância e VIF.",
    ),
)


def combine(results, keys):
    keys = [k for k in keys if k in results]
    ranks = pd.DataFrame({k: results[k].table["rank"] for k in keys})
    table = pd.DataFrame(index=ranks.index)
    table["mean_rank"] = ranks.mean(axis=1)
    table["votes"] = (ranks <= TOP_VOTE).sum(axis=1)
    table["best_rank"] = ranks.min(axis=1)
    table["worst_rank"] = ranks.max(axis=1)
    order = np.lexsort((table["best_rank"].to_numpy(), -table["votes"].to_numpy(), table["mean_rank"].to_numpy()))
    positions = np.empty(len(table), dtype=int)
    positions[order] = np.arange(1, len(table) + 1)
    table["rank"] = positions
    table["consensus"] = table["votes"] >= max(1, int(np.ceil(len(keys) / 2)))
    table.index.name = "feature"
    return table.sort_values("rank"), ranks.loc[table.sort_values("rank").index]

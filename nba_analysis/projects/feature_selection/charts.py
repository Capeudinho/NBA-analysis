"""Plotly figures of the feature-selection project (titles, labelled axes with units and legends)."""

import numpy as np
import plotly.graph_objects as go

from ...formatting import number
from ...plotting import GRID, INK, MUTED, layout
from .methods import METHODS

TOP_COLOR = "#2a78d6"
REST_COLOR = "#c9c8c2"
NEGATIVE_COLOR = "#e34948"
METHOD_COLORS = {
    "pearson": "#2a78d6",
    "spearman": "#1baf7a",
    "significance": "#6250d6",
    "vif": "#8a8984",
    "mutual_info": "#eda100",
    "random_forest": "#008300",
    "permutation": "#e87ba4",
    "lasso": "#e34948",
}
METHOD_SYMBOLS = {
    "pearson": "circle", "spearman": "diamond", "significance": "square", "vif": "x",
    "mutual_info": "triangle-up", "random_forest": "star", "permutation": "triangle-down", "lasso": "cross",
}


def _height(n, base=160, per=26, minimum=360):
    return max(minimum, base + per * n)


def consistency_chart(ranks, hybrid_table, labels, limit=15):
    """Dot plot: position of each variable in each chosen method, plus the hybrid mean position."""
    order = list(hybrid_table.index[:limit])
    names = [labels[f] for f in order]
    fig = go.Figure()
    for key in ranks.columns:
        fig.add_trace(go.Scatter(
            x=ranks.loc[order, key], y=names, mode="markers", name=METHODS[key].short,
            marker={"color": METHOD_COLORS[key], "symbol": METHOD_SYMBOLS[key], "size": 10, "line": {"color": "#ffffff", "width": 1}},
            hovertemplate="%{y}: posição %{x}<extra>" + METHODS[key].short + "</extra>",
        ))
    fig.add_trace(go.Scatter(
        x=hybrid_table.loc[order, "mean_rank"], y=names, mode="markers", name="Posição média (híbrido)",
        marker={"color": INK, "symbol": "line-ns", "size": 22, "line": {"width": 3, "color": INK}},
        hovertemplate="%{y}: posição média %{x:.2f}<extra>Híbrido</extra>",
    ))
    fig.add_vrect(x0=0.5, x1=5.5, fillcolor="#e5eefb", opacity=0.5, line_width=0, layer="below")
    layout(fig, f"Posição de cada variável em cada método (TOP {limit} do ranking híbrido)",
           x_title="Posição no ranking do método (1 = mais importante)", y_title="Variável independente",
           height=_height(len(order), 220), subtitle="Faixa azul = TOP 5; o traço preto é a posição média usada no ranking híbrido",
           legend_rows=2)
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0, max(ranks.max().max(), 6) + 1])
    return fig


def rank_heatmap(ranks, hybrid_table, labels, limit=None):
    order = list(hybrid_table.index[:limit] if limit else hybrid_table.index)
    keys = list(ranks.columns)
    z = ranks.loc[order, keys].to_numpy(dtype=float)
    fig = go.Figure(go.Heatmap(
        z=z, x=[METHODS[k].short for k in keys], y=[labels[f] for f in order], text=z.astype(int), texttemplate="%{text}",
        colorscale=[[0, "#1f5fae"], [0.25, "#9cc3ef"], [1, "#f7f7f5"]], zmin=1, zmax=max(10, z.max()),
        colorbar={"title": {"text": "Posição"}}, name="Posição",
        hovertemplate="%{y} — %{x}: posição %{z:.0f}<extra></extra>",
    ))
    layout(fig, "Mapa de posições por método", x_title="Método", y_title="Variável (ordem do ranking híbrido)",
           height=_height(len(order), 200, 22), subtitle="Quanto mais escuro, mais perto do topo")
    fig.update_yaxes(autorange="reversed")
    return fig


def method_bar(result, method, labels, top, limit=20):
    table = result.table.sort_values("rank").head(limit)
    names = [labels[f] for f in table.index]
    key = method.key
    signed = {"pearson": "r", "spearman": "rho", "lasso": "coef"}.get(key)
    values = table[signed] if signed else table[result.score_column]
    colors = []
    for position, value in zip(table["rank"], values):
        if position <= top:
            colors.append(NEGATIVE_COLOR if (signed and value < 0) else TOP_COLOR)
        else:
            colors.append(REST_COLOR)
    error = None
    if key == "pearson":
        error = {"type": "data", "symmetric": False, "array": (table["ci_high"] - table["r"]).to_numpy(),
                 "arrayminus": (table["r"] - table["ci_low"]).to_numpy(), "color": "#7a7974", "thickness": 1.2}
    elif key == "random_forest":
        error = {"type": "data", "array": table["importance_std"].to_numpy() / np.sqrt(500), "color": "#7a7974"}
    elif key == "permutation":
        error = {"type": "data", "array": table["increase_std"].to_numpy(), "color": "#7a7974"}
    x_title = {
        "pearson": "r de Pearson (−1 a 1), com IC de 95%",
        "spearman": "ρ de Spearman (−1 a 1)",
        "significance": "Ordem de permanência no modelo (maior = mais importante)",
        "vif": "VIF inicial (escala log; menor = menos redundante)",
        "mutual_info": "Informação mútua (nats)",
        "random_forest": "Importância (% da redução total de impureza)",
        "permutation": "Aumento do erro absoluto médio ao embaralhar (unidades do alvo)",
        "lasso": "Coeficiente padronizado (unidades do alvo por 1 DP da variável)",
    }[key]
    if key == "significance":
        values = table["t_final"].abs().fillna(0)
        x_title = "|t| no modelo final (0 = eliminada na eliminação backward)"
    fig = go.Figure(go.Bar(
        x=values, y=names, orientation="h", marker={"color": colors, "cornerradius": 3}, error_x=error,
        name=f"TOP {top}" , hovertemplate="%{y}: %{x:.3f}<extra></extra>",
    ))
    fig.add_trace(go.Bar(x=[None], y=[None], marker={"color": REST_COLOR}, name="Fora do TOP", orientation="h"))
    if signed:
        fig.add_trace(go.Bar(x=[None], y=[None], marker={"color": NEGATIVE_COLOR}, name=f"TOP {top}, relação negativa", orientation="h"))
    if key == "vif":
        fig.update_xaxes(type="log")
        for value, dash in ((5, "dot"), (10, "dash")):
            fig.add_vline(x=value, line={"color": INK, "dash": dash, "width": 1})
    if signed:
        fig.add_vline(x=0, line={"color": INK, "width": 1})
    layout(fig, f"{method.label}: variáveis ordenadas pelo critério do método", x_title=x_title, y_title="Variável independente",
           height=_height(len(names), 200), subtitle=f"Azul = TOP {top}; ordenação = posição no ranking do método", legend_rows=1)
    fig.update_yaxes(autorange="reversed")
    return fig


def lasso_path_chart(result, labels, selected_alpha):
    alphas = result.extra["path_alphas"]
    coefs = result.extra["path_coefs"]
    fig = go.Figure()
    order = list(result.table.sort_values("rank").index)
    features = result.extra["path_features"]  # row order of path_coefs
    palette = ["#2a78d6", "#1baf7a", "#6250d6", "#e34948", "#eda100", "#e87ba4", "#008300"]
    for position, feature in enumerate(order):
        j = features.index(feature)
        highlight = position < 7
        fig.add_trace(go.Scatter(
            x=np.log10(alphas), y=coefs[j], mode="lines", name=labels[feature] if highlight else None,
            showlegend=highlight, line={"color": palette[position] if highlight else "#d5d4cf", "width": 2 if highlight else 1},
            hovertemplate=labels[feature] + ": %{y:.3f}<extra></extra>",
        ))
    fig.add_vline(x=np.log10(selected_alpha), line={"color": INK, "dash": "dash", "width": 1.5})
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line={"color": INK, "dash": "dash"},
                             name=f"λ escolhido = {number(selected_alpha, 3)}"))
    layout(fig, "Caminho do LASSO: coeficientes conforme λ diminui", x_title="log₁₀(λ) — penalidade alta à esquerda, baixa à direita",
           y_title="Coeficiente (unidades do alvo por 1 DP)", height=460,
           subtitle="Variáveis que 'entram' cedo (λ alto) são as mais fortes; cinza = demais variáveis", legend_rows=3)
    fig.update_xaxes(autorange="reversed")
    return fig


def relation_scatter(frame, feature, label, target_label, unit):
    x = frame.X[feature].to_numpy(dtype=float)
    y = frame.y.to_numpy(dtype=float)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="markers", name="Jogos", marker={"color": "rgba(42,120,214,0.6)", "size": 8},
                             customdata=np.column_stack([frame.meta["matchup"], frame.meta["game_date"].dt.strftime("%d/%m/%Y")]),
                             hovertemplate="%{customdata[0]} — %{customdata[1]}<br>x = %{x:.2f}<br>y = %{y:.2f}<extra></extra>"))
    if np.std(x) > 0:
        slope, intercept = np.polyfit(x, y, 1)
        grid = np.linspace(x.min(), x.max(), 50)
        r = np.corrcoef(x, y)[0, 1]
        fig.add_trace(go.Scatter(x=grid, y=slope * grid + intercept, mode="lines", name=f"Reta de mínimos quadrados (r = {number(r)})",
                                 line={"color": INK, "width": 2}))
    layout(fig, f"{label} × {target_label}", x_title=label, y_title=f"{target_label} ({unit})", height=420,
           subtitle="Cada ponto é um jogo do time escolhido", legend_rows=1)
    return fig


def evaluation_chart(rows, unit):
    labels = [r["label"] for r in rows]
    colors = [{"baseline": "#8a8984", "method": "#9cc3ef", "hybrid": "#6250d6", "final": "#1baf7a", "all": "#e34948"}[r["kind"]] for r in rows]
    fig = go.Figure(go.Bar(
        x=[r["mae"] for r in rows], y=labels, orientation="h", marker={"color": colors, "cornerradius": 3},
        text=[f"R² {number(r['r2'])}" for r in rows], textposition="outside", name="MAE fora da amostra", showlegend=False,
        hovertemplate="%{y}<br>MAE = %{x:.2f}<extra></extra>",
    ))
    baseline = rows[0]["mae"]
    fig.add_vline(x=baseline, line={"color": INK, "dash": "dot", "width": 1})
    for name, color in (("Referência (sem variáveis)", "#8a8984"), ("TOP N de um método", "#9cc3ef"), ("TOP N híbrido", "#6250d6"),
                        ("Seleção definitiva", "#1baf7a"), ("Todas as variáveis", "#e34948")):
        fig.add_trace(go.Bar(x=[None], y=[None], marker={"color": color}, name=name, orientation="h"))
    layout(fig, "Erro de previsão fora da amostra de cada conjunto de variáveis", x_title=f"Erro absoluto médio — MAE ({unit})",
           y_title="Conjunto de variáveis", height=_height(len(rows), 220, 30),
           subtitle="Ridge (α = 1) treinado em jogos anteriores e testado nos seguintes; menor MAE é melhor", legend_rows=2)
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0, max(r["mae"] for r in rows) * 1.25])
    return fig


def complexity_chart(curve, labels):
    k = [row["k"] for row in curve]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=k, y=[row["r2_train"] for row in curve], mode="lines+markers", name="R² no treino (mesmos jogos)",
                             line={"color": "#e34948", "width": 2.5}, marker={"size": 8}))
    fig.add_trace(go.Scatter(x=k, y=[row["r2_cv"] for row in curve], mode="lines+markers", name="R² fora da amostra (jogos futuros)",
                             line={"color": "#1baf7a", "width": 2.5}, marker={"size": 8, "symbol": "diamond"},
                             customdata=[labels[row["feature"]] for row in curve],
                             hovertemplate="%{x} variáveis (última: %{customdata})<br>R² = %{y:.3f}<extra></extra>"))
    fig.add_hline(y=0, line={"color": INK, "width": 1})
    layout(fig, "Curva de complexidade: overfitting ao adicionar variáveis", x_title="Número de variáveis (na ordem do ranking híbrido)",
           y_title="R² (proporção da variância explicada)", height=420,
           subtitle="Distância crescente entre as curvas = o modelo decora o treino em vez de generalizar", legend_rows=1)
    return fig


def stability_chart(table, labels, limit=12):
    data = table.head(limit)
    names = [labels[f] for f in data.index]
    fig = go.Figure(go.Bar(x=data["mean"], y=names, orientation="h", name="Média dos três métodos",
                           marker={"color": "#9cc3ef", "cornerradius": 3}, hovertemplate="%{y}: %{x:.0f}%<extra></extra>"))
    for key in ("spearman", "lasso", "random_forest"):
        fig.add_trace(go.Scatter(x=data[key], y=names, mode="markers", name=METHODS[key].short,
                                 marker={"color": METHOD_COLORS[key], "symbol": METHOD_SYMBOLS[key], "size": 10}))
    fig.add_vline(x=50, line={"color": INK, "dash": "dot", "width": 1})
    layout(fig, "Estabilidade: frequência no TOP 5 em reamostragens bootstrap", x_title="Reamostragens com a variável no TOP 5 (%)",
           y_title="Variável independente", height=_height(len(names), 200), legend_rows=1,
           subtitle="Abaixo de 50% (pontilhado), a variável entra e sai do TOP 5 conforme os jogos sorteados")
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0, 105])
    return fig


def correlation_matrix(X, labels):
    corr = X.corr().to_numpy()
    names = [labels[f] for f in X.columns]
    fig = go.Figure(go.Heatmap(
        z=corr, x=names, y=names, zmin=-1, zmax=1, colorscale=[[0, "#c4314b"], [0.5, "#f5f4f0"], [1, "#2a78d6"]],
        colorbar={"title": {"text": "r"}}, name="Correlação", hovertemplate="%{y} × %{x}: r = %{z:.2f}<extra></extra>",
    ))
    layout(fig, "Correlação entre as variáveis independentes (redundância)", x_title="Variável", y_title="Variável",
           height=_height(len(names), 240, 24, 520), subtitle="Quadrados azul-escuros ou vermelho-escuros fora da diagonal = pares redundantes")
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(tickangle=-60, tickfont={"size": 10})
    fig.update_yaxes(tickfont={"size": 10})
    return fig


def cross_team_heatmap(cross, highlight, limit=14):
    features = list(cross["frequency"].index[:limit])
    teams = sorted(cross["tops"], key=lambda t: cross["teams"][t])
    z, text = [], []
    for team in teams:
        top = cross["tops"][team]
        z.append([(len(top) - top.index(f)) if f in top else 0 for f in features])
        text.append([str(top.index(f) + 1) if f in top else "" for f in features])
    fig = go.Figure(go.Heatmap(
        z=z, x=[cross["labels"][f] for f in features], y=[f"{cross['teams'][t]} ({t})" for t in teams], text=text,
        texttemplate="%{text}", colorscale=[[0, "#ffffff"], [1, "#1f5fae"]], showscale=False, name="Posição",
        hovertemplate="%{y} — %{x}: posição %{text}<extra></extra>",
    ))
    for i, team in enumerate(teams):
        if team in highlight:
            fig.add_hrect(y0=i - 0.5, y1=i + 0.5, line={"color": "#eb6834", "width": 2}, fillcolor="rgba(0,0,0,0)")
    layout(fig, "TOP 5 do ranking híbrido de cada time", x_title="Variável (mais frequentes à esquerda)",
           y_title="Time", height=900,
           subtitle=f"Colunas = as {limit} variáveis mais frequentes; número = posição no TOP 5 do time; contorno laranja = time escolhido",
           has_x_title=True)
    fig.update_xaxes(tickangle=-45, tickfont={"size": 10}, side="bottom")
    fig.update_yaxes(autorange="reversed", tickfont={"size": 10})
    return fig


def frequency_chart(cross, limit=15):
    data = cross["frequency"].head(limit)
    fig = go.Figure(go.Bar(
        x=data.to_numpy(), y=[cross["labels"][f] for f in data.index], orientation="h", name="Times com a variável no TOP 5",
        marker={"color": TOP_COLOR, "cornerradius": 3}, text=data.to_numpy(), textposition="outside",
        hovertemplate="%{y}: %{x} times<extra></extra>",
    ))
    layout(fig, "Em quantos times cada variável aparece no TOP 5", x_title="Número de times (de 30)", y_title="Variável",
           height=_height(len(data), 200), subtitle="Variáveis comuns a muitos times são sinais gerais; as raras são específicas de um time")
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0, 32], gridcolor=GRID)
    return fig


def removed_summary_chart(stages):
    names = list(stages)
    fig = go.Figure(go.Bar(x=names, y=[stages[n] for n in names], marker={"color": ["#8a8984", "#e34948", "#eda100", "#6250d6", "#1baf7a"][: len(names)], "cornerradius": 4},
                           text=[stages[n] for n in names], textposition="outside", name="Variáveis",
                           hovertemplate="%{x}: %{y}<extra></extra>"))
    layout(fig, "Do conjunto inicial ao conjunto de candidatas", x_title="Etapa", y_title="Nº de variáveis", height=360,
           subtitle="Variáveis restantes após cada tratamento")
    fig.update_traces(textfont={"color": MUTED})
    return fig

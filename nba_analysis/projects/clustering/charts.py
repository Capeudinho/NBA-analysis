"""Plotly figures of the clustering project (titles, labelled axes with units and legends)."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.cluster.hierarchy import dendrogram

from ... import config
from ...formatting import number
from ...plotting import GRID, INK, MUTED, layout, rgba
from .algorithms import ALGORITHMS, REQUIRED_K, run
from .datasets import DATASETS, get_frame
from .profiling import cluster_name

# Validated order (dataviz palette check): never adjacent red/green, distinct from team blue/orange.
CLUSTER_COLORS = ["#1baf7a", "#6250d6", "#e34948", "#eda100", "#e87ba4", "#008300"]
CLUSTER_SYMBOLS = ["circle", "diamond", "square", "triangle-up", "cross", "star"]
NOISE_COLOR = "#8a8984"


def cluster_color(cluster):
    return NOISE_COLOR if cluster < 0 else CLUSTER_COLORS[cluster % len(CLUSTER_COLORS)]


def cluster_symbol(cluster):
    return "x-thin-open" if cluster < 0 else CLUSTER_SYMBOLS[cluster % len(CLUSTER_SYMBOLS)]


def _ids(result):
    return result.cluster_ids + ([-1] if result.noise else [])


def _unit(variable):
    return config.ANALYSIS_VARIABLES[variable]["unit"]


def _var_label(variable):
    return config.ANALYSIS_VARIABLES[variable]["label"]


def _axis(variable, team_level):
    meta = config.ANALYSIS_VARIABLES[variable]
    return f"{meta['label']} ({'média de ' if team_level else ''}{meta['unit']})"


def _hover_columns(frame, team_level):
    if team_level:
        return np.column_stack([frame["label"], frame["team"]])
    return np.column_stack([frame["label"], np.where(frame["win"] == 1, "Vitória", "Derrota")])


# ----------------------------------------------------------------------------
# Scatter plots
# ----------------------------------------------------------------------------

def scatter(result, x_var, y_var, team=None, names=None):
    frame = get_frame(result.dataset_key)
    dataset = DATASETS[result.dataset_key]
    team_level = dataset.is_team_level
    mask_team = np.ones(len(frame), dtype=bool)
    if team in config.TEAM_CODES and not team_level:
        mask_team = (frame["team"] == team).to_numpy()
    fig = go.Figure()
    for cluster in _ids(result):
        mask = (result.labels == cluster) & mask_team
        if not mask.any():
            continue
        part = frame[mask]
        label = cluster_name(cluster) + (f" — {names[cluster]['title']}" if names and cluster in names else "")
        fig.add_trace(
            go.Scatter(
                x=part[x_var], y=part[y_var], mode="markers+text" if team_level else "markers",
                text=part["team"] if team_level else None, textposition="top center",
                textfont={"size": 10, "color": MUTED},
                name=label,
                marker={"color": cluster_color(cluster), "symbol": cluster_symbol(cluster), "size": 11 if team_level else 8,
                        "line": {"color": "#ffffff", "width": 1}, "opacity": 0.9},
                customdata=_hover_columns(part, team_level),
                hovertemplate="%{customdata[0]}<br>" + f"{_var_label(x_var)}: %{{x:.2f}}<br>{_var_label(y_var)}: %{{y:.2f}}"
                + ("<br>%{customdata[1]}" if not team_level else "") + f"<extra>{cluster_name(cluster)}</extra>",
            )
        )
    centers_x, centers_y, texts = [], [], []
    for cluster in result.cluster_ids:
        members = frame[result.labels == cluster]
        centers_x.append(members[x_var].mean())
        centers_y.append(members[y_var].mean())
        texts.append(cluster_name(cluster))
    if centers_x:
        fig.add_trace(
            go.Scatter(
                x=centers_x, y=centers_y, mode="markers", name="Centroide (média do cluster)",
                marker={"symbol": "x", "size": 16, "color": INK, "line": {"color": "#ffffff", "width": 2}},
                text=texts, hovertemplate="%{text}<br>Centroide: (%{x:.2f}; %{y:.2f})<extra></extra>",
            )
        )
    corr = float(np.corrcoef(frame.loc[mask_team, x_var], frame.loc[mask_team, y_var])[0, 1])
    layout(
        fig,
        f"{_var_label(x_var)} × {_var_label(y_var)} por cluster",
        x_title=_axis(x_var, team_level), y_title=_axis(y_var, team_level), height=560,
        subtitle=f"Cada ponto é um {dataset.unit_singular}; correlação de Pearson entre as variáveis: r = {number(corr)}",
        legend_rows=max(2, len(_ids(result)) // 2 + 1),
    )
    return fig


def pca_scatter(result, names=None):
    frame = get_frame(result.dataset_key)
    team_level = DATASETS[result.dataset_key].is_team_level
    Z = result.Z
    if Z.shape[1] < 2:
        return None
    centered = Z - Z.mean(axis=0)
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    coords = centered @ vt[:2].T
    explained = singular**2 / (singular**2).sum()
    fig = go.Figure()
    for cluster in _ids(result):
        mask = result.labels == cluster
        part = frame[mask]
        label = cluster_name(cluster) + (f" — {names[cluster]['title']}" if names and cluster in names else "")
        fig.add_trace(
            go.Scatter(
                x=coords[mask, 0], y=coords[mask, 1], mode="markers+text" if team_level else "markers",
                text=part["team"] if team_level else None, textposition="top center", textfont={"size": 10, "color": MUTED},
                name=label,
                marker={"color": cluster_color(cluster), "symbol": cluster_symbol(cluster), "size": 11 if team_level else 8,
                        "line": {"color": "#ffffff", "width": 1}},
                customdata=part[["label"]].to_numpy(),
                hovertemplate="%{customdata[0]}<extra>" + cluster_name(cluster) + "</extra>",
            )
        )
    layout(
        fig, "Projeção nos 2 primeiros componentes principais",
        x_title=f"Componente principal 1 ({number(explained[0] * 100)}% da variância)",
        y_title=f"Componente principal 2 ({number(explained[1] * 100)}% da variância)",
        height=560, subtitle="Variáveis padronizadas usadas no agrupamento; eixos adimensionais",
        legend_rows=max(2, len(_ids(result)) // 2 + 1),
    )
    return fig


# ----------------------------------------------------------------------------
# Distribution charts
# ----------------------------------------------------------------------------

def boxplot(result, variable, describe_rows):
    fig = go.Figure()
    frame = get_frame(result.dataset_key)
    team_level = DATASETS[result.dataset_key].is_team_level
    for row in describe_rows:
        cluster = row["cluster"]
        values = frame.loc[result.labels == cluster, variable]
        color = cluster_color(cluster)
        fig.add_trace(
            go.Box(
                y=values, name=cluster_name(cluster), marker_color=color, fillcolor=rgba(color, 0.2),
                line={"color": color, "width": 2}, boxmean=True, boxpoints="outliers",
                hovertemplate="%{y:.2f}<extra>" + cluster_name(cluster) + "</extra>",
            )
        )
    fig.add_hline(y=frame[variable].mean(), line={"color": INK, "dash": "dot", "width": 1})
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line={"color": INK, "dash": "dot"}, name="Média geral"))
    layout(
        fig, f"Boxplot de {_var_label(variable).lower()} por cluster",
        x_title="Cluster", y_title=_axis(variable, team_level), height=480,
        subtitle="Caixa = Q1 a Q3; linha = mediana; tracejado na caixa = média; pontos = outliers (1,5 × IQR)",
        legend_rows=2,
    )
    return fig


def histogram(result, variable):
    frame = get_frame(result.dataset_key)
    team_level = DATASETS[result.dataset_key].is_team_level
    values = frame[variable].to_numpy(dtype=float)
    q1, q3 = np.percentile(values, [25, 75])
    width = 2 * (q3 - q1) / np.cbrt(len(values)) if q3 > q1 else 1
    size = max(1.0 if not team_level else 0.25, float(np.round(width, 0 if not team_level else 2)))
    fig = go.Figure()
    for cluster in _ids(result):
        part = values[result.labels == cluster]
        fig.add_trace(
            go.Histogram(
                x=part, name=cluster_name(cluster), marker={"color": cluster_color(cluster), "line": {"color": "#ffffff", "width": 1}},
                xbins={"start": np.floor(values.min()) - (0.5 if not team_level else 0), "end": values.max() + size, "size": size},
                hovertemplate="Classe: %{x}<br>Quantidade: %{y}<extra>" + cluster_name(cluster) + "</extra>",
            )
        )
    dataset = DATASETS[result.dataset_key]
    layout(
        fig, f"Distribuição de {_var_label(variable).lower()} por cluster",
        x_title=_axis(variable, team_level), y_title=f"Nº de {dataset.unit_plural}", height=440,
        subtitle=f"Barras empilhadas; classes de largura {number(size, 0 if not team_level else 2)}",
        legend_rows=2,
    )
    fig.update_layout(barmode="stack", bargap=0.04)
    return fig


def radar(result, rows, names=None):
    labels = [config.ANALYSIS_VARIABLES[v]["abbr"] for v in config.VARIABLE_KEYS]
    fig = go.Figure()
    values_all = []
    for row in rows:
        values = [row["z"][v] for v in config.VARIABLE_KEYS]
        values_all += values
        cluster = row["cluster"]
        label = cluster_name(cluster) + (f" — {names[cluster]['title']}" if names and cluster in names else "")
        fig.add_trace(
            go.Scatterpolar(
                r=values + values[:1], theta=labels + labels[:1], name=label, mode="lines+markers",
                line={"color": cluster_color(cluster), "width": 2.5},
                marker={"symbol": cluster_symbol(cluster), "size": 8},
                fill="toself", fillcolor=rgba(cluster_color(cluster), 0.08),
                hovertemplate="%{theta}: z = %{r:.2f}<extra>" + cluster_name(cluster) + "</extra>",
            )
        )
    limit = max(1.0, float(np.ceil(max(abs(v) for v in values_all) * 2) / 2)) if values_all else 1.0
    layout(
        fig, "Perfil estatístico dos clusters (radar)", height=560,
        subtitle="Média de cada variável no cluster em z-score (desvios-padrão em relação à média geral; 0 = média)",
        legend_rows=max(2, len(rows) // 2 + 1), has_x_title=False,
    )
    fig.update_layout(
        polar={
            "radialaxis": {"range": [-limit, limit], "tickformat": ".1f", "dtick": 0.5, "gridcolor": GRID,
                           "angle": 90 + 180 / len(labels), "tickangle": 90 + 180 / len(labels),
                           "tickfont": {"size": 10, "color": MUTED}},
            "angularaxis": {"gridcolor": GRID, "rotation": 90, "direction": "clockwise"},
            "bgcolor": "#ffffff",
        }
    )
    return fig


# ----------------------------------------------------------------------------
# Season evolution and sizes
# ----------------------------------------------------------------------------

def evolution_line(result, evolution, team=None):
    fig = go.Figure()
    dataset = DATASETS[result.dataset_key]
    team_level = evolution["mode"] == "teams"
    for cluster, values in evolution["series"].items():
        extra = {}
        if team_level:
            extra["customdata"] = np.array(evolution["teams_by_month"][cluster]).reshape(-1, 1)
            hover = "%{x}: %{y} times<br>%{customdata[0]}"
        else:
            hover = "%{x}: %{y:.1f}% dos jogos"
        fig.add_trace(
            go.Scatter(
                x=evolution["months"], y=values, mode="lines+markers", name=cluster_name(cluster),
                line={"color": cluster_color(cluster), "width": 2.5},
                marker={"symbol": cluster_symbol(cluster), "size": 9},
                hovertemplate=hover + "<extra>" + cluster_name(cluster) + "</extra>",
                **extra,
            )
        )
    if team_level:
        title = "Evolução dos clusters ao longo da temporada (times por mês)"
        subtitle = "Perfil mensal de cada time atribuído ao centroide mais próximo"
        y_title = "Nº de times no cluster"
    else:
        who = config.TEAMS[team]["name"] if team in config.TEAM_CODES else dataset.short
        title = "Evolução dos clusters ao longo da temporada"
        subtitle = f"Participação de cada cluster entre os jogos do mês — {who}"
        y_title = "Jogos do mês no cluster (%)"
    layout(fig, title, x_title="Mês da temporada 2025-26", y_title=y_title, height=440, subtitle=subtitle, legend_rows=2)
    return fig


def sizes_bar(result, rows):
    dataset = DATASETS[result.dataset_key]
    fig = go.Figure()
    names = [cluster_name(r["cluster"]) for r in rows]
    if result.dataset_key == "group_games":
        for team in config.TEAM_CODES:
            fig.add_trace(
                go.Bar(
                    x=names, y=[r["team_counts"][team] for r in rows], name=config.TEAMS[team]["name"],
                    marker={"color": config.TEAMS[team]["color"], "cornerradius": 4},
                    hovertemplate="%{x}: %{y} jogos<extra>" + config.TEAMS[team]["short"] + "</extra>",
                )
            )
        fig.update_layout(barmode="group")
        subtitle = "Barras por time: mostra se Knicks e Suns se concentram em clusters diferentes"
    else:
        fig.add_trace(
            go.Bar(
                x=names, y=[r["n"] for r in rows], name=f"Nº de {dataset.unit_plural}",
                marker={"color": [cluster_color(r["cluster"]) for r in rows], "cornerradius": 4},
                text=[f"{r['n']} ({number(r['share'], 1)}%)" for r in rows], textposition="outside",
                hovertemplate="%{x}: %{y}<extra></extra>",
            )
        )
        subtitle = "Rótulo = quantidade e participação no total"
    layout(fig, f"Quantidade de {dataset.unit_plural} por cluster", x_title="Cluster",
           y_title=f"Nº de {dataset.unit_plural}", height=420, subtitle=subtitle)
    fig.update_layout(bargap=0.3)
    return fig


def silhouette_diagram(result):
    """Classic silhouette plot: per-observation values sorted inside each cluster."""
    if result.n_clusters < 2:
        return None
    fig = go.Figure()
    position = 0
    gap = max(2, result.n // 60)
    for cluster in result.cluster_ids:
        values = np.sort(result.silhouette_values[result.labels == cluster])
        y = np.arange(position, position + len(values))
        fig.add_trace(
            go.Bar(
                x=values, y=y, orientation="h", name=f"{cluster_name(cluster)} (média {number(np.mean(values))})",
                marker={"color": cluster_color(cluster), "line": {"width": 0}}, width=1.0,
                hovertemplate="s(i) = %{x:.3f}<extra>" + cluster_name(cluster) + "</extra>",
            )
        )
        position += len(values) + gap
    fig.add_vline(x=result.silhouette, line={"color": INK, "dash": "dash", "width": 1.5})
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line={"color": INK, "dash": "dash"},
                             name=f"Silhouette médio = {number(result.silhouette, 3)}"))
    layout(
        fig, "Diagrama de silhouette", x_title="Coeficiente de silhouette s(i) (−1 a 1)",
        y_title="Observações ordenadas por cluster", height=480,
        subtitle="Valores negativos indicam observações mais próximas de outro cluster", legend_rows=2,
    )
    fig.update_yaxes(showticklabels=False)
    fig.update_layout(bargap=0)
    return fig


# ----------------------------------------------------------------------------
# K comparison
# ----------------------------------------------------------------------------

def k_silhouette_chart(rows, chosen_k, algorithm):
    fig = go.Figure()
    ks = [r["k"] for r in rows]
    values = [r["silhouette"] if r["silhouette"] == r["silhouette"] else None for r in rows]
    fig.add_trace(
        go.Bar(
            x=[f"K = {k}" for k in ks], y=values, name="Silhouette médio",
            marker={"color": ["#2a78d6" if k == chosen_k else ("#9cc3ef" if k in REQUIRED_K else "#d5d4cf") for k in ks],
                    "cornerradius": 4},
            text=[number(v, 3) if v is not None else "—" for v in values], textposition="outside",
            hovertemplate="%{x}<br>Silhouette = %{y:.3f}<extra></extra>",
        )
    )
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker={"color": "#2a78d6", "symbol": "square", "size": 12},
                             name=f"Configuração escolhida (K = {chosen_k})"))
    layout(fig, f"Silhouette por número de clusters — {ALGORITHMS[algorithm].short}", x_title="Número de clusters (K)",
           y_title="Silhouette médio (−1 a 1)", height=400, subtitle="K = 2, 3 e 4 em azul-claro (exigidos); 5 e 6 em cinza")
    return fig


def k_secondary_chart(rows, algorithm):
    """Elbow (K-Means inertia) or BIC (GMM) or Davies-Bouldin for the others."""
    ks = [f"K = {r['k']}" for r in rows]
    if algorithm == "kmeans":
        values, title, y_title, note = [r["inertia"] for r in rows], "Método do cotovelo (inércia)", "Inércia (soma dos quadrados intra-cluster)", "Quanto menor, mais compactos; procure o 'cotovelo'"
    elif algorithm == "gmm":
        values, title, y_title, note = [r["bic"] for r in rows], "Critério de informação bayesiano (BIC)", "BIC (menor é melhor)", "Penaliza a verossimilhança pelo número de parâmetros"
    else:
        values = [r["davies_bouldin"] if r["davies_bouldin"] == r["davies_bouldin"] else None for r in rows]
        title, y_title, note = "Índice de Davies-Bouldin", "Davies-Bouldin (menor é melhor)", "Razão média entre dispersão interna e separação dos clusters"
    fig = go.Figure(
        go.Scatter(
            x=ks, y=values, mode="lines+markers", name=y_title, line={"color": INK, "width": 2},
            marker={"size": 9, "color": INK}, hovertemplate="%{x}: %{y:.2f}<extra></extra>",
        )
    )
    layout(fig, title, x_title="Número de clusters (K)", y_title=y_title, height=400, subtitle=note)
    return fig


def k_small_multiples(dataset_key, features_key, algorithm, options, per_k_options=None):
    """PCA view of the partitions found with K = 2, 3 and 4.

    DBSCAN does not take K: ``per_k_options`` maps each K to the (eps, min_samples) that produce it."""
    team_level = DATASETS[dataset_key].is_team_level
    titles = []
    for k in REQUIRED_K:
        if per_k_options is not None and per_k_options.get(k):
            o = per_k_options[k]
            titles.append(f"K = {k} (eps {o['eps'].replace('.', ',')}, min_samples {o['min_samples']})")
        elif per_k_options is not None:
            titles.append(f"K = {k}: não encontrado")
        else:
            titles.append(f"K = {k}")
    fig = make_subplots(rows=1, cols=3, subplot_titles=titles, horizontal_spacing=0.06)
    shown = set()
    for col, k in enumerate(REQUIRED_K, start=1):
        if per_k_options is not None:
            if not per_k_options.get(k):
                fig.update_xaxes(title_text="CP 1 (adimensional)", row=1, col=col)
                continue
            result = run(dataset_key, features_key, algorithm, k, **per_k_options[k])
        else:
            result = run(dataset_key, features_key, algorithm, k, **options)
        centered = result.Z - result.Z.mean(axis=0)
        if centered.shape[1] < 2:
            continue
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        coords = centered @ vt[:2].T
        for cluster in _ids(result):
            mask = result.labels == cluster
            fig.add_trace(
                go.Scatter(
                    x=coords[mask, 0], y=coords[mask, 1], mode="markers", name=cluster_name(cluster),
                    legendgroup=str(cluster), showlegend=cluster not in shown,
                    marker={"color": cluster_color(cluster), "symbol": cluster_symbol(cluster), "size": 9 if team_level else 6,
                            "line": {"color": "#ffffff", "width": 0.6}},
                    hovertemplate=f"K = {k}<extra>{cluster_name(cluster)}</extra>",
                ),
                row=1, col=col,
            )
            shown.add(cluster)
        fig.update_xaxes(title_text="CP 1 (adimensional)", row=1, col=col)
    fig.update_yaxes(title_text="CP 2 (adimensional)", row=1, col=1)
    layout(fig, "Comparação visual entre K = 2, K = 3 e K = 4", height=440,
           subtitle=f"{ALGORITHMS[algorithm].short}: mesma projeção em componentes principais; cores = clusters", legend_rows=2)
    return fig


# ----------------------------------------------------------------------------
# Algorithm-specific diagnostics
# ----------------------------------------------------------------------------

def dendrogram_chart(result):
    matrix = result.extra.get("linkage_matrix")
    if matrix is None:
        return None
    n = result.n
    truncate = n > 60
    k = result.n_clusters
    threshold = float((matrix[-k, 2] + matrix[-(k - 1), 2]) / 2) if k >= 2 else None
    tree = dendrogram(matrix, no_plot=True, truncate_mode="lastp" if truncate else None, p=40,
                      color_threshold=threshold, labels=None if truncate else get_frame(result.dataset_key)["team" if DATASETS[result.dataset_key].is_team_level else "label"].tolist())
    fig = go.Figure()
    for xs, ys in zip(tree["icoord"], tree["dcoord"]):
        above = threshold is not None and max(ys) > threshold
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line={"color": "#b5b4ad" if above else "#4a4945", "width": 1.3},
                                 hoverinfo="skip", showlegend=False))
    if threshold is not None:
        fig.add_hline(y=threshold, line={"color": "#e34948", "dash": "dash", "width": 1.5})
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line={"color": "#e34948", "dash": "dash"},
                                 name=f"Corte que gera K = {k} (altura {number(threshold)})"))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line={"color": "#4a4945"}, name="Fusões abaixo do corte"))
    ticks = [5 + 10 * i for i in range(len(tree["ivl"]))]
    layout(fig, f"Dendrograma ({result.params['linkage']})",
           x_title="Observações" + (" (últimas 40 fusões; números entre parênteses = tamanho do grupo)" if truncate else ""),
           y_title="Distância de fusão (unidades de z)", height=460)
    fig.update_xaxes(tickvals=ticks, ticktext=tree["ivl"], tickangle=-60, tickfont={"size": 9})
    return fig


def k_distance_chart(result):
    distances = result.extra.get("k_distances")
    if distances is None:
        return None
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.arange(1, len(distances) + 1), y=distances, mode="lines",
                             name=f"Distância ao {result.params['min_samples']}º vizinho (ordenada)",
                             line={"color": "#2a78d6", "width": 2}, hovertemplate="Posição %{x}: %{y:.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[1, len(distances)], y=[result.params["eps"]] * 2, mode="lines",
                             name=f"eps = {number(result.params['eps'])}", line={"color": "#e34948", "dash": "dash"}))
    layout(fig, "Gráfico k-distância (DBSCAN)", x_title="Pontos ordenados pela distância",
           y_title="Distância euclidiana (unidades de z)", height=400, subtitle="Pontos acima de eps tendem a virar ruído", legend_rows=2)
    return fig


def eps_scan_chart(scan, current_eps):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.5, 0.5])
    eps = [r["eps"] for r in scan]
    fig.add_trace(go.Scatter(x=eps, y=[r["n_clusters"] for r in scan], mode="lines", line={"color": "#6250d6", "width": 2, "shape": "hv"},
                             name="Nº de clusters", hovertemplate="eps %{x:.2f}: %{y} clusters<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=eps, y=[r["noise"] for r in scan], mode="lines", line={"color": NOISE_COLOR, "width": 2},
                             name="Pontos classificados como ruído (%)", hovertemplate="eps %{x:.2f}: %{y:.1f}% ruído<extra></extra>"), row=2, col=1)
    for row in (1, 2):
        fig.add_vline(x=current_eps, line={"color": "#e34948", "dash": "dash", "width": 1.2}, row=row, col=1)
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line={"color": "#e34948", "dash": "dash"}, name=f"eps atual = {number(current_eps)}"))
    fig.update_yaxes(title_text="Clusters", row=1, col=1)
    fig.update_yaxes(title_text="Ruído (%)", row=2, col=1)
    fig.update_xaxes(title_text="eps (raio da vizinhança, unidades de z)", row=2, col=1)
    layout(fig, "Sensibilidade do DBSCAN ao eps", height=480, subtitle="min_samples fixo; varredura de eps de 0,5 a 4,0", legend_rows=2)
    return fig


def gmm_certainty_chart(result):
    probabilities = result.extra.get("probabilities")
    if probabilities is None:
        return None
    fig = go.Figure()
    best = probabilities.max(axis=1)
    for cluster in result.cluster_ids:
        fig.add_trace(go.Histogram(x=best[result.labels == cluster] * 100, name=cluster_name(cluster),
                                   marker={"color": cluster_color(cluster), "line": {"color": "#ffffff", "width": 1}},
                                   xbins={"start": 0, "end": 100.01, "size": 5},
                                   hovertemplate="%{x}%: %{y}<extra>" + cluster_name(cluster) + "</extra>"))
    layout(fig, "Certeza da atribuição no GMM", x_title="Maior probabilidade a posteriori (%)",
           y_title="Nº de observações", height=400, subtitle="Atribuição suave: valores perto de 100% indicam pertencimento claro", legend_rows=2)
    fig.update_layout(barmode="stack", bargap=0.04)
    return fig


def initialization_chart(study):
    fig = go.Figure()
    colors = {"random": "#e34948", "k-means++": "#1baf7a"}
    names = {"random": "init = random, n_init = 1", "k-means++": "init = k-means++, n_init = 1"}
    for init, info in study["strategies"].items():
        rows = info["rows"]
        fig.add_trace(go.Scatter(x=[r["seed"] for r in rows], y=[r["inertia"] for r in rows], mode="markers", name=names[init],
                                 marker={"color": colors[init], "size": 9, "symbol": "circle" if init == "random" else "diamond"},
                                 hovertemplate="random_state = %{x}<br>Inércia = %{y:.2f}<extra></extra>"))
    fig.add_hline(y=study["final_inertia"], line={"color": INK, "dash": "dash", "width": 1.5})
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line={"color": INK, "dash": "dash"},
                             name=f"Configuração final (k-means++, n_init = 100): {number(study['final_inertia'])}"))
    layout(fig, "Sensibilidade à inicialização: 30 execuções isoladas", x_title="Semente (random_state)",
           y_title="Inércia final (menor é melhor)", height=420, subtitle="Cada ponto é uma execução com uma única inicialização", legend_rows=2)
    return fig


def kmeans_animation(demo):
    """Step-by-step K-Means (assignment + update) as an animated figure with a slider."""
    Z, mean, std = demo["Z"], demo["mean"], demo["std"]
    X = Z * std + mean
    steps = demo["steps"]
    k = demo["k"]

    def traces(step):
        data = []
        for cluster in range(k):
            mask = step["labels"] == cluster
            data.append(go.Scatter(x=X[mask, 0], y=X[mask, 1], mode="markers", name=cluster_name(cluster),
                                   marker={"color": CLUSTER_COLORS[cluster], "symbol": CLUSTER_SYMBOLS[cluster], "size": 8, "opacity": 0.85}))
        centers = step["centers"] * std + mean
        data.append(go.Scatter(x=centers[:, 0], y=centers[:, 1], mode="markers", name="Centroides",
                               marker={"symbol": "x", "size": 18, "color": INK, "line": {"color": "#ffffff", "width": 2}}))
        return data

    fig = go.Figure(data=traces(steps[0]),
                    frames=[go.Frame(data=traces(s), name=str(s["iteration"])) for s in steps])
    slider_steps = [
        {"args": [[str(s["iteration"])], {"frame": {"duration": 0, "redraw": True}, "mode": "immediate"}],
         "label": f"{s['iteration']} (J = {number(s['cost'], 1)})", "method": "animate"}
        for s in steps
    ]
    layout(fig, "K-Means passo a passo (pontos × assistências, K = 3)", x_title="Pontos (pontos por jogo)",
           y_title="Assistências (assistências por jogo)", height=600,
           subtitle="Arraste o controle: em cada iteração os jogos vão para o centroide mais próximo e os centroides são recalculados",
           legend_rows=2)
    fig.update_layout(
        sliders=[{"active": 0, "steps": slider_steps, "y": -0.32, "x": 0.08, "len": 0.9,
                  "currentvalue": {"prefix": "Iteração (custo J): ", "font": {"size": 13}}, "pad": {"t": 10}}],
        updatemenus=[{"type": "buttons", "showactive": False, "x": 0, "y": -0.32, "xanchor": "left", "yanchor": "top",
                      "buttons": [{"label": "▶", "method": "animate",
                                   "args": [None, {"frame": {"duration": 900, "redraw": True}, "fromcurrent": True}]}]}],
        margin={"b": 210},
    )
    return fig


# ----------------------------------------------------------------------------
# Comparison between algorithms
# ----------------------------------------------------------------------------

def silhouette_heatmap(grid):
    keys = list(grid)
    z = [[grid[key][k] if grid[key][k] == grid[key][k] else None for k in REQUIRED_K] for key in keys]
    text = [[number(v, 3) if v is not None else "—" for v in row] for row in z]
    fig = go.Figure(
        go.Heatmap(
            z=z, x=[f"K = {k}" for k in REQUIRED_K], y=[ALGORITHMS[key].short for key in keys], text=text,
            texttemplate="%{text}", colorscale=[[0, "#f4f8fd"], [1, "#1f5fae"]], colorbar={"title": {"text": "Silhouette"}},
            hovertemplate="%{y}, %{x}: %{z:.3f}<extra></extra>", name="Silhouette",
        )
    )
    layout(fig, "Silhouette de cada algoritmo para K = 2, 3 e 4", x_title="Número de clusters (K)", y_title="Algoritmo",
           height=420, subtitle="DBSCAN: melhor (eps, min_samples) com exatamente K clusters")
    fig.update_yaxes(autorange="reversed")
    return fig


def metrics_bars(rows):
    fig = make_subplots(rows=1, cols=3, subplot_titles=["Silhouette (maior é melhor)", "Davies-Bouldin (menor é melhor)",
                                                        "Calinski-Harabasz (maior é melhor)"], horizontal_spacing=0.08)
    names = [ALGORITHMS[r["algorithm"]].short for r in rows]
    for col, key in enumerate(["silhouette", "davies_bouldin", "calinski_harabasz"], start=1):
        values = [r[key] if r[key] == r[key] else None for r in rows]
        fig.add_trace(go.Bar(x=names, y=values, marker={"color": "#2a78d6", "cornerradius": 4}, name="Valor do índice",
                             showlegend=col == 1, hovertemplate="%{x}: %{y:.3f}<extra></extra>"), row=1, col=col)
        fig.update_xaxes(title_text="Algoritmo", row=1, col=col)
    fig.update_yaxes(title_text="Valor do índice (adimensional)", row=1, col=1)
    layout(fig, "Índices internos de validação no mesmo K", height=420,
           subtitle="Calculados nas variáveis padronizadas; DBSCAN sem ruído (vazio quando forma menos de 2 clusters)")
    return fig


def ari_heatmap(ari):
    keys = list(ari)
    z = [[ari[a][b] for b in keys] for a in keys]
    fig = go.Figure(
        go.Heatmap(z=z, x=[ALGORITHMS[k].short for k in keys], y=[ALGORITHMS[k].short for k in keys],
                   text=[[number(v) for v in row] for row in z], texttemplate="%{text}", zmin=-0.1, zmax=1,
                   colorscale=[[0, "#ffffff"], [1, "#6250d6"]], colorbar={"title": {"text": "ARI"}},
                   hovertemplate="%{y} × %{x}: ARI = %{z:.2f}<extra></extra>", name="ARI")
    )
    layout(fig, "Concordância entre algoritmos (Adjusted Rand Index)", x_title="Algoritmo", y_title="Algoritmo", height=440,
           subtitle="1 = partições idênticas; 0 = concordância esperada ao acaso")
    fig.update_yaxes(autorange="reversed")
    return fig


def composition_heatmap(matrix):
    columns = [cluster_name(c) for c in matrix.columns]
    fig = go.Figure(
        go.Heatmap(z=matrix.to_numpy(), x=columns, y=list(matrix.index), text=np.round(matrix.to_numpy(), 0),
                   texttemplate="%{text:.0f}", colorscale=[[0, "#ffffff"], [1, "#1baf7a"]], zmin=0, zmax=100,
                   colorbar={"title": {"text": "% dos jogos"}}, name="% dos jogos do time",
                   hovertemplate="%{y} — %{x}: %{z:.1f}% dos jogos<extra></extra>")
    )
    layout(fig, "Composição dos clusters por time", x_title="Cluster", y_title="Time (ordenado pelo cluster dominante)",
           height=820, subtitle="Percentual dos jogos de cada time em cada cluster; times com linhas parecidas têm perfis semelhantes")
    fig.update_yaxes(autorange="reversed", tickfont={"size": 11})
    return fig


# ----------------------------------------------------------------------------
# Answers page
# ----------------------------------------------------------------------------

def team_quadrant(frame, x_var, y_var, labels=None, title=None, subtitle=None):
    fig = go.Figure()
    x_mean, y_mean = frame[x_var].mean(), frame[y_var].mean()
    groups = [(None, frame)] if labels is None else [(c, frame[labels == c]) for c in sorted(set(labels))]
    for cluster, part in groups:
        color = "#2a78d6" if cluster is None else cluster_color(cluster)
        fig.add_trace(go.Scatter(
            x=part[x_var], y=part[y_var], mode="markers+text", text=part["team"], textposition="top center",
            textfont={"size": 10, "color": MUTED}, name="Times" if cluster is None else cluster_name(cluster),
            marker={"color": color, "size": 11, "symbol": "circle" if cluster is None else cluster_symbol(cluster),
                    "line": {"color": "#ffffff", "width": 1}},
            customdata=part[["team_name"]].to_numpy(),
            hovertemplate="%{customdata[0]}<br>" + f"{_var_label(x_var)}: %{{x:.2f}}<br>{_var_label(y_var)}: %{{y:.2f}}<extra></extra>",
        ))
    fig.add_vline(x=x_mean, line={"color": "#a9a8a2", "dash": "dot", "width": 1})
    fig.add_hline(y=y_mean, line={"color": "#a9a8a2", "dash": "dot", "width": 1})
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line={"color": "#a9a8a2", "dash": "dot"}, name="Médias da liga"))
    layout(fig, title or f"{_var_label(x_var)} × {_var_label(y_var)} dos 30 times", x_title=_axis(x_var, True),
           y_title=_axis(y_var, True), height=560, subtitle=subtitle, legend_rows=2)
    return fig


def correlation_scatter(frame, x_var, y_var, title, unit_label, color="#2a78d6"):
    x = frame[x_var].to_numpy(dtype=float)
    y = frame[y_var].to_numpy(dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    r = float(np.corrcoef(x, y)[0, 1])
    grid = np.linspace(x.min(), x.max(), 50)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="markers", name=unit_label, marker={"color": rgba(color, 0.55), "size": 7},
                             hovertemplate=f"{_var_label(x_var)}: %{{x:.2f}}<br>{_var_label(y_var)}: %{{y:.2f}}<extra></extra>"))
    fig.add_trace(go.Scatter(x=grid, y=slope * grid + intercept, mode="lines", name=f"Reta de mínimos quadrados (r = {number(r)})",
                             line={"color": INK, "width": 2}))
    layout(fig, title, x_title=_axis(x_var, False), y_title=_axis(y_var, False), height=420,
           subtitle=f"{_var_label(y_var)} ≈ {number(intercept)} + {number(slope, 3)} × {_var_label(x_var).lower()}", legend_rows=2)
    return fig


def win_rate_bars(rows, unit_plural, team_level):
    fig = go.Figure(go.Bar(
        x=[cluster_name(r["cluster"]) for r in rows], y=[r["win_rate"] for r in rows],
        marker={"color": [cluster_color(r["cluster"]) for r in rows], "cornerradius": 4},
        text=[f"{number(r['win_rate'], 1)}%" for r in rows], textposition="outside", name="Aproveitamento",
        hovertemplate="%{x}: %{y:.1f}%<extra></extra>",
    ))
    fig.add_hline(y=50, line={"color": INK, "dash": "dot", "width": 1})
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line={"color": INK, "dash": "dot"}, name="50% (equilíbrio)"))
    layout(fig, "Aproveitamento por cluster" + (" (média dos times)" if team_level else " (vitórias nos jogos)"),
           x_title="Cluster", y_title="Vitórias (%)", height=400, subtitle=f"Validação externa: os clusters de {unit_plural} separam desempenhos?")
    fig.update_yaxes(range=[0, 105])
    return fig


def correlation_heatmap(corr):
    labels = [config.ANALYSIS_VARIABLES[v]["abbr"] for v in corr.columns]
    values = corr.to_numpy()
    fig = go.Figure(go.Heatmap(
        z=values, x=labels, y=labels, zmin=-1, zmax=1, text=np.round(values, 2), texttemplate="%{text:.2f}",
        colorscale=[[0, "#c4314b"], [0.5, "#f5f4f0"], [1, "#2a78d6"]], colorbar={"title": {"text": "r"}},
        hovertemplate="%{y} × %{x}: r = %{z:.2f}<extra></extra>", name="Correlação",
    ))
    layout(fig, "Correlação entre as variáveis (jogos de Knicks e Suns)", x_title="Variável", y_title="Variável",
           height=460, subtitle="Pearson; variáveis correlacionadas pesam juntas na distância euclidiana")
    fig.update_yaxes(autorange="reversed")
    return fig


def algorithms_small_multiples(results, k):
    keys = list(results)
    fig = make_subplots(rows=1, cols=len(keys), subplot_titles=[ALGORITHMS[key].short for key in keys], horizontal_spacing=0.03)
    shown = set()
    first = results[keys[0]]
    centered = first.Z - first.Z.mean(axis=0)
    if centered.shape[1] < 2:
        return None
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    coords = centered @ vt[:2].T
    team_level = DATASETS[first.dataset_key].is_team_level
    for col, key in enumerate(keys, start=1):
        result = results[key]
        for cluster in _ids(result):
            mask = result.labels == cluster
            fig.add_trace(go.Scatter(
                x=coords[mask, 0], y=coords[mask, 1], mode="markers", name=cluster_name(cluster),
                legendgroup=str(cluster), showlegend=cluster not in shown,
                marker={"color": cluster_color(cluster), "symbol": cluster_symbol(cluster), "size": 8 if team_level else 5},
                hovertemplate=f"{ALGORITHMS[key].short}<extra>{cluster_name(cluster)}</extra>",
            ), row=1, col=col)
            shown.add(cluster)
        fig.update_xaxes(title_text="CP 1", showticklabels=False, row=1, col=col)
        fig.update_yaxes(showticklabels=False, row=1, col=col)
    fig.update_yaxes(title_text="CP 2 (adimensional)", row=1, col=1)
    layout(fig, f"Partições de cada algoritmo com K = {k}", height=380,
           subtitle="Mesma projeção em componentes principais para todos; cores = clusters (numerados por pontuação média)", legend_rows=2)
    return fig

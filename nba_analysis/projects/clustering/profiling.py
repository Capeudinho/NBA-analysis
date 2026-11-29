"""Describe clusters: profiles, automatic names, the required highlights and season evolution."""

import numpy as np
import pandas as pd

from ... import config, stats
from ...formatting import number
from .datasets import DATASETS, FEATURE_SETS, get_frame, month_order, standardize, team_month_frame

OFFENSE = ["points", "assists", "three_pointers_made"]
DEFENSE = ["steals", "blocks"]
BALANCED_LIMIT = 0.35
STRONG = 0.5
NOTABLE = 0.3

HIGHLIGHTS = [
    ("points", "Cluster com maior pontuação", "{units} nos quais a equipe apresentou maior produção ofensiva."),
    ("assists", "Cluster com maior número de assistências", "{units} caracterizados por maior distribuição de bola e participação coletiva."),
    ("rebounds", "Cluster com maior número de rebotes", "{units} em que a equipe apresentou maior desempenho nos rebotes."),
    ("three_pointers_made", "Cluster com maior número de cestas de três pontos", "{units} com maior produção de arremessos de longa distância."),
    ("personal_fouls", "Cluster com maior número de faltas", "{units} com maior produção de faltas."),
    (None, "Cluster com características equilibradas", "{units} com comportamento intermediário, mais próximo da média em todas as variáveis."),
]


def _join(items):
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " e " + items[-1]


def _label(variable):
    return config.ANALYSIS_VARIABLES[variable]["label"]


def cluster_name(cluster):
    return f"Cluster {cluster + 1}" if cluster >= 0 else "Ruído (DBSCAN)"


def profile_table(result):
    """One row per cluster (and one for DBSCAN noise) with sizes, means and context."""
    frame = get_frame(result.dataset_key)
    dataset = DATASETS[result.dataset_key]
    _, overall_mean, overall_std = standardize(frame[config.VARIABLE_KEYS].to_numpy(dtype=float))
    rows = []
    ids = result.cluster_ids + ([-1] if result.noise else [])
    for cluster in ids:
        members = frame[result.labels == cluster]
        means = members[config.VARIABLE_KEYS].mean()
        z = {
            var: (means[var] - overall_mean[i]) / overall_std[i]
            for i, var in enumerate(config.VARIABLE_KEYS)
        }
        row = {
            "cluster": cluster,
            "name": cluster_name(cluster),
            "n": len(members),
            "share": len(members) / len(frame) * 100,
            "means": means.to_dict(),
            "z": z,
            "silhouette": float(np.nanmean(result.silhouette_values[result.labels == cluster])) if cluster >= 0 and result.n_clusters >= 2 else np.nan,
        }
        if dataset.is_team_level:
            row["win_rate"] = members["win_pct"].mean() * 100
            row["teams"] = members["team"].tolist()
        else:
            row["win_rate"] = members["win"].mean() * 100
            row["home_rate"] = members["is_home"].mean() * 100
            counts = members["team"].value_counts()
            row["team_counts"] = {team: int(counts.get(team, 0)) for team in config.TEAM_CODES}
            row["top_teams"] = [(team, int(count)) for team, count in counts.head(3).items()]
        rows.append(row)
    return rows


def _describe_deviation(row, unit_plural, variables):
    above = sorted((var for var in variables if row["z"][var] >= NOTABLE), key=lambda v: -row["z"][v])
    below = sorted((var for var in variables if row["z"][var] <= -NOTABLE), key=lambda v: row["z"][v])
    parts = []
    if above:
        parts.append("acima da média em " + _join(_label(v).lower() for v in above))
    if below:
        parts.append("abaixo da média em " + _join(_label(v).lower() for v in below))
    if not parts:
        return f"{unit_plural.capitalize()} com valores próximos da média geral em todas as variáveis."
    return f"{unit_plural.capitalize()} {'; '.join(parts)}."


def name_clusters(result, rows=None):
    """Automatic title and description for each cluster, from its standardized mean profile."""
    rows = rows or profile_table(result)
    dataset = DATASETS[result.dataset_key]
    units = dataset.unit_plural.capitalize()
    names = {}
    for row in rows:
        if row["cluster"] < 0:
            names[-1] = {
                "title": f"{units} atípicos (ruído)",
                "description": "Pontos em regiões de baixa densidade: não pertencem a nenhum grupo denso e funcionam como "
                "detecção de anomalias.",
                "kind": "noise",
            }
            continue
        # Names only consider the variables used to build the clusters.
        considered = result.variables
        z = {var: (row["z"][var] if var in considered else 0.0) for var in config.VARIABLE_KEYS}
        offense_vars = [v for v in OFFENSE if v in considered]
        defense_vars = [v for v in DEFENSE if v in considered]
        offense = np.mean([z[v] for v in offense_vars]) if offense_vars else 0.0
        defense = np.mean([z[v] for v in defense_vars]) if defense_vars else 0.0
        magnitude = max(abs(z[v]) for v in considered)
        if magnitude < BALANCED_LIMIT:
            title, kind = f"{units} com características equilibradas", "balanced"
        elif offense >= STRONG and defense >= 0.4:
            title, kind = f"{units} fortes no ataque e na defesa", "offense"
        elif offense >= STRONG:
            title, kind = f"{units} com maior produção ofensiva", "offense"
        elif offense <= -STRONG and (defense >= NOTABLE or z["rebounds"] >= STRONG):
            title, kind = f"{units} de perfil defensivo e físico", "defense"
        elif offense <= -STRONG:
            title, kind = f"{units} de baixa produção ofensiva", "low"
        elif defense >= STRONG:
            title, kind = f"{units} de perfil defensivo (roubos e tocos)", "defense"
        elif z["rebounds"] >= STRONG:
            title, kind = f"{units} com domínio dos rebotes", "rebounds"
        elif z["personal_fouls"] >= STRONG:
            title, kind = f"{units} mais físicos (muitas faltas)", "fouls"
        elif offense >= NOTABLE:
            title, kind = f"{units} com ataque um pouco acima da média", "offense"
        elif offense <= -NOTABLE:
            title, kind = f"{units} com ataque um pouco abaixo da média", "low"
        else:
            title, kind = f"{units} com perfil estatístico diferente", "other"
        names[row["cluster"]] = {
            "title": title,
            "description": _describe_deviation(row, dataset.unit_plural, considered),
            "kind": kind,
        }
    # Make repeated titles distinguishable by their strongest deviation.
    seen = {}
    for cluster, info in names.items():
        seen.setdefault(info["title"], []).append(cluster)
    for title, clusters in seen.items():
        if len(clusters) > 1:
            for cluster in clusters:
                row = next(r for r in rows if r["cluster"] == cluster)
                var = max(result.variables, key=lambda v: abs(row["z"][v]))
                direction = "alta" if row["z"][var] > 0 else "baixa"
                names[cluster]["title"] = f"{title} ({_label(var).lower()} {direction})"
    return names


def highlights(result, rows=None):
    rows = [row for row in (rows or profile_table(result)) if row["cluster"] >= 0]
    if not rows:
        return []
    frame = get_frame(result.dataset_key)
    units = DATASETS[result.dataset_key].unit_plural.capitalize()
    items = []
    for variable, title, text in HIGHLIGHTS:
        if variable:
            best = max(rows, key=lambda r: r["means"][variable])
            value = best["means"][variable]
            overall = frame[variable].mean()
            detail = (
                f"{_label(variable)}: {number(value)} por jogo no cluster × {number(overall)} na média geral "
                f"({'+' if value >= overall else '−'}{number(abs(value - overall))})."
            )
        else:
            best = min(rows, key=lambda r: max(abs(v) for v in r["z"].values()))
            gap = max(abs(v) for v in best["z"].values())
            detail = f"Maior afastamento da média em qualquer variável: {number(gap)} desvio-padrão."
            if gap >= BALANCED_LIMIT:
                detail += (
                    f" Nenhum cluster é plenamente equilibrado (todos se afastam ≥ {number(BALANCED_LIMIT)} DP em "
                    "alguma variável); este é o mais próximo do perfil médio."
                )
        items.append(
            {
                "title": title,
                "cluster": best["cluster"],
                "text": text.format(units=units),
                "detail": detail,
            }
        )
    return items


def describe_by_cluster(result, variable):
    frame = get_frame(result.dataset_key)
    output = []
    for cluster in result.cluster_ids + ([-1] if result.noise else []):
        values = frame.loc[result.labels == cluster, variable]
        if len(values) >= 2:
            output.append({"cluster": cluster, **stats.describe(values)})
    return output


def evolution(result, team=None):
    """Share of each cluster per month (games) or teams per cluster per month (team level)."""
    dataset = DATASETS[result.dataset_key]
    if dataset.is_team_level:
        return _team_level_evolution(result)
    frame = get_frame(result.dataset_key).copy()
    frame["cluster"] = result.labels
    if team in config.TEAM_CODES:
        frame = frame[frame["team"] == team]
    months, labels = month_order(frame)
    totals = frame.groupby("month").size()
    series = {}
    for cluster in result.cluster_ids + ([-1] if result.noise else []):
        counts = frame[frame["cluster"] == cluster].groupby("month").size()
        series[cluster] = [float(counts.get(m, 0) / totals[m] * 100) for m in months]
    return {"months": labels, "series": series, "totals": [int(totals[m]) for m in months], "mode": "share"}


def _team_level_evolution(result):
    team_frame = get_frame(result.dataset_key)
    variables = result.variables
    _, mean, std = standardize(team_frame[variables].to_numpy(dtype=float))
    monthly = team_month_frame().copy()
    Zm = (monthly[variables].to_numpy(dtype=float) - mean) / std
    distances = ((Zm[:, None, :] - result.centers_z[None, :, :]) ** 2).sum(axis=2)
    monthly["cluster"] = distances.argmin(axis=1)
    months, labels = month_order(monthly)
    series = {}
    for cluster in result.cluster_ids:
        counts = monthly[monthly["cluster"] == cluster].groupby("month").size()
        series[cluster] = [int(counts.get(m, 0)) for m in months]
    trajectories = {
        team: [int(monthly[(monthly["team"] == team) & (monthly["month"] == m)]["cluster"].iloc[0]) + 1 for m in months]
        for team in config.TEAM_CODES
    }
    teams_by_month = {
        cluster: [
            ", ".join(monthly[(monthly["cluster"] == cluster) & (monthly["month"] == m)]["team"].tolist())
            for m in months
        ]
        for cluster in result.cluster_ids
    }
    return {
        "months": labels,
        "series": series,
        "mode": "teams",
        "trajectories": trajectories,
        "teams_by_month": teams_by_month,
    }


def members(result, cluster=None, team=None, limit=None):
    """Rows of the dataset with their cluster and silhouette, filtered for display."""
    frame = get_frame(result.dataset_key).copy()
    frame["cluster"] = result.labels
    frame["silhouette"] = result.silhouette_values
    if cluster is not None:
        frame = frame[frame["cluster"] == cluster]
    if team in config.TEAM_CODES and "team" in frame:
        frame = frame[frame["team"] == team]
    sort = ["cluster", "points"] if DATASETS[result.dataset_key].is_team_level else ["game_date"]
    frame = frame.sort_values(sort, ascending=[True, False] if len(sort) == 2 else True)
    total = len(frame)
    return (frame.head(limit) if limit else frame), total


def composition_matrix(result):
    """Share (%) of each team's games that fall in each cluster (league game-level view)."""
    frame = get_frame(result.dataset_key).copy()
    frame["cluster"] = result.labels
    table = pd.crosstab(frame["team"], frame["cluster"], normalize="index") * 100
    table = table.reindex(columns=result.cluster_ids + ([-1] if result.noise else []), fill_value=0)
    dominant = table[result.cluster_ids].idxmax(axis=1)
    order = sorted(table.index, key=lambda t: (dominant[t], -table.loc[t, dominant[t]]))
    return table.loc[order]


def feature_label(features_key):
    return FEATURE_SETS[features_key]["label"]

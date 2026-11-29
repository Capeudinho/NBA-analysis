"""Project 2 routes (clustering). Parts 1–3 of the assignment plus theory and conclusions."""

import numpy as np
from flask import Blueprint, render_template, request

from ... import config
from ...plotting import to_json
from . import charts, evaluation, narrative, profiling
from .algorithms import (
    ALGORITHMS,
    COVARIANCES,
    EPS_OPTIONS,
    K_OPTIONS,
    LINKAGES,
    MIN_SAMPLES_OPTIONS,
    OTHER_ALGORITHMS,
    REQUIRED_K,
    run,
)
from .datasets import DATASETS, FEATURE_SETS, get_frame, standardize

bp = Blueprint("clustering", __name__, url_prefix="/projeto-2")

PART_DATASETS = {"league": ["league_teams", "league_games"]}


def _choice(name, options, default):
    value = request.args.get(name, default)
    return value if value in options else default


def _int_choice(name, options, default):
    try:
        value = int(request.args.get(name, default))
    except (TypeError, ValueError):
        return default
    return value if value in options else default


def _json(fig):
    return to_json(fig) if fig is not None else None


def _algorithm_options(algorithm):
    """Algorithm-specific options read from the query string."""
    if algorithm == "hierarchical":
        return {"linkage": _choice("linkage", list(LINKAGES), "ward")}
    if algorithm == "gmm":
        return {"covariance": _choice("covariance", list(COVARIANCES), "diag")}
    if algorithm == "dbscan":
        return {"eps": _choice("eps", EPS_OPTIONS, "auto"), "min_samples": _choice("min_samples", MIN_SAMPLES_OPTIONS, "auto")}
    return {}


def _explorer(part, dataset_key, allowed, default_algorithm, title, number, lead):
    algorithm = _choice("algorithm", allowed, default_algorithm)
    features = _choice("features", list(FEATURE_SETS), "all")
    k = _int_choice("k", K_OPTIONS, 3)
    options = _algorithm_options(algorithm)
    result = run(dataset_key, features, algorithm, k, **options)
    dataset = DATASETS[dataset_key]

    x_var = _choice("x", config.VARIABLE_KEYS, "points")
    y_var = _choice("y", config.VARIABLE_KEYS, "assists")
    variable = _choice("var", config.VARIABLE_KEYS, "points")
    team = _choice("team", ["both"] + config.TEAM_CODES, "both") if dataset_key == "group_games" else "both"
    cluster_ids = [str(c + 1) for c in result.cluster_ids] + (["ruido"] if result.noise else [])
    cluster_param = _choice("cluster", ["all"] + cluster_ids, "all")
    cluster_filter = None if cluster_param == "all" else (-1 if cluster_param == "ruido" else int(cluster_param) - 1)

    rows = profiling.profile_table(result)
    names = profiling.name_clusters(result, rows)
    describe_rows = profiling.describe_by_cluster(result, variable)
    members, members_total = profiling.members(result, cluster_filter, team, limit=None if dataset.is_team_level else 80)

    option_items = tuple(sorted(options.items()))
    if algorithm == "dbscan":
        k_rows, recommendation = None, None
        scan = evaluation.dbscan_scan(dataset_key, features, result.params["min_samples"])
        best_by_k = evaluation.dbscan_best_by_k(dataset_key, features)
        k_texts = narrative.dbscan_k_conclusion(best_by_k, dataset.unit_plural)
        k_charts = {"scan": _json(charts.eps_scan_chart(scan, result.params["eps"]))}
    else:
        k_rows = evaluation.k_comparison(dataset_key, features, algorithm, option_items)
        recommendation = evaluation.recommend_k(k_rows)
        best_by_k = None
        k_texts = narrative.k_conclusion(k_rows, recommendation, algorithm, dataset_key)
        k_charts = {
            "silhouette": _json(charts.k_silhouette_chart(k_rows, recommendation["k"] if recommendation else k, algorithm)),
            "secondary": _json(charts.k_secondary_chart(k_rows, algorithm)),
        }
    per_k = None
    if algorithm == "dbscan":
        per_k = {
            key: {"eps": f"{value['eps']:.2f}", "min_samples": str(value["min_samples"])} if value else None
            for key, value in best_by_k.items()
        }
    k_charts["multiples"] = (
        _json(charts.k_small_multiples(dataset_key, features, algorithm, options, per_k))
        if len(FEATURE_SETS[features]["variables"]) >= 2 else None
    )

    n_init_study = evaluation.kmeans_n_init_study(dataset_key, features, k) if algorithm == "kmeans" else None
    diagnostics = {
        "dendrogram": _json(charts.dendrogram_chart(result)) if algorithm == "hierarchical" else None,
        "kdistance": _json(charts.k_distance_chart(result)) if algorithm == "dbscan" else None,
        "gmm": _json(charts.gmm_certainty_chart(result)) if algorithm == "gmm" else None,
        "init": _json(charts.initialization_chart(evaluation.kmeans_initialization(dataset_key, features, k))) if algorithm == "kmeans" else None,
    }
    clusters_only = [r for r in rows if r["cluster"] >= 0]
    figures = {
        "scatter": _json(charts.scatter(result, x_var, y_var, team, names)),
        "pca": _json(charts.pca_scatter(result, names)),
        "box": _json(charts.boxplot(result, variable, describe_rows)),
        "radar": _json(charts.radar(result, rows, names)),
        "hist": _json(charts.histogram(result, variable)),
        "line": _json(charts.evolution_line(result, profiling.evolution(result, team), team)) if result.n_clusters >= 1 else None,
        "sizes": _json(charts.sizes_bar(result, rows)),
        "silhouette": _json(charts.silhouette_diagram(result)),
        "win": _json(charts.win_rate_bars(clusters_only, dataset.unit_plural, dataset.is_team_level)) if clusters_only else None,
        "composition": _json(charts.composition_heatmap(profiling.composition_matrix(result))) if dataset_key == "league_games" else None,
    }
    evolution = profiling.evolution(result, team)
    return render_template(
        "clustering/explorer.html",
        part=part,
        page_number=number,
        page_title=title,
        page_lead=lead,
        dataset=dataset,
        dataset_key=dataset_key,
        dataset_choices=[(key, DATASETS[key].label) for key in PART_DATASETS.get(part, [])],
        algorithm=algorithm,
        algorithm_meta=ALGORITHMS[algorithm],
        algorithm_choices=[(key, ALGORITHMS[key].label) for key in allowed],
        features=features,
        feature_choices=[(key, value["label"]) for key, value in FEATURE_SETS.items()],
        k=k,
        k_choices=[(value, f"K = {value}") for value in K_OPTIONS],
        options=options,
        linkage_choices=list(LINKAGES.items()),
        covariance_choices=list(COVARIANCES.items()),
        eps_choices=[(value, "automático (joelho)" if value == "auto" else value.replace(".", ",")) for value in EPS_OPTIONS],
        min_samples_choices=[(value, "automático" if value == "auto" else value) for value in MIN_SAMPLES_OPTIONS],
        variable_choices=[(key, f"{meta['label']} ({meta['abbr']})") for key, meta in config.ANALYSIS_VARIABLES.items()],
        x_var=x_var,
        y_var=y_var,
        variable=variable,
        team=team,
        cluster_param=cluster_param,
        cluster_choices=[("all", "Todos os clusters")] + [(c, f"Cluster {c}" if c != "ruido" else "Ruído") for c in cluster_ids],
        result=result,
        rows=rows,
        names=names,
        highlights=profiling.highlights(result, rows),
        describe_rows=describe_rows,
        members=members,
        members_total=members_total,
        justification=narrative.params_justification(result, n_init_study, recommendation),
        interpretation=narrative.result_interpretation(result, rows, names),
        k_rows=k_rows,
        recommendation=recommendation,
        best_by_k=best_by_k,
        k_texts=k_texts,
        k_charts=k_charts,
        figures=figures,
        diagnostics=diagnostics,
        evolution=evolution,
        colors=charts.CLUSTER_COLORS,
        noise_color=charts.NOISE_COLOR,
        silhouette_level=evaluation.silhouette_level,
        required_k=REQUIRED_K,
    )


@bp.route("/")
def overview():
    frames = {key: get_frame(key) for key in DATASETS}
    stats_rows = []
    for variable in config.VARIABLE_KEYS:
        row = {"variable": variable}
        for key in ("group_games", "league_teams"):
            row[key] = (float(frames[key][variable].mean()), float(frames[key][variable].std(ddof=0)))
        stats_rows.append(row)
    group = frames["group_games"][config.VARIABLE_KEYS]
    return render_template(
        "clustering/overview.html",
        datasets=DATASETS,
        sizes={key: len(frame) for key, frame in frames.items()},
        stats_rows=stats_rows,
        corr_chart=to_json(charts.correlation_heatmap(group.corr())),
        feature_sets=FEATURE_SETS,
    )


@bp.route("/parte-1/kmeans")
def kmeans():
    return _explorer(
        "kmeans", "group_games", ["kmeans"], "kmeans", "Agrupamento K-Means dos jogos de Knicks e Suns", "1.1",
        "K-Means aplicado às sete estatísticas (padronizadas) de todos os jogos dos dois times do grupo. Escolha K, o "
        "conjunto de variáveis e os gráficos; cards, tabelas, gráficos e textos são recalculados.",
    )


@bp.route("/parte-1/teoria")
def kmeans_theory():
    demo = evaluation.kmeans_demo()
    study = evaluation.kmeans_initialization("group_games", "all", 3)
    example = run("group_games", "all", "kmeans", 3)
    frame = get_frame("group_games")
    index = int(np.argmax(frame["points"].to_numpy() >= frame["points"].quantile(0.75)))
    point = example.Z[index]
    distances = np.sqrt(((example.centers_z - point) ** 2).sum(axis=1))
    worked = {
        "label": frame.loc[index, "label"],
        "raw": {v: float(frame.loc[index, v]) for v in config.VARIABLE_KEYS},
        "z": dict(zip(config.VARIABLE_KEYS, point.tolist())),
        "centers": [dict(zip(config.VARIABLE_KEYS, c.tolist())) for c in example.centers_z],
        "distances": distances.tolist(),
        "assigned": int(distances.argmin()),
        "label_cluster": int(example.labels[index]),
    }
    return render_template(
        "clustering/kmeans_theory.html",
        worked=worked,
        animation=to_json(charts.kmeans_animation(demo)),
        demo_steps=demo["steps"],
        init_chart=to_json(charts.initialization_chart(study)),
        study=study,
        n_init_study=evaluation.kmeans_n_init_study("group_games", "all", 3),
    )


@bp.route("/parte-2/algoritmos")
def algorithms():
    return _explorer(
        "algorithms", "group_games", OTHER_ALGORITHMS, "hierarchical",
        "Hierárquico, DBSCAN, GMM e espectral nos jogos de Knicks e Suns", "2.1",
        "Tudo o que foi feito na Parte 1, agora com os outros quatro algoritmos. Escolha o algoritmo e seus parâmetros; "
        "a comparação entre K = 2, 3 e 4 e o silhouette aparecem no fim da página.",
    )


def _comparison(part, dataset_key, title, number, lead):
    features = _choice("features", list(FEATURE_SETS), "all")
    k = _int_choice("k", REQUIRED_K, 3)
    comparison = evaluation.algorithm_comparison(dataset_key, features, k)
    grid = evaluation.silhouette_grid(dataset_key, features)
    ranking = evaluation.rank_configurations(dataset_key, features)
    scored = [row for row in comparison["rows"] if row["silhouette"] == row["silhouette"]]
    best_algorithm = max(scored, key=lambda row: row["silhouette"])["algorithm"] if scored else None
    return render_template(
        "clustering/comparison.html",
        best_algorithm=best_algorithm,
        part=part,
        page_number=number,
        page_title=title,
        page_lead=lead,
        dataset=DATASETS[dataset_key],
        dataset_key=dataset_key,
        dataset_choices=[(key, DATASETS[key].label) for key in PART_DATASETS.get(part, [])],
        features=features,
        feature_choices=[(key, value["label"]) for key, value in FEATURE_SETS.items()],
        k=k,
        k_choices=[(value, f"K = {value}") for value in REQUIRED_K],
        comparison=comparison,
        grid=grid,
        ranking=ranking,
        algorithms=ALGORITHMS,
        required_k=REQUIRED_K,
        heatmap=to_json(charts.silhouette_heatmap(grid)),
        metrics=to_json(charts.metrics_bars(comparison["rows"])),
        ari=to_json(charts.ari_heatmap(comparison["ari"])),
        multiples=to_json(charts.algorithms_small_multiples(comparison["results"], k)),
        conclusion=narrative.comparison_conclusion(comparison, ranking, dataset_key, k),
        notes=narrative.comparison_table_notes(),
        silhouette_level=evaluation.silhouette_level,
    )


@bp.route("/parte-2/comparacao")
def comparison():
    return _comparison(
        "comparison", "group_games", "Comparação dos cinco algoritmos (jogos de Knicks e Suns)", "2.2",
        "Todos os algoritmos lado a lado, no mesmo conjunto e no mesmo K, com índices de validação, concordância entre "
        "partições e uma recomendação para tomada de decisão.",
    )


@bp.route("/parte-2/teoria")
def algorithms_theory():
    return render_template("clustering/algorithms_theory.html")


@bp.route("/parte-3/times")
def league():
    dataset_key = _choice("dataset", PART_DATASETS["league"], "league_teams")
    return _explorer(
        "league", dataset_key, list(ALGORITHMS), "kmeans", "Agrupamento das equipes da liga", "3.1",
        "Mudança de estratégia: toda a base, com foco nos times. Por padrão cada ponto é um time (médias por jogo da "
        "temporada); a visão alternativa agrupa todos os jogos da liga e analisa a composição de cada cluster por time.",
    )


@bp.route("/parte-3/comparacao")
def league_comparison():
    dataset_key = _choice("dataset", PART_DATASETS["league"], "league_teams")
    return _comparison(
        "league", dataset_key, "Comparação dos algoritmos na liga", "3.2",
        "Os cinco algoritmos aplicados a todos os times (ou a todos os jogos da liga), para escolher a melhor "
        "configuração com foco nas equipes.",
    )


@bp.route("/conclusao")
def answers():
    team_rows_k = evaluation.k_comparison("league_teams", "all", "kmeans", ())
    team_rec = evaluation.recommend_k(team_rows_k)
    team_result = run("league_teams", "all", "kmeans", team_rec["k"])
    team_rows = profiling.profile_table(team_result)
    team_names = profiling.name_clusters(team_result, team_rows)

    offense_rec = evaluation.recommend_k(evaluation.k_comparison("league_teams", "offense", "kmeans", ()))
    offense_result = run("league_teams", "offense", "kmeans", offense_rec["k"])
    offense_rows = profiling.profile_table(offense_result)

    archetype_result = run("league_teams", "all", "kmeans", 4)
    archetype_rows = profiling.profile_table(archetype_result)
    archetype_names = profiling.name_clusters(archetype_result, archetype_rows)
    archetypes = {}
    for row in archetype_rows:
        archetypes[archetype_names[row["cluster"]]["title"]] = ", ".join(row["teams"])

    dbscan_result = run("league_teams", "all", "dbscan")
    teams_frame = get_frame("league_teams")
    noise_teams = teams_frame.loc[dbscan_result.labels == -1, "team_name"].tolist()

    group_rec = evaluation.recommend_k(evaluation.k_comparison("group_games", "all", "kmeans", ()))
    group_result = run("group_games", "all", "kmeans", group_rec["k"])
    group_rows = profiling.profile_table(group_result)
    group_frame = get_frame("group_games")
    group_top_share = {
        team: float((group_result.labels[(group_frame["team"] == team).to_numpy()] == 0).mean() * 100)
        for team in config.TEAM_CODES
    }

    correlations = {
        key: float(np.corrcoef(get_frame(key)["points"], get_frame(key)["assists"])[0, 1])
        for key in ("group_games", "league_games", "league_teams")
    }
    Z, _, _ = standardize(teams_frame[["rebounds", "points"]].to_numpy(dtype=float))
    rebounders = teams_frame[(Z[:, 0] >= 0.5) & (Z[:, 1] < 0.5)].sort_values("rebounds", ascending=False)
    win_corr = evaluation.team_win_correlation()
    top_var = max(win_corr, key=lambda v: abs(win_corr[v]))

    context = {
        "team_k": team_rec["k"],
        "team_rows": team_rows,
        "team_names": team_names,
        "team_silhouette": team_result.silhouette,
        "offense_k": offense_rec["k"],
        "offense_rows": offense_rows,
        "offense_names": profiling.name_clusters(offense_result, offense_rows),
        "offense_silhouette": offense_result.silhouette,
        "correlations": correlations,
        "rebounders": rebounders.to_dict("records"),
        "archetypes": archetypes,
        "dbscan_noise": int(dbscan_result.noise),
        "dbscan_noise_teams": noise_teams,
        "team_win_by_cluster": {r["cluster"]: r["win_rate"] for r in team_rows},
        "group_k": group_rec["k"],
        "group_top_share": group_top_share,
        "league_rebounds": float(teams_frame["rebounds"].mean()),
        "league_points": float(teams_frame["points"].mean()),
        "rebound_cluster": next((c for c, info in team_names.items() if info["kind"] == "rebounds"), None),
        "group_win_min": min(r["win_rate"] for r in group_rows),
        "group_win_max": max(r["win_rate"] for r in group_rows),
        "top_win_var": top_var,
        "top_win_corr": win_corr[top_var],
    }
    ranking_group = evaluation.rank_configurations("group_games", "all")
    ranking_team = evaluation.rank_configurations("league_teams", "all")
    return render_template(
        "clustering/answers.html",
        texts=narrative.answers(context),
        conclusion=narrative.general_conclusion(group_rec, team_rec, ranking_group, ranking_team),
        team_rec=team_rec,
        team_rows=team_rows,
        team_names=team_names,
        archetypes=archetypes,
        win_corr=win_corr,
        rebound_chart=to_json(charts.team_quadrant(
            teams_frame, "rebounds", "points", team_result.labels,
            title="Rebotes × pontos dos 30 times",
            subtitle=f"Cores = clusters do K-Means (K = {team_rec['k']}); linhas pontilhadas = médias da liga",
        )),
        assists_chart=to_json(charts.team_quadrant(
            teams_frame, "points", "assists", team_result.labels,
            title="Pontos × assistências dos 30 times",
            subtitle=f"Correlação entre times: r = {correlations['league_teams']:.2f}".replace(".", ","),
        )),
        games_corr_chart=to_json(charts.correlation_scatter(
            get_frame("league_games"), "points", "assists", "Pontos × assistências em todos os jogos da liga", "Jogos da liga",
        )),
        win_chart=to_json(charts.win_rate_bars([r for r in team_rows if r["cluster"] >= 0], "times", True)),
    )

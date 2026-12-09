"""Project 3 routes (feature selection). Every page works for any of the 30 teams and any target."""

from flask import Blueprint, render_template, request

from ... import config
from ...plotting import to_json
from . import charts, narrative, selection
from .dataset import team_choices, window_label
from .methods import DEFAULT_HYBRID, FAST_METHODS, HYBRID, METHODS, MODULES
from .variables import (
    CONTEXT,
    DEFAULT_TARGET,
    DEFAULT_WINDOW,
    EXCLUDED_BY_DESIGN,
    FEATURE_STATS,
    LEAKAGE_IDENTITIES,
    MODES,
    STATS,
    TARGETS,
    TOP_OPTIONS,
    WINDOWS,
)

bp = Blueprint("feature_selection", __name__, url_prefix="/projeto-3")

# Columns shown in the detailed table of each technique: (column, header, format).
METHOD_COLUMNS = {
    "pearson": [("r", "r", "num3"), ("p_value", "Valor-p", "pval"), ("ci_low", "IC 95% inf.", "num3"),
                ("ci_high", "IC 95% sup.", "num3"), ("class", "Classificação", "text")],
    "spearman": [("rho", "ρ", "num3"), ("p_value", "Valor-p", "pval"), ("gap", "|ρ| − |r|", "num3"),
                 ("class", "Classificação", "text"), ("monotonic_nonlinear", "Monotônica não linear", "bool")],
    "significance": [("beta_full", "β (modelo completo)", "num3"), ("se_full", "Erro-padrão", "num3"),
                     ("t_full", "t", "num"), ("p_full", "Valor-p", "pval"), ("beta_final", "β (modelo final)", "num3"),
                     ("p_final", "Valor-p final", "pval"), ("status", "Eliminação backward", "text")],
    "vif": [("vif_initial", "VIF inicial", "num1"), ("class", "Multicolinearidade", "text"), ("status", "Eliminação", "text"),
            ("vif_final", "VIF final", "num1"), ("relevance", "|ρ| com o alvo", "num")],
    "mutual_info": [("mi", "IM (nats)", "num3"), ("mi_std", "Desvio entre sementes", "num3"), ("share", "% do total", "pct"),
                    ("abs_r", "|r| Pearson", "num"), ("irrelevant", "IM ≈ 0", "bool"), ("nonlinear", "Indício não linear", "bool")],
    "random_forest": [("importance", "Importância (%)", "num"), ("importance_std", "Desvio entre árvores", "num"),
                      ("cumulative", "Acumulada (%)", "num"), ("core", "Núcleo de 80%", "bool"),
                      ("above_uniform", "Acima do uniforme", "bool")],
    "permutation": [("increase", "Aumento do MAE", "num3"), ("increase_std", "Desvio entre divisões", "num3"),
                    ("folds_positive", "Divisões com aumento > 0", "int"), ("useful", "Útil fora da amostra", "bool")],
    "lasso": [("coef", "Coeficiente (padronizado)", "num3"), ("entry_alpha", "λ de entrada", "num4"),
              ("selected", "Selecionada", "bool")],
}


def _choice(name, options, default):
    value = request.args.get(name, default)
    return value if value in options else default


def _common():
    teams = team_choices()
    codes = [code for code, _ in teams]
    team = _choice("team", codes, "NYK")
    target = _choice("target", TARGETS, DEFAULT_TARGET)
    mode = _choice("mode", list(MODES), "next")
    window = _choice("window", list(WINDOWS), DEFAULT_WINDOW)
    group = [(code, name) for code, name in teams if code in config.TEAM_CODES]
    others = [(code, name) for code, name in teams if code not in config.TEAM_CODES]
    return {
        "team": team,
        "target": target,
        "mode": mode,
        "window": window,
        "team_groups": [("Times do grupo", group), ("Demais times da NBA", others)],
        "target_choices": [(key, f"{meta['label']} ({meta['abbr']})") for key, meta in STATS.items()],
        "mode_choices": list(MODES.items()),
        "window_choices": list(WINDOWS.items()),
        "window_text": window_label(window) if mode == "next" else "mesmo jogo",
        "target_meta": STATS[target],
    }


def _labels(analysis):
    return {f: analysis.label(f) for f in analysis.frame.features}


def _pipeline(analysis):
    removed = analysis.pool.removed
    initial = len(analysis.frame.features)
    stages = {"Conjunto inicial": initial}
    remaining = initial
    for stage in ("Vazamento de dados", "Baixa variabilidade", "Dependência linear exata"):
        remaining -= sum(1 for r in removed if r["stage"] == stage)
        stages[f"Após: {stage.lower()}"] = remaining
    return stages


@bp.route("/")
def overview():
    common = _common()
    return render_template(
        "feature_selection/overview.html",
        **common,
        methods=METHODS,
        hybrid=HYBRID,
        stats=FEATURE_STATS,
        context_vars=CONTEXT,
        excluded=EXCLUDED_BY_DESIGN,
        modes=MODES,
        windows=WINDOWS,
        identities=LEAKAGE_IDENTITIES,
        team_count=len(team_choices()),
    )


@bp.route("/selecao")
def explorer():
    common = _common()
    chosen = [key for key in request.args.getlist("methods") if key in MODULES] or list(DEFAULT_HYBRID)
    top = int(_choice("top", [str(t) for t in TOP_OPTIONS], "5"))
    analysis = selection.analyse(common["team"], common["target"], common["mode"], common["window"])
    hybrid_table, ranks = selection.hybrid_ranking(analysis, chosen)
    final = selection.final_selection(analysis, hybrid_table, top)
    labels = _labels(analysis)
    sets = [(f"TOP {top} — {METHODS[k].short}", "method", analysis.results[k].top(top)) for k in chosen]
    sets += [
        (f"TOP {top} — ranking híbrido", "hybrid", list(hybrid_table.index[:top])),
        (f"Seleção definitiva ({len(final['features'])} variáveis)", "final", final["features"]),
        (f"Todas as {analysis.pool.X.shape[1]} candidatas", "all", list(analysis.pool.X.columns)),
    ]
    evaluation = selection.evaluate_sets(analysis, sets)
    tops = {
        key: {k: [labels[f] for f in analysis.results[key].top(k)] for k in TOP_OPTIONS}
        for key in MODULES
    }
    tops["hybrid"] = {k: [labels[f] for f in hybrid_table.index[:k]] for k in TOP_OPTIONS}
    return render_template(
        "feature_selection/explorer.html",
        **common,
        analysis=analysis,
        frame=analysis.frame,
        labels=labels,
        long_labels={f: analysis.long_label(f) for f in analysis.frame.features},
        methods=METHODS,
        all_methods=list(MODULES),
        chosen=chosen,
        top=top,
        top_choices=[(str(t), f"TOP {t}") for t in TOP_OPTIONS],
        hybrid_table=hybrid_table,
        ranks=ranks,
        final=final,
        evaluation=evaluation,
        tops=tops,
        pipeline=_pipeline(analysis),
        texts=narrative.explorer_texts(analysis, hybrid_table, ranks, final, evaluation, top),
        consistency_chart=to_json(charts.consistency_chart(ranks, hybrid_table, labels)),
        evaluation_chart=to_json(charts.evaluation_chart(evaluation, STATS[common["target"]]["unit"])),
        pipeline_chart=to_json(charts.removed_summary_chart(_pipeline(analysis))),
    )


@bp.route("/metodos")
def methods_page():
    common = _common()
    method_key = _choice("method", list(MODULES), "pearson")
    top = int(_choice("top", [str(t) for t in TOP_OPTIONS], "5"))
    analysis = selection.analyse(common["team"], common["target"], common["mode"], common["window"])
    result = analysis.results[method_key]
    method = METHODS[method_key]
    labels = _labels(analysis)
    top_feature = result.order[0]
    return render_template(
        "feature_selection/methods.html",
        **common,
        analysis=analysis,
        frame=analysis.frame,
        labels=labels,
        long_labels={f: analysis.long_label(f) for f in analysis.frame.features},
        method=method,
        method_key=method_key,
        method_choices=[(key, meta.label) for key, meta in METHODS.items()],
        top=top,
        top_choices=[(str(t), f"TOP {t}") for t in TOP_OPTIONS],
        result=result,
        columns=METHOD_COLUMNS[method_key],
        cutoffs=narrative.cutoff_texts(result, method, labels, top),
        summary=narrative.method_summary(result, method, analysis, top),
        bar_chart=to_json(charts.method_bar(result, method, labels, top)),
        path_chart=to_json(charts.lasso_path_chart(result, labels, result.extra["alpha"])) if method_key == "lasso" else None,
        relation_chart=to_json(charts.relation_scatter(
            analysis.frame, top_feature, analysis.long_label(top_feature), STATS[common["target"]]["label"],
            STATS[common["target"]]["unit"])),
        top_feature=top_feature,
        hybrid=HYBRID,
    )


@bp.route("/diagnostico")
def diagnostics():
    common = _common()
    analysis = selection.analyse(common["team"], common["target"], common["mode"], common["window"])
    hybrid_table, ranks = selection.hybrid_ranking(analysis, DEFAULT_HYBRID)
    final = selection.final_selection(analysis, hybrid_table, 5)
    curve = selection.complexity_curve(analysis, list(hybrid_table.index))
    stability = selection.stability(common["team"], common["target"], common["mode"], common["window"])
    checks = selection.diagnostics(analysis, hybrid_table, final, curve, stability)
    labels = _labels(analysis)
    X = analysis.pool.X
    corr = X.corr().abs()
    pairs = sorted(
        ((a, b, float(corr.loc[a, b])) for i, a in enumerate(X.columns) for b in X.columns[i + 1:] if corr.loc[a, b] >= 0.8),
        key=lambda item: -item[2],
    )
    return render_template(
        "feature_selection/diagnostics.html",
        **common,
        analysis=analysis,
        frame=analysis.frame,
        labels=labels,
        long_labels={f: analysis.long_label(f) for f in analysis.frame.features},
        checks=checks,
        summary=narrative.diagnostics_summary(checks),
        removed=analysis.pool.removed,
        pairs=pairs,
        final=final,
        hybrid_table=hybrid_table,
        stability=stability,
        vif=analysis.results["vif"],
        curve=curve,
        corr_chart=to_json(charts.correlation_matrix(X, labels)),
        vif_chart=to_json(charts.method_bar(analysis.results["vif"], METHODS["vif"], labels, 5, limit=len(X.columns))),
        curve_chart=to_json(charts.complexity_chart(curve, labels)),
        stability_chart=to_json(charts.stability_chart(stability, labels)),
    )


@bp.route("/times")
def teams():
    common = _common()
    cross = selection.cross_team(common["target"], common["mode"], common["window"])
    tops = cross["tops"]
    team = common["team"]
    similarity = sorted(
        ((other, selection.jaccard(tops[team], tops[other])) for other in tops if other != team), key=lambda item: -item[1]
    )
    return render_template(
        "feature_selection/teams.html",
        **common,
        cross=cross,
        similarity=similarity,
        texts=narrative.cross_team_texts(cross, team, common["target"]),
        jaccard_note=narrative.jaccard_note(),
        fast_methods=[METHODS[k].short for k in FAST_METHODS],
        heatmap=to_json(charts.cross_team_heatmap(cross, [team])),
        frequency=to_json(charts.frequency_chart(cross)),
    )


@bp.route("/relatorio")
def report():
    common = _common()
    analysis = selection.analyse(common["team"], common["target"], common["mode"], common["window"])
    hybrid_table, ranks = selection.hybrid_ranking(analysis, DEFAULT_HYBRID)
    final = selection.final_selection(analysis, hybrid_table, 5)
    labels = _labels(analysis)
    sets = [("Seleção definitiva", "final", final["features"])]
    evaluation = selection.evaluate_sets(analysis, sets)
    return render_template(
        "feature_selection/report.html",
        **common,
        analysis=analysis,
        frame=analysis.frame,
        labels=labels,
        methods=METHODS,
        hybrid=HYBRID,
        modules=MODULES,
        hybrid_table=hybrid_table,
        final=final,
        evaluation=evaluation,
        pipeline=_pipeline(analysis),
    )

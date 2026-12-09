"""Smoke and correctness tests. Run with: python -m pytest"""

import numpy as np
import pandas as pd
import pytest

from nba_analysis import config, create_app, stats
from nba_analysis.data import get_dataset, load_raw
from nba_analysis.formatting import number, p_value, percent
from nba_analysis.projects import PROJECTS
from nba_analysis.projects.clustering import algorithms, evaluation, profiling
from nba_analysis.projects.exploratory import missing, outliers, quality

PAGES = [
    "/",
    "/projeto-1/",
    "/projeto-1/base",
    "/projeto-1/dicionario",
    "/projeto-1/qualidade/especiais",
    "/projeto-1/qualidade/ausentes",
    "/projeto-1/qualidade/ausentes?mechanism=MNAR&target=blocks&rate=0.05&seed=3",
    "/projeto-1/qualidade/outliers",
    "/projeto-1/qualidade/outliers?scope=PHX&column=minutes&k=3",
    "/projeto-1/descritiva",
    "/projeto-1/descritiva?variable=steals&team=PHX&scale=z",
    "/projeto-1/assimetria",
    "/projeto-1/cv",
    "/projeto-1/iqr",
    "/projeto-1/sintese",
    "/projeto-1/descritiva?variable=invalid&team=invalid",
    "/projeto-2/",
    "/projeto-2/parte-1/kmeans",
    "/projeto-2/parte-1/kmeans?k=4&features=offense&x=rebounds&y=points&var=blocks&team=PHX&cluster=2",
    "/projeto-2/parte-1/teoria",
    "/projeto-2/parte-2/algoritmos",
    "/projeto-2/parte-2/algoritmos?algorithm=dbscan",
    "/projeto-2/parte-2/algoritmos?algorithm=dbscan&eps=1.50&min_samples=3&cluster=ruido",
    "/projeto-2/parte-2/algoritmos?algorithm=gmm&covariance=full&k=4",
    "/projeto-2/parte-2/algoritmos?algorithm=spectral&k=2&features=defense",
    "/projeto-2/parte-2/comparacao",
    "/projeto-2/parte-2/comparacao?k=2&features=offense",
    "/projeto-2/parte-2/teoria",
    "/projeto-2/parte-3/times",
    "/projeto-2/parte-3/times?algorithm=hierarchical&linkage=average&k=5",
    "/projeto-2/parte-3/times?algorithm=dbscan",
    "/projeto-2/parte-3/comparacao",
    "/projeto-2/conclusao",
    "/projeto-2/parte-1/kmeans?k=99&algorithm=xxx&features=xxx",
]


@pytest.fixture(scope="module")
def client():
    return create_app().test_client()


@pytest.mark.parametrize("url", PAGES)
def test_pages_render(client, url):
    response = client.get(url)
    assert response.status_code == 200
    assert "<html lang=\"pt-BR\">" in response.get_data(as_text=True)


def test_treatment():
    df = get_dataset()
    assert len(df) == len(load_raw())
    assert pd.api.types.is_datetime64_any_dtype(df["game_date"])
    assert set(df["win"].unique()) <= {0, 1}
    assert set(df["is_home"].unique()) == {0, 1}
    assert df["team"].isna().sum() == 0
    assert {"points", "rebounds", "three_pointers_made"} <= set(df.columns)


def test_win_loss_text_is_converted():
    from nba_analysis.data import _encode_win_loss

    encoded, how = _encode_win_loss(pd.Series(["W", "L", " w "]))
    assert how == "mapped"
    assert encoded.tolist() == [1, 0, 1]


def test_describe_matches_pandas():
    values = get_dataset().query("team == 'NYK'")["points"]
    d = stats.describe(values)
    assert d["mean"] == pytest.approx(values.mean())
    assert d["median"] == pytest.approx(values.median())
    assert d["std"] == pytest.approx(values.std())
    assert d["var"] == pytest.approx(values.var())
    assert d["q1"] == pytest.approx(values.quantile(0.25))
    assert d["q3"] == pytest.approx(values.quantile(0.75))


def test_skewness_matches_pandas():
    values = get_dataset().query("team == 'PHX'")["rebounds"]
    assert stats.skewness(values)["G1"] == pytest.approx(values.skew())


def test_iqr_outliers_match_boxplot():
    summary = stats.team_variable_summary()
    for variable in config.VARIABLE_KEYS:
        for team in config.TEAM_CODES:
            assert summary[variable][team]["iqr"]["matches_boxplot"]


def test_consistency_rules_pass():
    assert all(rule["ok"] for rule in quality.consistency_rules())


def test_grubbs_finds_planted_outlier():
    rng = np.random.default_rng(0)
    x = np.append(rng.normal(100, 5, 80), 160)
    mask, _ = outliers.grubbs_outliers(x)
    assert mask[-1] and mask.sum() == 1


def test_missing_tests():
    assert not missing.real_data_tests()["little"]["applicable"]
    mar = missing.run_simulation("MAR", "points", "assists", 0.2, 42)
    assert mar["little"]["p_value"] < 0.05
    assert mar["fairclough"]["models"][0]["reject"]


def test_health_route(client):
    response = client.get("/saude")
    assert response.status_code == 200
    body = response.get_json()
    assert body["status"] == "ok"
    assert body["linhas"] == len(get_dataset())
    assert body["times_do_grupo"] == config.TEAM_CODES


def test_number_formatting():
    assert number(1234.567) == "1.234,57"
    assert number(-0.5) == "−0,50"
    assert percent(12.346) == "12,35%"
    assert p_value(0.00001) == "< 0,0001"


def test_every_project_section_renders(client):
    for project in PROJECTS:
        for group in project.nav:
            for item in group.items:
                with client.application.test_request_context():
                    from flask import url_for

                    url = url_for(item.endpoint)
                assert client.get(url).status_code == 200, url


def test_legacy_urls_redirect_to_project_1(client):
    response = client.get("/descritiva?variable=blocks&team=PHX")
    assert response.status_code == 301
    assert response.headers["Location"].endswith("/projeto-1/descritiva?variable=blocks&team=PHX")


def test_sidebar_groups_sections_by_project(client):
    html = client.get("/projeto-2/parte-1/kmeans").get_data(as_text=True)
    assert html.count('<details class="nav-project') == len(PROJECTS)
    assert 'nav-project is-current" open' in html


def test_kmeans_clusters_are_ordered_by_points():
    result = algorithms.run("group_games", "all", "kmeans", 4)
    frame = profiling.get_frame("group_games")
    means = [frame.loc[result.labels == c, "points"].mean() for c in result.cluster_ids]
    assert means == sorted(means, reverse=True)
    assert -1 <= result.silhouette <= 1
    assert result.params == {"n_clusters": 4, "init": "k-means++", "n_init": 100, "random_state": 42}


def test_kmeans_is_reproducible():
    first = algorithms._run_cached.__wrapped__("group_games", "all", "kmeans", 3, ())
    second = algorithms._run_cached.__wrapped__("group_games", "all", "kmeans", 3, ())
    assert np.array_equal(first.labels, second.labels)


def test_highlights_cover_required_items():
    result = algorithms.run("group_games", "all", "kmeans", 3)
    titles = [item["title"] for item in profiling.highlights(result)]
    assert len(titles) == 6
    assert "Cluster com maior pontuação" in titles
    assert "Cluster com características equilibradas" in titles


@pytest.mark.parametrize("algorithm", list(algorithms.ALGORITHMS))
def test_every_algorithm_runs_on_every_dataset(algorithm):
    for dataset in ("group_games", "league_teams"):
        result = algorithms.run(dataset, "all", algorithm, 3)
        assert result.labels.shape == (len(profiling.get_frame(dataset)),)
        assert result.n_clusters >= 1
        if algorithm != "dbscan":
            assert result.n_clusters == 3


def test_dbscan_noise_and_metrics():
    result = algorithms.run("group_games", "all", "dbscan", eps="1.50", min_samples="3")
    assert result.noise > 0
    assert np.isnan(result.silhouette_values[result.labels == -1]).all()


def test_recommend_k_prefers_best_silhouette_with_tolerance():
    rows = [
        {"k": 2, "silhouette": 0.20, "min_share": 30, "required": True},
        {"k": 3, "silhouette": 0.195, "min_share": 20, "required": True},
        {"k": 4, "silhouette": 0.15, "min_share": 10, "required": True},
    ]
    assert evaluation.recommend_k(rows)["k"] == 3
    rows[1]["silhouette"] = 0.17
    assert evaluation.recommend_k(rows)["k"] == 2


def test_team_level_evolution_assigns_every_team_each_month():
    result = algorithms.run("league_teams", "all", "kmeans", 3)
    evolution = profiling.evolution(result)
    months = len(evolution["months"])
    totals = [sum(series[i] for series in evolution["series"].values()) for i in range(months)]
    assert totals == [30] * months


# ----------------------------------------------------------------------------
# Projeto 3 — feature selection
# ----------------------------------------------------------------------------

from nba_analysis.projects.feature_selection import dataset as fs_dataset  # noqa: E402
from nba_analysis.projects.feature_selection import preprocessing as fs_pre  # noqa: E402
from nba_analysis.projects.feature_selection import selection as fs_selection  # noqa: E402
from nba_analysis.projects.feature_selection.methods import DEFAULT_HYBRID, METHODS, MODULES  # noqa: E402

FS_PAGES = [
    "/projeto-3/",
    "/projeto-3/selecao",
    "/projeto-3/selecao?team=BOS&target=assists&mode=next&window=season&top=10&methods=pearson&methods=lasso",
    "/projeto-3/selecao?team=PHX&target=rebounds&mode=same&top=3",
    "/projeto-3/metodos?method=significance",
    "/projeto-3/metodos?method=lasso&team=LAL&target=three_pointers_made&window=1",
    "/projeto-3/diagnostico",
    "/projeto-3/relatorio?team=DEN&target=turnovers",
    "/projeto-3/selecao?team=XXX&target=yyy&mode=zzz&window=7&top=99&methods=nope",
]


@pytest.mark.parametrize("url", FS_PAGES)
def test_feature_selection_pages_render(client, url):
    assert client.get(url).status_code == 200


def test_next_game_features_use_only_previous_games():
    frame = fs_dataset.build("NYK", "points", "next", "1")
    games = fs_dataset.enriched_games()
    nyk = games[games["team"] == "NYK"].sort_values("game_date").reset_index(drop=True)
    # With a 1-game window, the feature of row i is the value of game i - 1 (never the game itself).
    shifted = nyk["points"].shift(1).dropna().reset_index(drop=True)
    assert np.allclose(frame.X["points_prev"].to_numpy(), shifted.to_numpy()[-len(frame.X):])
    assert "points" not in frame.X.columns


def test_same_game_mode_removes_box_score_identities():
    pool = fs_pre.build_pool("NYK", "points", "same", "5")
    removed = {r["feature"] for r in pool.removed if r["stage"] == "Vazamento de dados"}
    assert {"field_goals_made", "three_pointers_made", "free_throws_made", "plus_minus"} <= removed


def test_pool_has_no_exact_linear_dependence():
    pool = fs_pre.build_pool("PHX", "assists", "next", "5")
    assert np.isfinite(fs_pre.vif_table(pool.X)).all()


def test_every_method_ranks_every_candidate():
    analysis = fs_selection.analyse("NYK", "points", "next", "5")
    n = len(analysis.pool.features)
    for key in MODULES:
        ranks = analysis.results[key].table["rank"]
        assert len(ranks) == n and ranks.min() == 1 and ranks.max() <= n
        assert set(analysis.results[key].table.index) == set(analysis.pool.features)


def test_hybrid_and_final_selection_are_consistent():
    analysis = fs_selection.analyse("NYK", "points", "next", "5")
    hybrid_table, ranks = fs_selection.hybrid_ranking(analysis, DEFAULT_HYBRID)
    assert list(ranks.columns) == DEFAULT_HYBRID
    assert hybrid_table["mean_rank"].is_monotonic_increasing or hybrid_table["rank"].is_monotonic_increasing
    final = fs_selection.final_selection(analysis, hybrid_table, 5)
    X = analysis.pool.X[final["features"]]
    assert len(final["features"]) <= 5
    assert (X.corr().abs().where(~np.eye(len(X.columns), dtype=bool)).max().max() < 0.8) or len(X.columns) < 2
    assert (final["vif"] <= 5 + 1e-9).all()


def test_selection_works_for_any_team():
    teams = [code for code, _ in fs_dataset.team_choices()]
    assert len(teams) == 30
    for team in ("ATL", "UTA"):
        analysis = fs_selection.analyse(team, "steals", "next", "3", fast=True)
        assert analysis.frame.team == team and analysis.frame.n > 50


def test_methods_have_criteria_tables():
    for method in METHODS.values():
        assert method.criteria and method.formula and method.limitations


def test_cross_team_page_reads_precomputed_cache():
    fs_selection.cross_team.cache_clear()
    cross = fs_selection.cross_team("points", "next", "5")
    assert cross["source"] == "cache"
    assert len(cross["tops"]) == 30 and all(len(top) == 5 for top in cross["tops"].values())


def test_cross_team_cache_matches_live_computation():
    entry = fs_selection._cross_team_cache()[fs_selection.cache_key("assists", "next", "5", 5)]
    live = fs_selection.compute_cross_team("assists", "next", "5", 5)
    assert entry["tops"] == live["tops"], "cache outdated: run python -m nba_analysis.projects.feature_selection.precompute"


def test_every_cross_team_combination_is_cached():
    from nba_analysis.projects.feature_selection.precompute import combinations

    cache = fs_selection._cross_team_cache()
    assert all(fs_selection.cache_key(t, m, w, 5) in cache for t, m, w in combinations())

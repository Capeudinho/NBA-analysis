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

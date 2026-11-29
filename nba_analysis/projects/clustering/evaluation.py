"""Model selection and comparison: K comparison, DBSCAN parameter scan, algorithm comparison,
K-Means initialization sensitivity and a step-by-step K-Means demonstration."""

from functools import lru_cache

import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score, pairwise_distances, silhouette_score

from ... import config
from .algorithms import ALGORITHMS, K_OPTIONS, REQUIRED_K, run
from .datasets import FEATURE_SETS, get_frame, standardize

SILHOUETTE_TOLERANCE = 0.01
MIN_CLUSTER_SHARE = 5.0
MAX_NOISE_SHARE = 20.0  # DBSCAN silhouettes ignore noise; above this share they are not comparable
DBSCAN_MIN_SAMPLES_GRID = [3, 4, 5, 8, 14]
LARGE_DATASET = 1000  # above this size the DBSCAN search uses a coarser grid to keep pages responsive


def eps_grid(n):
    step = 0.05 if n <= LARGE_DATASET else 0.1
    return np.round(np.arange(0.5, 4.0 + step / 2, step), 2)


def min_samples_grid(n):
    return DBSCAN_MIN_SAMPLES_GRID if n <= LARGE_DATASET else [4, 8, 14]


def silhouette_level(value):
    """Kaufman & Rousseeuw (1990) reading of the average silhouette."""
    if value != value:  # NaN
        return "indefinido"
    if value > 0.70:
        return "estrutura forte"
    if value > 0.50:
        return "estrutura razoável"
    if value > 0.25:
        return "estrutura fraca"
    return "sem estrutura substancial"


def _sizes(result):
    counts = np.bincount(result.labels[result.labels >= 0], minlength=result.n_clusters)
    return counts.tolist()


@lru_cache(maxsize=128)
def k_comparison(dataset_key, features_key, algorithm, options=()):
    raw = dict(options)
    rows = []
    for k in K_OPTIONS:
        result = run(dataset_key, features_key, algorithm, k, **raw)
        sizes = _sizes(result)
        rows.append(
            {
                "k": k,
                "n_clusters": result.n_clusters,
                "silhouette": result.silhouette,
                "davies_bouldin": result.davies_bouldin,
                "calinski_harabasz": result.calinski_harabasz,
                "sizes": sizes,
                "min_share": min(sizes) / result.n * 100 if sizes else 0.0,
                "inertia": result.extra.get("inertia"),
                "bic": result.extra.get("bic"),
                "required": k in REQUIRED_K,
            }
        )
    return rows


def recommend_k(rows):
    """Best silhouette among K = 2, 3, 4; near-ties (< 0.01) go to the larger, more informative K,
    as long as every cluster keeps at least 5% of the observations."""
    candidates = [r for r in rows if r["required"] and r["silhouette"] == r["silhouette"]]
    if not candidates:
        return None
    best = max(r["silhouette"] for r in candidates)
    eligible = [
        r for r in candidates if r["silhouette"] >= best - SILHOUETTE_TOLERANCE and r["min_share"] >= MIN_CLUSTER_SHARE
    ]
    if not eligible:
        eligible = [max(candidates, key=lambda r: r["silhouette"])]
    chosen = max(eligible, key=lambda r: r["k"])
    top = max(candidates, key=lambda r: r["silhouette"])
    return {"k": chosen["k"], "silhouette": chosen["silhouette"], "best_k": top["k"], "best_silhouette": top["silhouette"]}


@lru_cache(maxsize=32)
def dbscan_scan(dataset_key, features_key, min_samples):
    """Number of clusters, noise share and silhouette across eps, for a fixed min_samples."""
    frame = get_frame(dataset_key)
    Z, _, _ = standardize(frame[FEATURE_SETS[features_key]["variables"]].to_numpy(dtype=float))
    distances = pairwise_distances(Z)
    rows = []
    for eps in eps_grid(len(Z)):
        # DBSCAN on the precomputed matrix gives the same result and avoids recomputing neighbours.
        labels = DBSCAN(eps=float(eps), min_samples=min_samples, metric="precomputed").fit(distances).labels_
        mask = labels != -1
        n_clusters = len(set(labels[mask]))
        noise = float((~mask).mean() * 100)
        silhouette = np.nan
        # Only partitions that can enter the K = 2, 3, 4 comparison need the (quadratic) silhouette.
        if n_clusters in REQUIRED_K and noise <= 50 and mask.sum() > n_clusters:
            silhouette = silhouette_score(distances[np.ix_(mask, mask)], labels[mask], metric="precomputed")
        rows.append({"eps": float(eps), "n_clusters": n_clusters, "noise": noise, "silhouette": float(silhouette)})
    return rows


@lru_cache(maxsize=32)
def dbscan_best_by_k(dataset_key, features_key):
    """For K = 2, 3, 4: the (eps, min_samples) with the best silhouette that yields exactly K clusters
    with at most 50% noise — DBSCAN does not take K, so this is how it enters the K comparison."""
    frame = get_frame(dataset_key)
    Z, _, _ = standardize(frame[FEATURE_SETS[features_key]["variables"]].to_numpy(dtype=float))
    best = {}
    for min_samples in min_samples_grid(len(Z)):
        for row in dbscan_scan(dataset_key, features_key, min_samples):
            k = row["n_clusters"]
            if k in REQUIRED_K and row["noise"] <= 50 and row["silhouette"] == row["silhouette"]:
                if k not in best or row["silhouette"] > best[k]["silhouette"]:
                    labels = DBSCAN(eps=row["eps"], min_samples=min_samples).fit(Z).labels_
                    sizes = np.bincount(labels[labels >= 0]).tolist()
                    best[k] = {**row, "min_samples": min_samples, "sizes": sizes, "smallest": min(sizes)}
    return {k: best.get(k) for k in REQUIRED_K}


@lru_cache(maxsize=64)
def algorithm_comparison(dataset_key, features_key, k):
    """All five algorithms at the same K (DBSCAN with its automatic parameters)."""
    results = {key: run(dataset_key, features_key, key, k) for key in ALGORITHMS}
    reference = results["kmeans"].labels
    rows = []
    for key, result in results.items():
        sizes = _sizes(result)
        rows.append(
            {
                "algorithm": key,
                "label": ALGORITHMS[key].label,
                "n_clusters": result.n_clusters,
                "noise_share": result.noise / result.n * 100,
                "silhouette": result.silhouette,
                "davies_bouldin": result.davies_bouldin,
                "calinski_harabasz": result.calinski_harabasz,
                "min_share": min(sizes) / result.n * 100 if sizes else 0.0,
                "sizes": sizes,
                "ari_kmeans": float(adjusted_rand_score(reference, result.labels)),
                "params": result.params,
            }
        )
    keys = list(results)
    ari = {a: {b: float(adjusted_rand_score(results[a].labels, results[b].labels)) for b in keys} for a in keys}
    return {"rows": rows, "ari": ari, "results": results}


@lru_cache(maxsize=16)
def silhouette_grid(dataset_key, features_key):
    """Silhouette of every algorithm for K = 2, 3, 4 (DBSCAN: best configuration found for each K)."""
    grid = {}
    dbscan = dbscan_best_by_k(dataset_key, features_key)
    for key in ALGORITHMS:
        grid[key] = {}
        for k in REQUIRED_K:
            if key == "dbscan":
                best = dbscan[k]
                grid[key][k] = best["silhouette"] if best else np.nan
            else:
                grid[key][k] = run(dataset_key, features_key, key, k).silhouette
    return grid


def rank_configurations(dataset_key, features_key):
    """Every (algorithm, K) pair ordered by silhouette, ignoring degenerate partitions."""
    grid = silhouette_grid(dataset_key, features_key)
    dbscan = dbscan_best_by_k(dataset_key, features_key)
    n = len(get_frame(dataset_key))
    ranking = []
    for key, by_k in grid.items():
        for k, value in by_k.items():
            if value != value:
                continue
            if key == "dbscan":
                smallest = dbscan[k]["smallest"] / n * 100
                noise = dbscan[k]["noise"]
            else:
                result = run(dataset_key, features_key, key, k)
                smallest = min(_sizes(result)) / n * 100
                noise = 0.0
            reason = None
            if smallest < MIN_CLUSTER_SHARE:
                reason = f"cluster minúsculo (< {MIN_CLUSTER_SHARE:.0f}%)"
            elif noise > MAX_NOISE_SHARE:
                reason = f"ruído excessivo ({noise:.0f}% fora do cálculo)".replace(".", ",")
            ranking.append(
                {
                    "algorithm": key,
                    "label": ALGORITHMS[key].label,
                    "k": k,
                    "silhouette": value,
                    "smallest_share": smallest,
                    "noise_share": noise,
                    "degenerate": reason is not None,
                    "reason": reason,
                }
            )
    ranking.sort(key=lambda r: (r["degenerate"], -r["silhouette"]))
    return ranking


@lru_cache(maxsize=32)
def kmeans_initialization(dataset_key, features_key, k, runs=30):
    """Run K-Means once per seed with random and k-means++ starts to show initialization sensitivity."""
    frame = get_frame(dataset_key)
    Z, _, _ = standardize(frame[FEATURE_SETS[features_key]["variables"]].to_numpy(dtype=float))
    final = run(dataset_key, features_key, "kmeans", k)
    output = {"final_inertia": final.extra["inertia"], "strategies": {}}
    for init in ("random", "k-means++"):
        rows = []
        for seed in range(runs):
            model = KMeans(n_clusters=k, init=init, n_init=1, random_state=seed).fit(Z)
            rows.append(
                {
                    "seed": seed,
                    "inertia": float(model.inertia_),
                    "n_iter": int(model.n_iter_),
                    "ari_final": float(adjusted_rand_score(final.labels, model.labels_)),
                }
            )
        inertias = np.array([r["inertia"] for r in rows])
        output["strategies"][init] = {
            "rows": rows,
            "min": float(inertias.min()),
            "max": float(inertias.max()),
            "mean": float(inertias.mean()),
            "optimal_share": float(np.mean(inertias <= final.extra["inertia"] * 1.0005) * 100),
            "distinct": int(len(np.unique(np.round(inertias, 3)))),
        }
    return output


@lru_cache(maxsize=32)
def kmeans_n_init_study(dataset_key, features_key, k, values=(1, 10, 20, 50, 100)):
    """Best inertia reached with different numbers of restarts (k-means++, fixed random_state)."""
    frame = get_frame(dataset_key)
    Z, _, _ = standardize(frame[FEATURE_SETS[features_key]["variables"]].to_numpy(dtype=float))
    return [
        {"n_init": n, "inertia": float(KMeans(n_clusters=k, init="k-means++", n_init=n, random_state=config.RANDOM_SEED).fit(Z).inertia_)}
        for n in values
    ]


@lru_cache(maxsize=1)
def kmeans_demo(k=3, seed=7, max_iter=15):
    """Lloyd's algorithm written out on two standardized variables (points × assists of the group's games)."""
    frame = get_frame("group_games")
    variables = ["points", "assists"]
    Z, mean, std = standardize(frame[variables].to_numpy(dtype=float))
    rng = np.random.default_rng(seed)
    centers = Z[rng.choice(len(Z), size=k, replace=False)]
    steps = []
    labels = None
    for iteration in range(max_iter + 1):
        distances = ((Z[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        new_labels = distances.argmin(axis=1)
        cost = float(distances[np.arange(len(Z)), new_labels].sum())
        steps.append({"iteration": iteration, "centers": centers.copy(), "labels": new_labels.copy(), "cost": cost})
        if labels is not None and np.array_equal(labels, new_labels):
            break
        labels = new_labels
        centers = np.array([Z[labels == c].mean(axis=0) if np.any(labels == c) else centers[c] for c in range(k)])
    return {"Z": Z, "mean": mean, "std": std, "variables": variables, "steps": steps, "k": k}


def team_win_correlation(dataset_key="league_teams"):
    """Pearson correlation between each variable and the season win percentage of the 30 teams."""
    frame = get_frame(dataset_key)
    return {var: float(np.corrcoef(frame[var], frame["win_pct"])[0, 1]) for var in config.VARIABLE_KEYS}

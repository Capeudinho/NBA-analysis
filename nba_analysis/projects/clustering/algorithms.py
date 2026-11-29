"""The five clustering algorithms and a common way of running them.

Every run standardizes the selected variables (z-score), fits the algorithm, renumbers the
clusters so that cluster 1 is always the one with the highest mean points (stable labels
across K and algorithms) and computes the internal validation metrics.
"""

import warnings
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from scipy.cluster.hierarchy import linkage as scipy_linkage
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_samples, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

from ... import config
from .datasets import FEATURE_SETS, get_frame, standardize

K_OPTIONS = [2, 3, 4, 5, 6]
REQUIRED_K = [2, 3, 4]
KMEANS_N_INIT = 100
GMM_N_INIT = 10
LINKAGES = {
    "ward": "Ward (mínimo aumento da variância interna)",
    "complete": "Completa (maior distância entre pares)",
    "average": "Média (distância média entre pares)",
    "single": "Simples (menor distância entre pares)",
}
COVARIANCES = {
    "diag": "Diagonal (variâncias próprias, sem correlação)",
    "spherical": "Esférica (uma variância por componente)",
    "tied": "Compartilhada (mesma matriz para todos)",
    "full": "Completa (matriz própria por componente)",
}
EPS_OPTIONS = ["auto"] + [f"{value:.2f}" for value in np.arange(1.0, 3.51, 0.25)]
MIN_SAMPLES_OPTIONS = ["auto", "3", "5", "8", "14"]


@dataclass(frozen=True)
class Algorithm:
    key: str
    label: str
    short: str
    uses_k: bool
    family: str


ALGORITHMS = {
    "kmeans": Algorithm("kmeans", "K-Means", "K-Means", True, "Particional (centroides)"),
    "hierarchical": Algorithm("hierarchical", "Agrupamento hierárquico", "Hierárquico", True, "Hierárquico aglomerativo"),
    "dbscan": Algorithm("dbscan", "DBSCAN", "DBSCAN", False, "Baseado em densidade"),
    "gmm": Algorithm("gmm", "Gaussian Mixture Model (GMM)", "GMM", True, "Probabilístico (mistura de normais)"),
    "spectral": Algorithm("spectral", "Clustering espectral", "Espectral", True, "Baseado em grafos"),
}
OTHER_ALGORITHMS = ["hierarchical", "dbscan", "gmm", "spectral"]


@dataclass
class ClusterResult:
    dataset_key: str
    features_key: str
    algorithm: str
    params: dict
    variables: list
    labels: np.ndarray
    Z: np.ndarray
    n_clusters: int
    noise: int
    silhouette: float
    silhouette_values: np.ndarray
    davies_bouldin: float
    calinski_harabasz: float
    centers_z: np.ndarray
    extra: dict = field(default_factory=dict)

    @property
    def cluster_ids(self):
        return list(range(self.n_clusters))

    @property
    def n(self):
        return int(self.labels.size)


def knee_point(sorted_values):
    """Point of maximum distance between an increasing curve and its chord."""
    y = np.asarray(sorted_values, dtype=float)
    if y.size < 3 or y[-1] == y[0]:
        return float(y[-1])
    x = np.linspace(0, 1, y.size)
    gap = x - (y - y[0]) / (y[-1] - y[0])
    return float(y[int(np.argmax(gap))])


def spectral_neighbors(n):
    return max(5, int(round(np.sqrt(n))))


def dbscan_defaults(n, d):
    return min(2 * d, max(3, int(round(n / 10))))


def resolve_params(algorithm, k, n, d, raw):
    """Turn user-facing options into the exact parameters passed to scikit-learn."""
    params = {}
    if algorithm == "kmeans":
        params = {"n_clusters": k, "init": "k-means++", "n_init": KMEANS_N_INIT, "random_state": config.RANDOM_SEED}
    elif algorithm == "hierarchical":
        link = raw.get("linkage", "ward")
        params = {"n_clusters": k, "linkage": link if link in LINKAGES else "ward", "metric": "euclidean"}
    elif algorithm == "gmm":
        cov = raw.get("covariance", "diag")
        params = {
            "n_components": k,
            "covariance_type": cov if cov in COVARIANCES else "diag",
            "n_init": GMM_N_INIT,
            "random_state": config.RANDOM_SEED,
        }
    elif algorithm == "spectral":
        params = {
            "n_clusters": k,
            "affinity": "nearest_neighbors",
            "n_neighbors": spectral_neighbors(n),
            "assign_labels": "cluster_qr",
            "random_state": config.RANDOM_SEED,
        }
    elif algorithm == "dbscan":
        min_samples = raw.get("min_samples", "auto")
        params["min_samples"] = int(min_samples) if str(min_samples).isdigit() else dbscan_defaults(n, d)
        params["min_samples_auto"] = not str(min_samples).isdigit()
        eps = raw.get("eps", "auto")
        try:
            params["eps"] = float(eps)
            params["eps_auto"] = False
        except (TypeError, ValueError):
            params["eps"] = None
            params["eps_auto"] = True
    return params


def _relabel(labels, frame):
    """Renumber clusters by decreasing mean points (noise stays -1)."""
    ids = [c for c in np.unique(labels) if c != -1]
    order = sorted(ids, key=lambda c: -frame.loc[labels == c, "points"].mean())
    mapping = {old: new for new, old in enumerate(order)}
    mapping[-1] = -1
    return np.array([mapping[c] for c in labels], dtype=int), mapping


def _fit(algorithm, params, Z):
    extra = {}
    if algorithm == "kmeans":
        model = KMeans(**params).fit(Z)
        extra.update(inertia=float(model.inertia_), n_iter=int(model.n_iter_))
        return model.labels_, extra
    if algorithm == "hierarchical":
        model = AgglomerativeClustering(**params).fit(Z)
        extra["linkage_matrix"] = scipy_linkage(Z, method=params["linkage"], metric="euclidean")
        return model.labels_, extra
    if algorithm == "gmm":
        try:
            model = GaussianMixture(**params).fit(Z)
        except ValueError:
            params["reg_covar"] = 1e-3  # stabilises covariances estimated from few points
            model = GaussianMixture(**params).fit(Z)
        probabilities = model.predict_proba(Z)
        extra.update(
            bic=float(model.bic(Z)),
            aic=float(model.aic(Z)),
            probabilities=probabilities,
            converged=bool(model.converged_),
            n_iter=int(model.n_iter_),
        )
        return probabilities.argmax(axis=1), extra
    if algorithm == "spectral":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # disconnected-graph warning for very small datasets
            model = SpectralClustering(**params).fit(Z)
        return model.labels_, extra
    if algorithm == "dbscan":
        distances, _ = NearestNeighbors(n_neighbors=params["min_samples"]).fit(Z).kneighbors(Z)
        k_distances = np.sort(distances[:, -1])
        if params["eps"] is None:
            params["eps"] = round(knee_point(k_distances), 2)
        model = DBSCAN(eps=params["eps"], min_samples=params["min_samples"]).fit(Z)
        extra["k_distances"] = k_distances
        extra["core_count"] = int(len(model.core_sample_indices_))
        return model.labels_, extra
    raise KeyError(algorithm)


def _metrics(Z, labels):
    mask = labels != -1
    clusters = np.unique(labels[mask])
    values = np.full(labels.size, np.nan)
    if clusters.size < 2 or mask.sum() <= clusters.size:
        return np.nan, values, np.nan, np.nan
    values[mask] = silhouette_samples(Z[mask], labels[mask])
    return (
        float(silhouette_score(Z[mask], labels[mask])),
        values,
        float(davies_bouldin_score(Z[mask], labels[mask])),
        float(calinski_harabasz_score(Z[mask], labels[mask])),
    )


@lru_cache(maxsize=256)
def _run_cached(dataset_key, features_key, algorithm, k, raw_items):
    frame = get_frame(dataset_key)
    variables = FEATURE_SETS[features_key]["variables"]
    Z, _, _ = standardize(frame[variables].to_numpy(dtype=float))
    params = resolve_params(algorithm, k, len(frame), len(variables), dict(raw_items))
    labels, extra = _fit(algorithm, params, Z)
    relabeled, mapping = _relabel(np.asarray(labels), frame)
    if "probabilities" in extra:
        used = {old: new for old, new in mapping.items() if old != -1}
        reordered = np.zeros((len(relabeled), len(used)))
        for old, new in used.items():
            reordered[:, new] = extra["probabilities"][:, old]
        extra["probabilities"] = reordered / reordered.sum(axis=1, keepdims=True)
    n_clusters = int(len(set(relabeled)) - (1 if -1 in relabeled else 0))
    centers = np.array([Z[relabeled == c].mean(axis=0) for c in range(n_clusters)]) if n_clusters else np.empty((0, Z.shape[1]))
    silhouette, values, db, ch = _metrics(Z, relabeled)
    return ClusterResult(
        dataset_key=dataset_key,
        features_key=features_key,
        algorithm=algorithm,
        params={key: value for key, value in params.items()},
        variables=list(variables),
        labels=relabeled,
        Z=Z,
        n_clusters=n_clusters,
        noise=int((relabeled == -1).sum()),
        silhouette=silhouette,
        silhouette_values=values,
        davies_bouldin=db,
        calinski_harabasz=ch,
        centers_z=centers,
        extra=extra,
    )


def run(dataset_key, features_key, algorithm, k=3, **raw):
    """Cached entry point. ``raw`` holds algorithm options (linkage, covariance, eps, min_samples)."""
    if not ALGORITHMS[algorithm].uses_k:
        k = 0
    relevant = {
        "hierarchical": ("linkage",),
        "gmm": ("covariance",),
        "dbscan": ("eps", "min_samples"),
    }.get(algorithm, ())
    items = tuple(sorted((key, str(value)) for key, value in raw.items() if key in relevant))
    return _run_cached(dataset_key, features_key, algorithm, int(k), items)

"""Stage 1 building blocks: feature matrix, model selection, stability, null models, naming."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestCentroid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import HOUR_COLS

N_PCA = 8
PARKS_MIN_WEEKEND_RATIO = 1.7  # a 'parks & leisure' type must nearly double at weekends
WEEKEND_WEIGHT = 0.3  # weight of log(weekend/weekday volume) relative to the 48 Hellinger coords


def feature_matrix(profiles: pd.DataFrame) -> np.ndarray:
    """Hellinger coordinates: sqrt of the 48 hourly shares, plus a down-weighted weekend ratio.

    Euclidean distance between sqrt-shares is the Hellinger distance between two zones' daily
    demand distributions; it does not blow up rare night hours the way z-scoring would.
    """
    S = profiles[HOUR_COLS].to_numpy(dtype=float)
    lr = np.log(profiles["weekend_ratio"].clip(lower=1e-3).to_numpy())[:, None]
    return np.hstack([np.sqrt(S), WEEKEND_WEIGHT * lr])


def make_embedder(seed: int = 0) -> Pipeline:
    """Centre the Hellinger features and keep the first 8 principal components."""
    return Pipeline([("scale", StandardScaler(with_std=False)),
                     ("pca", PCA(n_components=N_PCA, random_state=seed))])


def fit_labels(method: str, Z: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    if method == "kmeans":
        return KMeans(k, n_init=20, random_state=seed).fit_predict(Z)
    if method == "ward":
        return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Z)
    if method == "gmm":
        return GaussianMixture(k, covariance_type="diag", n_init=5, random_state=seed).fit(Z).predict(Z)
    raise ValueError(method)


def gap_statistic(Z: np.ndarray, k: int, n_ref: int = 10, seed: int = 0) -> tuple[float, float]:
    """Tibshirani gap statistic with a uniform reference box in PCA space."""
    rng = np.random.default_rng(seed)

    def logw(X):
        return np.log(KMeans(k, n_init=10, random_state=seed).fit(X).inertia_)

    lo, hi = Z.min(0), Z.max(0)
    ref = np.array([logw(rng.uniform(lo, hi, Z.shape)) for _ in range(n_ref)])
    return float(ref.mean() - logw(Z)), float(ref.std() * np.sqrt(1 + 1 / n_ref))


def k_selection_table(Z: np.ndarray, ks=range(2, 11), seed: int = 0) -> pd.DataFrame:
    rows = []
    for k in ks:
        lab = fit_labels("kmeans", Z, k, seed)
        gap, gap_sd = gap_statistic(Z, k, seed=seed)
        bic = GaussianMixture(k, covariance_type="diag", n_init=5, random_state=seed).fit(Z).bic(Z)
        rows.append(
            dict(
                k=k,
                silhouette=silhouette_score(Z, lab),
                calinski_harabasz=calinski_harabasz_score(Z, lab),
                davies_bouldin=davies_bouldin_score(Z, lab),
                gap=gap,
                gap_sd=gap_sd,
                gmm_bic=bic,
            )
        )
    return pd.DataFrame(rows)


def bootstrap_ari(Z: np.ndarray, method: str, k: int, n_boot: int = 20, seed: int = 0) -> np.ndarray:
    """Stability: refit on bootstrap resamples, label *all* points, compare with the full-data fit.

    Out-of-sample points are assigned to the nearest bootstrap centroid, so the same procedure
    works for k-means, Ward and GMM.
    """
    rng = np.random.default_rng(seed)
    ref = fit_labels(method, Z, k, seed)
    aris = []
    for b in range(n_boot):
        idx = rng.integers(0, len(Z), len(Z))
        lab_b = fit_labels(method, Z[idx], k, seed + b + 1)
        if len(np.unique(lab_b)) < 2:
            aris.append(0.0)
            continue
        nc = NearestCentroid().fit(Z[idx], lab_b)
        aris.append(adjusted_rand_score(ref, nc.predict(Z)))
    return np.array(aris)


# ------------------------------------------------------------------ null models
def gaussian_null(Z: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Same mean and full covariance as the data, but a single Gaussian: no clusters by construction."""
    return rng.multivariate_normal(Z.mean(0), np.cov(Z, rowvar=False), size=len(Z))


def permutation_null(Z: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Each column shuffled independently: keeps marginals, destroys all joint structure."""
    return np.column_stack([rng.permutation(Z[:, j]) for j in range(Z.shape[1])])


# ------------------------------------------------------------------ naming
def name_clusters(stats: pd.DataFrame) -> list[str]:
    """Rule-based, reproducible plain-language names from cluster-level statistics.

    `stats` has one row per cluster with columns: median_volume, weekend_ratio,
    weekend_night_share, am_peak_share, pm_peak_share, n_airports, share_manhattan.
    Rules are applied greedily in a fixed order and a rule is skipped when no remaining cluster
    meets its condition (e.g. in winter there is no parks cluster). Income is deliberately NOT used.
    """
    names: list[str | None] = [None] * len(stats)
    remaining = list(range(len(stats)))

    def take(idx, label):
        names[idx] = label
        remaining.remove(idx)

    rules = [  # (eligible, score, label)
        (lambda i: True, lambda i: stats.median_volume[i],
         lambda i: "Core hubs: Midtown & airports" if stats.n_airports[i] > 0 else "Core hubs"),
        (lambda i: True, lambda i: stats.weekend_night_share[i], lambda i: "Nightlife"),
        (lambda i: stats.weekend_ratio[i] >= PARKS_MIN_WEEKEND_RATIO, lambda i: stats.weekend_ratio[i],
         lambda i: "Parks & leisure (weekend)"),
        (lambda i: True, lambda i: stats.am_peak_share[i] - stats.pm_peak_share[i] - stats.share_manhattan[i],
         lambda i: "Outer-borough commuter (AM origin)"),
        (lambda i: abs(np.log(stats.weekend_ratio[i])) <= np.log(1.15), lambda i: stats.share_manhattan[i],
         lambda i: "Manhattan residential (balanced week)"),
    ]
    for eligible, score, label in rules:
        cand = [i for i in remaining if eligible(i)]
        if cand:
            j = max(cand, key=score)
            take(j, label(j))
    for i in list(remaining):
        evening = stats.pm_peak_share[i] > stats.am_peak_share[i]
        take(i, "Downtown mixed (evening peak)" if evening else "Mixed residential")
    return names  # type: ignore[return-value]


def cluster_stats(S: np.ndarray, labels: np.ndarray, volume: np.ndarray, weekend_ratio: np.ndarray,
                  is_airport: np.ndarray, is_manhattan: np.ndarray) -> pd.DataFrame:
    """Per-cluster summary used for naming. S: (n, 48) hourly shares; volume: daily pickups."""
    rows = []
    for j in range(labels.max() + 1):
        m = labels == j
        cen = S[m].mean(0)
        rows.append(dict(cluster=j, median_volume=float(np.median(volume[m])),
                         weekend_ratio=float(np.median(weekend_ratio[m])),
                         weekend_night_share=float(cen[[46, 47, 24, 25, 26, 27]].sum()),
                         am_peak_share=float(cen[6:10].sum()), pm_peak_share=float(cen[17:21].sum()),
                         n_airports=int(is_airport[m].sum()), share_manhattan=float(is_manhattan[m].mean())))
    return pd.DataFrame(rows)

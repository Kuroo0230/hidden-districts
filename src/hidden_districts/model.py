"""Deployable model: assigns a zone's hourly demand profile to a mobility type (k-means, k=5)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from .clustering import cluster_stats, feature_matrix, make_embedder, name_clusters
from .data import HOUR_COLS, profile_from_counts

MODEL_VERSION = "1.0.0"


@dataclass
class MobilityTypeModel:
    k: int = 5
    seed: int = 42
    version: str = MODEL_VERSION
    names: list[str] = field(default_factory=list)
    trained_on: dict = field(default_factory=dict)

    def fit(self, profiles: pd.DataFrame, meta: pd.DataFrame) -> "MobilityTypeModel":
        df = profiles.merge(meta[["zone_id", "is_airport", "is_manhattan"]], on="zone_id", how="left")
        X = feature_matrix(df)
        self.embedder = make_embedder(self.seed).fit(X)
        Z = self.embedder.transform(X)
        self.km = KMeans(self.k, n_init=20, random_state=self.seed).fit(Z)
        lab = self.km.labels_
        S = df[HOUR_COLS].to_numpy()
        vol = (10 ** df.log_daily_volume - 1).to_numpy()
        stats = cluster_stats(S, lab, vol, df.weekend_ratio.to_numpy(), df.is_airport.fillna(0).to_numpy(),
                              df.is_manhattan.fillna(0).to_numpy())
        self.names = name_clusters(stats)
        # typical distance to own centre: used to flag out-of-distribution inputs
        d_own = np.linalg.norm(Z - self.km.cluster_centers_[lab], axis=1)
        self.ood_threshold = float(np.quantile(d_own, 0.99))
        self.train_labels = dict(zip(df.zone_id.astype(int), lab.astype(int)))
        return self

    # ------------------------------------------------------------------ inference
    @staticmethod
    def to_profile_frame(weekday_hourly, weekend_hourly, weekend_ratio: float | None = None) -> pd.DataFrame:
        wd = np.asarray(weekday_hourly, dtype=float)
        we = np.asarray(weekend_hourly, dtype=float)
        prof = profile_from_counts(wd, we)
        if weekend_ratio is None:  # inputs are average pickups per hour on a typical day
            weekend_ratio = we.sum() / max(wd.sum(), 1e-9)
        row = dict(zip(HOUR_COLS, prof))
        row["weekend_ratio"] = float(weekend_ratio)
        return pd.DataFrame([row])

    def predict_profile(self, profiles: pd.DataFrame) -> list[dict]:
        Z = self.embedder.transform(feature_matrix(profiles))
        d = np.linalg.norm(Z[:, None, :] - self.km.cluster_centers_[None], axis=2)
        out = []
        for row in d:
            j = int(np.argmin(row))
            # soft assignment from distances (temperature = median centre spacing / 4)
            logits = -row / max(np.median(row) / 4, 1e-6)
            p = np.exp(logits - logits.max())
            p /= p.sum()
            srt = np.sort(row)
            out.append({
                "cluster_id": j,
                "mobility_type": self.names[j],
                "confidence": float(p[j]),
                "margin": float(srt[1] - srt[0]),
                "distance_to_centre": float(row[j]),
                "out_of_distribution": bool(row[j] > self.ood_threshold),
                "probabilities": {self.names[i]: float(p[i]) for i in range(self.k)},
            })
        return out

    def predict(self, weekday_hourly, weekend_hourly, weekend_ratio=None) -> dict:
        return self.predict_profile(self.to_profile_frame(weekday_hourly, weekend_hourly, weekend_ratio))[0]

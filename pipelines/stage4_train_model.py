"""Stage 4a - Train and version the deployable mobility-type model (reference window Jan-Mar 2015).

Run: python pipelines/stage4_train_model.py   -> models/mobility_model.joblib (+ MLflow run)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import hashlib  # noqa: E402
import json  # noqa: E402

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import adjusted_rand_score, silhouette_score  # noqa: E402

from hidden_districts.clustering import feature_matrix  # noqa: E402
from hidden_districts.config import DATA_PROC, MIN_TRIPS_PER_ZONE, MODELS, SEED, set_seed  # noqa: E402
from hidden_districts.data import build_zone_profiles, load_counts, load_zone_meta  # noqa: E402
from hidden_districts.model import MobilityTypeModel  # noqa: E402
from hidden_districts.utils import mlflow_run, save_json  # noqa: E402

REF_START, REF_END = "2015-01-01", "2015-03-31"


def main():
    set_seed(SEED)
    c = load_counts()
    meta = load_zone_meta()
    ref = (c.dates >= pd.Timestamp(REF_START)) & (c.dates <= pd.Timestamp(REF_END))
    prof = build_zone_profiles(c, ref, min_trips=MIN_TRIPS_PER_ZONE // 2)  # half the days -> half the cut-off
    model = MobilityTypeModel(k=5, seed=SEED).fit(prof, meta)
    model.trained_on = {"window": [REF_START, REF_END], "n_zones": int(len(prof)),
                        "data": "Uber NYC pickups (TLC FOIL / FiveThirtyEight)",
                        "counts_sha256": hashlib.sha256((DATA_PROC / "counts_zone_day_hour.npz").read_bytes())
                        .hexdigest()[:16]}
    Z = model.embedder.transform(feature_matrix(prof))
    sil = float(silhouette_score(Z, model.km.labels_))
    # consistency with the full-period Stage 1 clustering
    s1 = pd.read_csv(DATA_PROC / "zone_clusters.csv")
    common = s1[s1.zone_id.isin(model.train_labels)]
    ari = float(adjusted_rand_score(common.cluster_k5, [model.train_labels[z] for z in common.zone_id]))
    MODELS.mkdir(exist_ok=True)
    path = MODELS / "mobility_model.joblib"
    joblib.dump(model, path)
    card = {"version": model.version, "names": model.names, "silhouette": sil, "ari_vs_stage1_k5": ari,
            "cluster_sizes": np.bincount(model.km.labels_).tolist(), **model.trained_on}
    (MODELS / "mobility_model.json").write_text(json.dumps(card, indent=2))
    save_json(card, "stage4_model")
    with mlflow_run("stage4_train_model", {"k": 5, "window": f"{REF_START}..{REF_END}", "version": model.version,
                                           "features": "hellinger48+wr, PCA8"}) as log:
        log({"silhouette": sil, "ari_vs_stage1": ari, "n_zones": len(prof)}, [str(path), str(MODELS /
                                                                                         "mobility_model.json")])
    print(json.dumps(card, indent=2))


if __name__ == "__main__":
    main()

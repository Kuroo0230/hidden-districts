"""Stage 4b - Drift simulation: a new bus lane opens. Can PSI / KS monitoring see it?

Reference window: 12 weeks Jan 5 - Mar 29 2015 (the window the deployed model was trained on).
Scenarios for the current window (12 weeks Apr 6 - Jun 28):
  control  : second half of the reference window vs first half (no intervention)
  natural  : real Apr-Jun data (spring + Uber growth, no intervention)
  bus lane : real Apr-Jun data, and from 4 May a bus lane removes 40% of weekday peak-hour
             (06-10, 16-20) pickups in a corridor of Bronx commuter zones (binomial thinning).
Run: python pipelines/stage4_drift.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from hidden_districts.config import MODELS, SEED, SEEDS, set_seed  # noqa: E402
from hidden_districts.data import HOUR_COLS, load_counts, load_zone_meta, profile_from_counts  # noqa: E402
from hidden_districts.drift import PSI_MAJOR, PSI_MODERATE, drift_report, psi  # noqa: E402
from hidden_districts.utils import PALETTE, mean_std, mlflow_run, save_json, savefig  # noqa: E402

REF = ("2015-01-05", "2015-03-29")
CUR = ("2015-04-06", "2015-06-28")
LANE_OPENS = "2015-05-04"
CUT = 0.40
PEAK_HOURS = list(range(6, 10)) + list(range(16, 20))


def window(c, a, b):
    return (c.dates >= pd.Timestamp(a)) & (c.dates <= pd.Timestamp(b))


def zone_day_features(C: np.ndarray) -> dict[str, np.ndarray]:
    """Monitored features per zone-day. C: (zones, days, 24) counts."""
    tot = C.sum(2)
    ok = tot >= 20
    sh = C / np.clip(tot[..., None], 1, None)
    return {
        "am_peak_share": sh[..., 6:10].sum(-1)[ok],
        "pm_peak_share": sh[..., 16:20].sum(-1)[ok],
        "night_share": sh[..., [22, 23, 0, 1, 2, 3]].sum(-1)[ok],
        "log_daily_volume": np.log1p(tot[ok]),
    }


def weekly_predictions(model, C, dates, zone_ids):
    """Classify every zone from each week's own profile (what a weekly batch job would do)."""
    out = []
    wk = (np.arange(len(dates)) // 7)
    is_we = np.asarray(dates.dayofweek >= 5)
    for w in np.unique(wk):
        m = wk == w
        rows = []
        for i, z in enumerate(zone_ids):
            wd_c = C[i, m & ~is_we].sum(0)
            we_c = C[i, m & is_we].sum(0)
            if wd_c.sum() < 50 or we_c.sum() < 20:
                continue
            prof = profile_from_counts(wd_c, we_c)
            r = dict(zip(HOUR_COLS, prof))
            r["weekend_ratio"] = (we_c.sum() / max(is_we[m].sum(), 1)) / (wd_c.sum() / max((~is_we[m]).sum(), 1))
            r["zone_id"] = z
            rows.append(r)
        df = pd.DataFrame(rows)
        preds = model.predict_profile(df)
        for z, p in zip(df.zone_id, preds):
            out.append({"week": int(w), "zone_id": int(z), "cluster": p["cluster_id"], "confidence": p["confidence"],
                        "ood": p["out_of_distribution"]})
    return pd.DataFrame(out)


def apply_bus_lane(C, dates, zone_mask, rng):
    C = C.copy()
    after = np.asarray((dates >= pd.Timestamp(LANE_OPENS)) & (dates.dayofweek < 5))
    sub = C[np.ix_(zone_mask, after, PEAK_HOURS)]
    C[np.ix_(zone_mask, after, PEAK_HOURS)] = rng.binomial(sub, 1 - CUT)
    return C


def main():
    set_seed(SEED)
    c = load_counts()
    meta = load_zone_meta()
    model = joblib.load(MODELS / "mobility_model.joblib")
    zones = np.array(sorted(model.train_labels))
    zi = np.array([np.where(c.zone_ids == z)[0][0] for z in zones])
    C = c.counts[zi]
    ref_m, cur_m = window(c, *REF), window(c, *CUR)
    commuter = [k for k, n in enumerate(model.names) if n.startswith("Outer-borough commuter")][0]
    mz = meta.set_index("zone_id").loc[zones]
    corridor = np.array([(model.train_labels[z] == commuter) and (mz.loc[z, "borough"] == "Bronx") for z in zones])
    res = {"reference": REF, "current": CUR, "lane_opens": LANE_OPENS, "cut": CUT,
           "corridor_zones": mz[corridor].zone.tolist(), "n_monitored_zones": int(len(zones))}

    ref_days = np.where(ref_m)[0]
    half = len(ref_days) // 2
    scen_C = {"control (ref 2nd half vs 1st half)": (C[:, ref_days[:half]], C[:, ref_days[half:]])}
    scen_C["natural (Apr-Jun, no intervention)"] = (C[:, ref_m], C[:, cur_m])
    lane_runs = []
    for s in SEEDS:
        rng = np.random.default_rng(s)
        C_lane = apply_bus_lane(C, c.dates, corridor, rng)
        lane_runs.append(C_lane)
    scen_C["bus lane (Apr-Jun + 40% peak cut in corridor)"] = (C[:, ref_m], lane_runs[0][:, cur_m])

    rep = {}
    for nm, (A, B) in scen_C.items():
        rep[nm] = {"all zones": drift_report(zone_day_features(A), zone_day_features(B)),
                   "corridor segment": drift_report(zone_day_features(A[corridor]), zone_day_features(B[corridor]))}
    res["drift"] = rep
    # PSI variability over 5 thinning seeds for the key alert
    res["bus_lane_corridor_am_psi_over_seeds"] = mean_std(
        [psi(zone_day_features(C[corridor][:, ref_m])["am_peak_share"],
             zone_day_features(L[corridor][:, cur_m])["am_peak_share"]) for L in lane_runs])
    res["bus_lane_global_am_psi_over_seeds"] = mean_std(
        [psi(zone_day_features(C[:, ref_m])["am_peak_share"], zone_day_features(L[:, cur_m])["am_peak_share"])
         for L in lane_runs])

    # weekly PSI timeline (am_peak_share), all zones vs corridor, natural vs bus lane
    ref_feat_all = zone_day_features(C[:, ref_m])["am_peak_share"]
    ref_feat_cor = zone_day_features(C[corridor][:, ref_m])["am_peak_share"]
    cur_idx = np.where(cur_m)[0]
    weeks = [cur_idx[i:i + 7] for i in range(0, len(cur_idx), 7)]
    tl = {"week_start": [c.dates[w[0]].strftime("%Y-%m-%d") for w in weeks]}
    for nm, CC in [("natural", C), ("bus lane", lane_runs[0])]:
        tl[f"{nm} / all zones"] = [psi(ref_feat_all, zone_day_features(CC[:, w])["am_peak_share"]) for w in weeks]
        tl[f"{nm} / corridor"] = [psi(ref_feat_cor, zone_day_features(CC[corridor][:, w])["am_peak_share"])
                                  for w in weeks]
    res["weekly_psi_am_peak"] = tl

    # prediction drift: weekly re-classification of corridor zones
    pred_nat = weekly_predictions(model, C[:, cur_m], c.dates[cur_m], zones)
    pred_lane = weekly_predictions(model, lane_runs[0][:, cur_m], c.dates[cur_m], zones)
    pred_ref = weekly_predictions(model, C[:, ref_m], c.dates[ref_m], zones)
    cor_ids = set(zones[corridor])

    def changed(pr):
        p = pr[pr.zone_id.isin(cor_ids)]
        return p.assign(changed=[model.train_labels[z] != k for z, k in zip(p.zone_id, p.cluster)]) \
            .groupby("week").agg(changed=("changed", "mean"), confidence=("confidence", "mean"))

    res["prediction_drift_corridor"] = {"reference_weeks": changed(pred_ref).mean().to_dict(),
                                        "natural": changed(pred_nat).to_dict(orient="list"),
                                        "bus lane": changed(pred_lane).to_dict(orient="list")}
    res["output_distribution_psi"] = {
        "natural": psi(pred_ref.cluster, pred_nat.cluster, bins=5),
        "bus lane": psi(pred_ref.cluster, pred_lane.cluster, bins=5)}

    # ------------------------------------------------------------------ figures
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.5))
    x = pd.to_datetime(tl["week_start"])
    for k_, colr, ls in [("natural / all zones", PALETTE[0], "--"), ("natural / corridor", PALETTE[0], "-"),
                         ("bus lane / all zones", PALETTE[1], "--"), ("bus lane / corridor", PALETTE[1], "-")]:
        axs[0].plot(x, tl[k_], ls, color=colr, marker="o", ms=3, label=k_)
    axs[0].axhline(PSI_MODERATE, color="orange", lw=0.8)
    axs[0].axhline(PSI_MAJOR, color="red", lw=0.8)
    axs[0].axvline(pd.Timestamp(LANE_OPENS), color="k", ls=":", lw=1)
    axs[0].set_title("Weekly PSI of AM-peak share vs reference")
    axs[0].legend(fontsize=6)
    axs[0].tick_params(axis="x", rotation=30)
    feats = list(rep[list(rep)[0]]["all zones"])
    mat = np.array([[rep[s][seg][f]["psi"] for f in feats] for s in rep for seg in ("all zones", "corridor segment")])
    labels = [f"{s.split(' (')[0]} / {seg.split()[0]}" for s in rep for seg in ("all zones", "corridor segment")]
    im = axs[1].imshow(np.minimum(mat, 1.0), cmap="Reds", vmin=0, vmax=0.5, aspect="auto")
    axs[1].set_xticks(range(len(feats)), [f.replace("_", "\n") for f in feats], fontsize=7)
    axs[1].set_yticks(range(len(labels)), labels, fontsize=7)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            axs[1].text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=7)
    axs[1].set_title("PSI by scenario and feature (12-week windows)")
    plt.colorbar(im, ax=axs[1], fraction=0.04)
    cn, cl = changed(pred_nat), changed(pred_lane)
    xw = pd.to_datetime(tl["week_start"])[: len(cn)]
    axs[2].plot(xw, cn.changed.values[: len(xw)], "o-", color=PALETTE[0], ms=3, label="natural")
    axs[2].plot(xw, cl.changed.values[: len(xw)], "o-", color=PALETTE[1], ms=3, label="bus lane")
    axs[2].axhline(res["prediction_drift_corridor"]["reference_weeks"]["changed"], color="grey", ls="--", lw=0.8,
                   label="reference weeks")
    axs[2].axvline(pd.Timestamp(LANE_OPENS), color="k", ls=":", lw=1)
    axs[2].set_title("Corridor zones whose weekly type differs from training")
    axs[2].legend(fontsize=7)
    axs[2].tick_params(axis="x", rotation=30)
    savefig(fig, "s4_drift")

    path = save_json(res, "stage4_drift")
    with mlflow_run("stage4_drift", {"cut": CUT, "lane_opens": LANE_OPENS, "corridor_n": int(corridor.sum())}) as log:
        log({"psi_am_corridor_lane": res["bus_lane_corridor_am_psi_over_seeds"]["mean"],
             "psi_am_global_lane": res["bus_lane_global_am_psi_over_seeds"]["mean"],
             "psi_volume_natural": rep["natural (Apr-Jun, no intervention)"]["all zones"]["log_daily_volume"]["psi"]},
            [path])
    for s_, r in rep.items():
        print(s_)
        for seg, d in r.items():
            print("   ", seg, {f: (round(v["psi"], 3), v["ks_drift"]) for f, v in d.items()})
    print("corridor:", res["corridor_zones"])


if __name__ == "__main__":
    main()

"""Stage 1 - Unsupervised learning: how many mobility types does the data support?

Run:  python pipelines/stage1_clustering.py
Outputs: reports/figures/s1_*.png, reports/results/stage1.json, data/processed/zone_clusters.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.manifold import TSNE, trustworthiness  # noqa: E402
from sklearn.metrics import adjusted_rand_score, silhouette_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from hidden_districts.clustering import (  # noqa: E402
    bootstrap_ari,
    cluster_stats,
    feature_matrix,
    fit_labels,
    gaussian_null,
    k_selection_table,
    make_embedder,
    name_clusters,
    permutation_null,
)
from hidden_districts.config import (  # noqa: E402
    DATA_PROC,
    HOLIDAYS,
    MIN_TRIPS_PER_ZONE,
    N_BOOT,
    RARE_DEVIATION_RATIO,
    SEED,
    SEEDS,
    SNOW_DAYS,
    set_seed,
)
from hidden_districts.data import build_zone_profiles, load_counts, load_zone_meta  # noqa: E402
from hidden_districts.utils import PALETTE, mean_std, mlflow_run, save_json, savefig  # noqa: E402

K_MAIN = 2  # chosen by silhouette, Calinski-Harabasz, gap statistic and bootstrap stability
K_FINE = 5  # most stable partition with k >= 3; used for the operational API


def main():
    set_seed(SEED)
    c = load_counts()
    meta = load_zone_meta()
    prof = build_zone_profiles(c, min_trips=MIN_TRIPS_PER_ZONE)
    prof = prof.merge(meta, on="zone_id", how="left")
    X = feature_matrix(prof)
    emb = make_embedder(SEED).fit(X)
    Z = emb.transform(X)
    res: dict = {"n_zones": len(prof), "n_zones_total": int(c.counts.shape[0]),
                 "total_pickups": int(c.counts.sum()),
                 "pca_cum_var": emb["pca"].explained_variance_ratio_.cumsum().tolist()}

    # ------------------------------------------------------------------ EDA
    daily = c.counts.sum((0, 2))
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))
    ax[0].plot(c.dates, daily / 1e3, color=PALETTE[0], lw=1)
    i_b = list(c.dates.strftime("%Y-%m-%d")).index("2015-01-27")
    ax[0].annotate("Blizzard Juno\n27 Jan", (c.dates[i_b], daily[i_b] / 1e3), xytext=(25, -5),
                   textcoords="offset points", fontsize=7, arrowprops=dict(arrowstyle="->", lw=0.6))
    ax[0].set_title("City-wide Uber pickups per day (thousands)")
    ax[0].tick_params(axis="x", rotation=30)
    wd = c.counts[:, (~c.is_weekend) & ~c.calendar_special].sum((0, 1))
    we = c.counts[:, c.is_weekend].sum((0, 1))
    ax[1].plot(wd / wd.sum(), label="weekday", color=PALETTE[0])
    ax[1].plot(we / we.sum(), label="weekend", color=PALETTE[1])
    ax[1].set_title("Hourly share of demand")
    ax[1].set_xlabel("hour")
    ax[1].legend()
    vol = c.counts.sum((1, 2))
    ax[2].hist(np.log10(vol[vol > 0]), bins=40, color=PALETTE[2])
    ax[2].axvline(np.log10(MIN_TRIPS_PER_ZONE), color="red", ls="--", lw=1)
    ax[2].set_title(f"Pickups per zone, log10 (cut-off {MIN_TRIPS_PER_ZONE})")
    savefig(fig, "s1_eda")
    sd = c.special_day_deviation()
    names = {**HOLIDAYS, **SNOW_DAYS}
    sd["name"] = sd.date.map(names)
    sd["rare"] = sd.deviation_ratio > RARE_DEVIATION_RATIO
    res["special_days"] = sd.to_dict(orient="records")
    res["eda"] = {"growth_jan_to_jun": float(daily[-30:].mean() / daily[:30].mean()),
                  "blizzard_day_pickups": int(daily[i_b]), "median_day_pickups": float(np.median(daily)),
                  "zones_dropped_low_volume": int((vol < MIN_TRIPS_PER_ZONE).sum())}

    # ------------------------------------------------------------------ choose k (>= 3 criteria)
    tab = k_selection_table(Z, seed=SEED)
    tab["ari_kmeans"] = [bootstrap_ari(Z, "kmeans", k, N_BOOT, SEED).mean() for k in tab.k]
    # Tibshirani rule: smallest k with gap(k) >= gap(k+1) - sd(k+1)
    gap_k = next(int(tab.k[i]) for i in range(len(tab) - 1)
                 if tab.gap[i] >= tab.gap[i + 1] - tab.gap_sd[i + 1])
    votes = {
        "silhouette (max)": int(tab.k[tab.silhouette.idxmax()]),
        "calinski_harabasz (max)": int(tab.k[tab.calinski_harabasz.idxmax()]),
        "davies_bouldin (min, k<=6)": int(tab[tab.k <= 6].sort_values("davies_bouldin").k.iloc[0]),
        "gap statistic (Tibshirani)": gap_k,
        "gmm BIC (min)": int(tab.k[tab.gmm_bic.idxmin()]),
        "bootstrap ARI (max)": int(tab.k[tab.ari_kmeans.idxmax()]),
    }
    res["k_table"] = tab.to_dict(orient="list")
    res["k_votes"] = votes

    fig, axs = plt.subplots(1, 5, figsize=(14, 2.8))
    for a, col, lab in zip(axs, ["silhouette", "calinski_harabasz", "davies_bouldin", "gap", "ari_kmeans"],
                           ["Silhouette (higher)", "Calinski-Harabasz (higher)", "Davies-Bouldin (lower)",
                            "Gap statistic", "Bootstrap ARI (higher)"]):
        a.plot(tab.k, tab[col], "o-", color=PALETTE[0], ms=4)
        if col == "gap":
            a.errorbar(tab.k, tab.gap, tab.gap_sd, fmt="none", color=PALETTE[0])
        a.axvline(K_MAIN, color=PALETTE[1], ls="--", lw=1)
        a.axvline(K_FINE, color=PALETTE[3], ls=":", lw=1)
        a.set_title(lab)
        a.set_xlabel("k")
    savefig(fig, "s1_k_selection")

    # ------------------------------------------------------------------ 2+ methods, 5 seeds
    methods = ["kmeans", "ward", "gmm"]
    res["methods"] = {}
    for k in (K_MAIN, K_FINE):
        for m in methods:
            sils = [silhouette_score(Z, fit_labels(m, Z, k, s)) for s in SEEDS]
            res["methods"][f"{m}_k{k}"] = {"silhouette": mean_std(sils)}
        lk = fit_labels("kmeans", Z, k, SEED)
        res["methods"][f"agreement_k{k}"] = {
            "ARI kmeans-ward": adjusted_rand_score(lk, fit_labels("ward", Z, k)),
            "ARI kmeans-gmm": adjusted_rand_score(lk, fit_labels("gmm", Z, k, SEED)),
        }

    # stability over 20 bootstrap samples
    stab = {}
    fig, ax = plt.subplots(figsize=(6, 3))
    data, labels = [], []
    for k in (K_MAIN, 3, 4, K_FINE, 6):
        for m in methods:
            a = bootstrap_ari(Z, m, k, N_BOOT, SEED)
            stab[f"{m}_k{k}"] = mean_std(a)
            data.append(a)
            labels.append(f"{m[:2]}{k}")
    ax.boxplot(data, tick_labels=labels, widths=0.6)
    ax.axhline(0.8, color="green", ls="--", lw=0.8)
    ax.axhline(0.6, color="orange", ls="--", lw=0.8)
    ax.set_ylabel("ARI vs full-data fit")
    ax.set_title("Stability over 20 bootstrap samples (km=k-means, wa=Ward, gm=GMM)")
    ax.tick_params(axis="x", rotation=90, labelsize=7)
    savefig(fig, "s1_stability")
    res["stability_bootstrap_ari"] = stab

    # ------------------------------------------------------------------ final labels + names
    lab2 = fit_labels("kmeans", Z, K_MAIN, SEED)
    lab5 = fit_labels("kmeans", Z, K_FINE, SEED)
    S = prof[[c_ for c_ in prof.columns if c_.startswith(("wd_", "we_"))]].to_numpy()

    vol = (10 ** prof.log_daily_volume - 1).to_numpy()

    def describe(labels, k):
        cent = np.array([S[labels == j].mean(0) for j in range(k)])
        man = np.array([prof.is_manhattan[labels == j].mean() for j in range(k)])
        names = name_clusters(cluster_stats(S, labels, vol, prof.weekend_ratio.to_numpy(),
                                            prof.is_airport.to_numpy(), prof.is_manhattan.to_numpy()))
        out = []
        for j in range(k):
            sub = prof[labels == j]
            top = sub.sort_values("log_daily_volume", ascending=False).zone.head(5).tolist()
            out.append(dict(cluster=j, name=names[j], n_zones=int(len(sub)),
                            median_daily_pickups=float(np.median(10 ** sub.log_daily_volume - 1)),
                            weekend_ratio=float(sub.weekend_ratio.median()),
                            am_peak_share=float(cent[j, 6:10].sum()), pm_peak_share=float(cent[j, 17:21].sum()),
                            weekend_night_share=float(cent[j, [46, 47, 24, 25, 26, 27]].sum()),
                            share_manhattan=float(man[j]), n_airports=int(sub.is_airport.sum()),
                            median_income=float(sub.income.median()),
                            median_dist_midtown_km=float(sub.dist_midtown_km.median()),
                            boroughs=sub.borough.value_counts().to_dict(), top_zones=top))
        return names, cent, out

    if K_MAIN == 2:
        # for k = 2 a 4-way naming rule does not apply; name by geography of the two groups
        cen2 = np.array([prof.dist_midtown_km[lab2 == j].median() for j in range(2)])
        core = int(np.argmin(cen2))
        names2 = ["Outer-borough residential" if j != core else "Core (Manhattan & hubs)" for j in range(2)]
        _, cent2, prof2 = describe(lab2, 2)
        for d in prof2:
            d["name"] = names2[d["cluster"]]
    names5, cent5, prof5 = describe(lab5, K_FINE)
    res["profiles_k2"] = prof2
    res["profiles_k5"] = prof5

    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
    for j in range(K_FINE):
        n = (lab5 == j).sum()
        axs[0].plot(cent5[j, :24], color=PALETTE[j], label=f"{names5[j]} (n={n})")
        axs[1].plot(cent5[j, 24:], color=PALETTE[j])
    axs[0].set_title("Weekday hourly share - k=5 mobility types")
    axs[1].set_title("Weekend hourly share")
    for a in axs:
        a.set_xlabel("hour of pickup")
        a.set_xticks(range(0, 24, 3))
    axs[0].legend(fontsize=7)
    savefig(fig, "s1_profiles_k5")

    # map of zone centroids
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.6))
    for j in range(K_FINE):
        m = lab5 == j
        axs[0].scatter(prof.lon[m], prof.lat[m], s=14, color=PALETTE[j], label=names5[j])
    axs[0].set_title("Zones coloured by mobility type (k=5)")
    axs[0].legend(fontsize=6, loc="upper left")
    sc = axs[1].scatter(prof.lon, prof.lat, s=14, c=np.log10(prof.income), cmap="viridis")
    plt.colorbar(sc, ax=axs[1], label="log10 median household income")
    axs[1].set_title("Zone income (ACS, ZIP-mapped)")
    for a in axs:
        a.set_aspect(1.3)
        a.set_xticks([])
        a.set_yticks([])
    savefig(fig, "s1_map")

    # ------------------------------------------------------------------ dimensionality reduction (2+ methods)
    import umap

    coords = {"PCA": Z[:, :2]}
    tw = {"PCA": trustworthiness(X, Z[:, :2], n_neighbors=10)}
    tsne_tw, umap_tw = [], []
    for s in SEEDS:
        t = TSNE(2, perplexity=30, random_state=s, init="pca").fit_transform(Z)
        u = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=s).fit_transform(Z)
        tsne_tw.append(trustworthiness(X, t, n_neighbors=10))
        umap_tw.append(trustworthiness(X, u, n_neighbors=10))
        if s == SEEDS[0]:
            coords["t-SNE"], coords["UMAP"] = t, u
    tw_res = {"PCA": {"mean": tw["PCA"], "std": 0.0}, "t-SNE": mean_std(tsne_tw), "UMAP": mean_std(umap_tw)}
    # distance faithfulness: Spearman between pairwise distances in Z and in the 2-D map
    from scipy.spatial.distance import pdist

    dZ = pdist(Z)
    dist_corr = {k_: float(spearmanr(dZ, pdist(v))[0]) for k_, v in coords.items()}
    res["dim_reduction"] = {"trustworthiness_k10": tw_res, "pairwise_distance_spearman": dist_corr}
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
    for a, (nm, v) in zip(axs, coords.items()):
        for j in range(K_FINE):
            m = lab5 == j
            a.scatter(v[m, 0], v[m, 1], s=10, color=PALETTE[j], label=names5[j])
        a.set_title(f"{nm}  trust={tw_res[nm]['mean']:.2f}  dist-rho={dist_corr[nm]:.2f}")
        a.set_xticks([])
        a.set_yticks([])
    axs[0].legend(fontsize=6)
    savefig(fig, "s1_dimred")

    # ------------------------------------------------------------------ the trap: null models
    rng = np.random.default_rng(SEED)
    null_res = {}
    ks = [2, 3, 4, 5, 6]
    real_sil = {k: silhouette_score(Z, fit_labels("kmeans", Z, k, SEED)) for k in ks}
    for nm, fn in [("gaussian", gaussian_null), ("permutation", permutation_null)]:
        null_res[nm] = {}
        for k in ks:
            sils = [silhouette_score(N := fn(Z, rng), fit_labels("kmeans", N, k, SEED)) for _ in range(N_BOOT)]
            null_res[nm][k] = {"mean": float(np.mean(sils)), "q95": float(np.quantile(sils, 0.95)),
                               "real": float(real_sil[k]),
                               "p_value": float((1 + np.sum(np.array(sils) >= real_sil[k])) / (1 + len(sils)))}
    res["null_model"] = null_res

    # cluster centres found in pure Gaussian noise, mapped back to hourly shares
    N = gaussian_null(Z, np.random.default_rng(7))
    labN = fit_labels("kmeans", N, K_FINE, SEED)
    XN = emb.inverse_transform(N)[:, :48].clip(min=0) ** 2
    XN = np.hstack([XN[:, :24] / XN[:, :24].sum(1, keepdims=True), XN[:, 24:] / XN[:, 24:].sum(1, keepdims=True)])
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.2))
    axs[0].plot(ks, [real_sil[k] for k in ks], "o-", color=PALETTE[0], label="real data")
    for nm, colr in [("gaussian", PALETTE[1]), ("permutation", PALETTE[3])]:
        axs[0].plot(ks, [null_res[nm][k]["mean"] for k in ks], "s--", color=colr, label=f"{nm} null (mean)")
        axs[0].fill_between(ks, 0, [null_res[nm][k]["q95"] for k in ks], color=colr, alpha=0.12)
    axs[0].set_title("Silhouette: real vs null (shaded = null 95th pct)")
    axs[0].set_xlabel("k")
    axs[0].legend(fontsize=7)
    for j in range(K_FINE):
        axs[1].plot(XN[labN == j, :24].mean(0), color=PALETTE[j])
        axs[2].plot(XN[labN == j, 24:].mean(0), color=PALETTE[j])
    axs[1].set_title("'Mobility types' found in pure noise - weekday")
    axs[2].set_title("... weekend (looks just as plausible)")
    sil_noise = silhouette_score(N, labN)
    axs[2].text(0.02, 0.9, f"silhouette on noise = {sil_noise:.2f}", transform=axs[2].transAxes, fontsize=8)
    savefig(fig, "s1_null_model")
    res["null_model"]["noise_k5_silhouette"] = float(sil_noise)

    # ------------------------------------------------------------------ thesis: infrastructure vs people
    infra = prof[["dist_midtown_km", "is_airport", "is_manhattan", "area_km2"]].to_numpy()
    infra[:, 0] = np.log1p(infra[:, 0])
    infra[:, 3] = np.log(infra[:, 3])
    people = np.log(prof[["income"]].to_numpy())
    both = np.hstack([infra, people])
    thesis = {}
    for lab_name, y in [("k2", lab2), ("k5", lab5)]:
        thesis[lab_name] = {}
        for fname, F in [("infrastructure", infra), ("income", people), ("infrastructure+income", both)]:
            accs = []
            for s in SEEDS:
                cv = StratifiedKFold(5, shuffle=True, random_state=s)
                clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
                accs.append(cross_val_score(clf, F, y, cv=cv, scoring="balanced_accuracy").mean())
            thesis[lab_name][fname] = mean_std(accs)
        thesis[lab_name]["chance"] = 1.0 / len(np.unique(y))
    # partial correlation of the first PC with income after removing distance to Midtown
    pc1 = Z[:, 0]
    d = np.log1p(prof.dist_midtown_km.to_numpy())
    li = np.log(prof.income.to_numpy())

    def resid(a, b):
        A = np.column_stack([np.ones_like(b), b])
        return a - A @ np.linalg.lstsq(A, a, rcond=None)[0]

    thesis["spearman_pc1_income"] = float(spearmanr(pc1, li)[0])
    thesis["spearman_pc1_dist"] = float(spearmanr(pc1, d)[0])
    thesis["spearman_income_dist"] = float(spearmanr(li, d)[0])
    thesis["partial_pc1_income_given_dist"] = float(spearmanr(resid(pc1, d), resid(li, d))[0])
    thesis["partial_pc1_dist_given_income"] = float(spearmanr(resid(pc1, li), resid(d, li))[0])
    res["thesis"] = thesis

    # ------------------------------------------------------------------ save
    out = prof[["zone_id", "zone", "borough", "income", "dist_midtown_km"]].copy()
    out["cluster_k2"], out["cluster_k5"] = lab2, lab5
    out["type_k2"] = [prof2[j]["name"] for j in lab2]
    out["type_k5"] = [names5[j] for j in lab5]
    out.to_csv(DATA_PROC / "zone_clusters.csv", index=False)
    path = save_json(res, "stage1")
    with mlflow_run("stage1_clustering", {"k_main": K_MAIN, "k_fine": K_FINE, "features": "hellinger48+wr",
                                          "n_pca": Z.shape[1], "min_trips": MIN_TRIPS_PER_ZONE}) as log:
        log({"silhouette_k2": real_sil[2], "silhouette_k5": real_sil[5],
             "ari_kmeans_k2": stab["kmeans_k2"]["mean"], "ari_kmeans_k5": stab["kmeans_k5"]["mean"],
             "null_gauss_sil_k5": null_res["gaussian"][5]["mean"]}, [path])
    print("k votes:", votes)
    print("k5 types:", [(d["name"], d["n_zones"]) for d in prof5])
    print("thesis:", {k: {f: round(v["mean"], 3) if isinstance(v, dict) else v for f, v in d.items()}
                      for k, d in thesis.items() if isinstance(d, dict)})


if __name__ == "__main__":
    main()

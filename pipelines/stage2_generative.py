"""Stage 2 - Generative models of daily demand curves: VAE + conditional WGAN-GP for rare days.

Run:  python pipelines/stage2_generative.py            (full: 5 seeds, ~8 min on 2 CPU cores)
      python pipelines/stage2_generative.py --quick    (1 seed, fewer steps; used in CI smoke test)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import f1_score, recall_score  # noqa: E402

from hidden_districts.config import SEED, SEEDS, SNOW_DAYS, set_seed  # noqa: E402
from hidden_districts.data import load_counts  # noqa: E402
from hidden_districts.generative import (  # noqa: E402
    CLASS_NAMES,
    Scaler,
    build_curves,
    c2st_auc,
    dcr_privacy,
    frechet_distance,
    mode_collapse_report,
    split_by_day,
    to_shares,
    train_cwgan,
    train_vae,
)
from hidden_districts.utils import PALETTE, mean_std, mlflow_run, save_json, savefig  # noqa: E402

BETAS = [0.1, 0.5, 1.0, 2.0, 4.0, 8.0]


def vae_rare_oversample(vae, Xs_rare, n, seed):
    """Sample around rare-day encodings in latent space and decode (VAE-based oversampling)."""
    rng = np.random.default_rng(seed)
    mu = vae.encode(Xs_rare)
    idx = rng.integers(0, len(mu), n)
    z = mu[idx] + rng.normal(0, 0.5, (n, mu.shape[1])) * mu.std(0)
    return vae.decode(z)


def classify(Xtr, ytr, Xte, yte, seed):
    clf = HistGradientBoostingClassifier(max_iter=200, random_state=seed, class_weight="balanced")
    clf.fit(Xtr, ytr)
    p = clf.predict(Xte)
    return {"macro_f1": f1_score(yte, p, average="macro"),
            "rare_recall": recall_score(yte, p, labels=[2], average="macro", zero_division=0),
            "rare_f1": f1_score(yte, p, labels=[2], average="macro", zero_division=0)}


def main(quick=False):
    seeds = SEEDS[:1] if quick else SEEDS
    gan_steps = 600 if quick else 3000
    vae_epochs = 20 if quick else 60
    set_seed(SEED)
    c = load_counts()
    cur = build_curves(c)
    res = {"n_curves": len(cur.X), "n_zones": int(len(np.unique(cur.zone))),
           "class_counts": np.bincount(cur.y).tolist(), "per_seed": []}
    keep_for_plots = {}

    for s in seeds:
        set_seed(s)
        tr, te = split_by_day(cur, s)
        sc = Scaler().fit(cur.X[tr])
        Xtr, Xte = sc.transform(cur.X[tr]), sc.transform(cur.X[te])
        ytr, yte = cur.y[tr], cur.y[te]
        vae, vinfo = train_vae(Xtr, beta=1.0, epochs=vae_epochs, seed=s)
        G, hist = train_cwgan(Xtr, ytr, steps=gan_steps, seed=s)

        # unconditional comparison: GAN samples drawn with the real class proportions
        props = np.bincount(ytr, minlength=3) / len(ytr)
        n = len(Xtr)
        gan_mix = np.vstack([G.sample(int(round(p * n)), k, seed=s + k) for k, p in enumerate(props)])
        vae_s = vae.sample(n, seed=s)
        r = {"seed": s, "vae_train": vinfo,
             "fd": {"real_train_vs_test (floor)": frechet_distance(Xtr, Xte),
                    "vae_vs_test": frechet_distance(vae_s, Xte), "gan_vs_test": frechet_distance(gan_mix, Xte)},
             "c2st_auc": {"vae": c2st_auc(Xte, vae_s, s), "gan": c2st_auc(Xte, gan_mix, s),
                          "real_train_vs_test": c2st_auc(Xte, Xtr, s)}}
        # per-class quality of the conditional GAN (the point of the GAN: rare days)
        r["fd_gan_per_class"] = {}
        for k in range(3):
            fk = G.sample(max(500, (yte == k).sum()), k, seed=100 + s)
            r["fd_gan_per_class"][CLASS_NAMES[k]] = {
                "gan": frechet_distance(fk, Xte[yte == k]),
                "floor_real_train": frechet_distance(Xtr[ytr == k], Xte[yte == k])}
        # mode collapse
        r["mode_collapse"] = {"gan": mode_collapse_report(Xtr, gan_mix, seed=s),
                              "vae": mode_collapse_report(Xtr, vae_s, seed=s)}
        g_rare = G.sample(2000, 2, seed=7 + s)
        r["mode_collapse"]["gan_rare_only"] = mode_collapse_report(Xtr[ytr == 2], g_rare, k=8, seed=s)
        # train-synthetic / test-real and augmentation of the rare class
        n_per = 3000
        Xsyn = np.vstack([G.sample(n_per, k, seed=200 + s + k) for k in range(3)])
        ysyn = np.repeat([0, 1, 2], n_per)
        n_rare_add = 3 * (ytr == 2).sum()
        vae_rare = vae_rare_oversample(vae, Xtr[ytr == 2], n_rare_add, s)
        gan_rare = G.sample(n_rare_add, 2, seed=300 + s)
        rare_idx = np.where(ytr == 2)[0]
        rng = np.random.default_rng(s)
        dup = Xtr[rng.choice(rare_idx, n_rare_add)] + rng.normal(0, 0.05, (n_rare_add, Xtr.shape[1]))
        r["tstr"] = {
            "TRTR (real only)": classify(Xtr, ytr, Xte, yte, s),
            "TSTR (GAN only)": classify(Xsyn, ysyn, Xte, yte, s),
            "real + jittered copies of rare": classify(np.vstack([Xtr, dup]), np.r_[ytr, np.full(n_rare_add, 2)],
                                                       Xte, yte, s),
            "real + VAE rare": classify(np.vstack([Xtr, vae_rare]), np.r_[ytr, np.full(n_rare_add, 2)], Xte, yte, s),
            "real + GAN rare": classify(np.vstack([Xtr, gan_rare]), np.r_[ytr, np.full(n_rare_add, 2)], Xte, yte, s),
        }
        r["privacy_dcr"] = {"gan": dcr_privacy(Xtr, Xte, gan_mix, s), "vae": dcr_privacy(Xtr, Xte, vae_s, s)}
        res["per_seed"].append(r)
        if s == seeds[0]:
            keep_for_plots = dict(vae=vae, G=G, hist=hist, sc=sc, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte,
                                  tr=tr, gan_mix=gan_mix, vae_s=vae_s)
        print(f"seed {s}: FD vae={r['fd']['vae_vs_test']:.2f} gan={r['fd']['gan_vs_test']:.2f} "
              f"rareF1 TRTR={r['tstr']['TRTR (real only)']['rare_f1']:.2f} "
              f"+GAN={r['tstr']['real + GAN rare']['rare_f1']:.2f}")

    # ---------------------------------------------------------------- aggregate over seeds
    ps = res["per_seed"]

    def agg(path):
        vals = []
        for r in ps:
            v = r
            for p in path:
                v = v[p]
            vals.append(v)
        return mean_std(vals)

    summary = {"fd": {k: agg(["fd", k]) for k in ps[0]["fd"]},
               "c2st_auc": {k: agg(["c2st_auc", k]) for k in ps[0]["c2st_auc"]},
               "fd_gan_per_class": {c_: {k: agg(["fd_gan_per_class", c_, k]) for k in ("gan", "floor_real_train")}
                                    for c_ in CLASS_NAMES},
               "mode_collapse": {m: {k: agg(["mode_collapse", m, k]) for k in
                                     ("ndb_significant_bins", "coverage", "diversity_ratio")}
                                 for m in ("gan", "vae", "gan_rare_only")},
               "tstr": {cfg: {k: agg(["tstr", cfg, k]) for k in ("macro_f1", "rare_recall", "rare_f1")}
                        for cfg in ps[0]["tstr"]},
               "privacy_dcr": {m: {k: agg(["privacy_dcr", m, k]) for k in
                                   ("ratio", "memorisation_ratio", "share_synthetic_below_holdout_p5",
                                            "exact_copies")}
                               for m in ("gan", "vae")}}
    # paired difference with a bootstrap-free t interval over seeds (n = 5)
    d = np.array([r["tstr"]["real + GAN rare"]["rare_f1"] - r["tstr"]["TRTR (real only)"]["rare_f1"] for r in ps])
    if len(d) > 1:
        from scipy import stats

        half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
        summary["gan_aug_gain_rare_f1"] = {"mean": float(d.mean()), "ci95": [float(d.mean() - half),
                                                                              float(d.mean() + half)]}
    res["summary"] = summary

    # ---------------------------------------------------------------- beta sweep
    P = keep_for_plots
    beta_rows = []
    for b in BETAS:
        rows = []
        for s in seeds:
            tr, te = split_by_day(cur, s)
            sc = Scaler().fit(cur.X[tr])
            m, info = train_vae(sc.transform(cur.X[tr]), beta=b, epochs=vae_epochs, seed=s)
            info["fd_vs_test"] = frechet_distance(m.sample(5000, seed=s), sc.transform(cur.X[te]))
            rows.append(info)
        beta_rows.append({"beta": b, **{k: mean_std([r_[k] for r_ in rows]) for k in rows[0]}})
        print(f"beta={b}: recon={beta_rows[-1]['recon_mse']['mean']:.2f} kl={beta_rows[-1]['kl']['mean']:.2f} "
              f"active={beta_rows[-1]['active_units']['mean']:.1f}")
    res["beta_sweep"] = beta_rows

    # ---------------------------------------------------------------- figures (seed 0)
    vae, G, sc = P["vae"], P["G"], P["sc"]
    Xtr, ytr = P["Xtr"], P["ytr"]
    mu = vae.encode(Xtr)
    pca = PCA(2).fit(mu)
    L = pca.transform(mu)
    days_tr = cur.day[P["tr"]]
    snow_idx = [list(c.dates.strftime("%Y-%m-%d")).index(d) for d in SNOW_DAYS]
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    for k, colr in zip(range(3), [PALETTE[0], PALETTE[1], PALETTE[2]]):
        m = ytr == k
        axs[0].scatter(L[m, 0], L[m, 1], s=3 if k < 2 else 8, alpha=0.35 if k < 2 else 0.9, color=colr,
                       label=CLASS_NAMES[k])
    blz = np.isin(days_tr, snow_idx[:2])
    axs[0].scatter(L[blz, 0], L[blz, 1], s=10, facecolors="none", edgecolors="red", lw=0.6, label="blizzard Juno")
    axs[0].set_title("VAE latent space (PCA of means)")
    axs[0].legend(fontsize=7, markerscale=2)
    # interpolation weekday -> weekend in latent space
    z0, z1 = mu[ytr == 0].mean(0), mu[ytr == 1].mean(0)
    cmap = plt.get_cmap("coolwarm")
    for t in np.linspace(0, 1, 7):
        x = sc.inverse(vae.decode((1 - t) * z0 + t * z1)[None])
        axs[1].plot(to_shares(x)[0], color=cmap(t), lw=1.4)
    axs[1].set_title("Interpolation weekday (blue) -> weekend (red)")
    axs[1].set_xlabel("hour")
    zb = mu[blz].mean(0) if blz.any() else mu[ytr == 2].mean(0)
    for t in np.linspace(0, 1, 7):
        x = sc.inverse(vae.decode((1 - t) * z0 + t * zb)[None])
        axs[2].plot(to_shares(x)[0], color=plt.get_cmap("viridis")(t), lw=1.4)
    axs[2].set_title("Interpolation weekday -> blizzard day (yellow)")
    axs[2].set_xlabel("hour")
    savefig(fig, "s2_latent_interp")

    fig, axs = plt.subplots(1, 3, figsize=(13, 3.2))
    bs = [r_["beta"] for r_ in beta_rows]
    for key, a, lab in [("recon_mse", axs[0], "reconstruction MSE"), ("kl", axs[1], "KL (nats)"),
                        ("active_units", axs[2], "active latent units (of 6)")]:
        a.errorbar(bs, [r_[key]["mean"] for r_ in beta_rows], [r_[key]["std"] for r_ in beta_rows], fmt="o-",
                   color=PALETTE[0], capsize=3)
        a.set_xscale("log")
        a.set_xlabel("beta")
        a.set_title(lab)
    savefig(fig, "s2_beta_sweep")

    fig, axs = plt.subplots(1, 3, figsize=(13, 3.2), sharey=True)
    Xte, yte = P["Xte"], P["yte"]
    for k in range(3):
        real = to_shares(sc.inverse(Xte[yte == k]))
        fake = to_shares(sc.inverse(G.sample(2000, k, seed=11)))
        for q_, a_ in [(real, PALETTE[0]), (fake, PALETTE[1])]:
            axs[k].plot(np.median(q_, 0), color=a_)
            axs[k].fill_between(range(24), np.quantile(q_, 0.1, 0), np.quantile(q_, 0.9, 0), color=a_, alpha=0.15)
        axs[k].set_title(f"{CLASS_NAMES[k]}: real held-out (blue) vs cWGAN-GP (orange)")
        axs[k].set_xlabel("hour")
    savefig(fig, "s2_gan_samples")

    mc = res["per_seed"][0]["mode_collapse"]
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.0))
    h = np.array(P["hist"])
    axs[0].plot(h[:, 0], h[:, 1], color=PALETTE[2])
    axs[0].set_title("cWGAN-GP critic Wasserstein estimate")
    axs[0].set_xlabel("generator step")
    from sklearn.cluster import KMeans

    km = KMeans(20, n_init=10, random_state=0).fit(Xtr)
    pr = np.bincount(km.labels_, minlength=20) / len(Xtr)
    order = np.argsort(-pr)
    for i, (nm, F) in enumerate([("real", None), ("GAN", P["gan_mix"]), ("VAE", P["vae_s"])]):
        p = pr if F is None else np.bincount(km.predict(F), minlength=20) / len(F)
        axs[1].bar(np.arange(20) + (i - 1) * 0.28, p[order], 0.28, label=nm, color=PALETTE[i])
    axs[1].set_title(f"Mode test: share per real k-means bin (NDB gan={mc['gan']['ndb_significant_bins']}, "
                     f"vae={mc['vae']['ndb_significant_bins']} of 20)", fontsize=8)
    axs[1].legend(fontsize=7)
    priv = res["per_seed"][0]["privacy_dcr"]
    from sklearn.neighbors import NearestNeighbors

    nn_ = NearestNeighbors(n_neighbors=1).fit(Xtr)
    for nm, F, colr in [("held-out real", Xte, PALETTE[0]), ("GAN", P["gan_mix"], PALETTE[1]),
                        ("VAE", P["vae_s"], PALETTE[2])]:
        axs[2].hist(nn_.kneighbors(F)[0][:, 0], bins=60, histtype="step", density=True, color=colr, label=nm)
    axs[2].set_title(f"Distance to closest training record (ratio gan={priv['gan']['ratio']:.2f})")
    axs[2].legend(fontsize=7)
    savefig(fig, "s2_modes_privacy")

    fig, ax = plt.subplots(figsize=(7, 3))
    cfgs = list(summary["tstr"])
    x = np.arange(len(cfgs))
    for i, key in enumerate(["macro_f1", "rare_f1"]):
        ax.bar(x + (i - 0.5) * 0.38, [summary["tstr"][c_][key]["mean"] for c_ in cfgs], 0.38,
               yerr=[summary["tstr"][c_][key]["std"] for c_ in cfgs], capsize=3, color=PALETTE[i], label=key)
    ax.set_xticks(x, cfgs, rotation=15, fontsize=7)
    ax.set_title(f"Day-type classifier on real held-out days (mean +- sd, {len(seeds)} seeds)")
    ax.legend(fontsize=7)
    savefig(fig, "s2_tstr")

    path = save_json(res, "stage2" if not quick else "stage2_quick")
    with mlflow_run("stage2_generative", {"seeds": len(seeds), "gan_steps": gan_steps, "vae_epochs": vae_epochs,
                                          "latent": 6}) as log:
        log({"fd_vae": summary["fd"]["vae_vs_test"]["mean"], "fd_gan": summary["fd"]["gan_vs_test"]["mean"],
             "c2st_gan": summary["c2st_auc"]["gan"]["mean"],
             "rare_f1_trtr": summary["tstr"]["TRTR (real only)"]["rare_f1"]["mean"],
             "rare_f1_gan_aug": summary["tstr"]["real + GAN rare"]["rare_f1"]["mean"]}, [path])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)

"""Stage 3 - Is demand predicted worse in low-income zones?

Day-ahead hourly demand forecaster per zone (train Jan-Apr, test May-Jun 2015), audited by the
census income of each zone. Run: python pipelines/stage3_fairness.py   (~3 min)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import cross_val_predict  # noqa: E402

from hidden_districts.config import MIN_TRIPS_PER_ZONE, N_BOOT_CI, SEED, set_seed  # noqa: E402
from hidden_districts.data import load_counts, load_zone_meta  # noqa: E402
from hidden_districts.fairness import build_panel, fit_forecaster, zone_errors  # noqa: E402
from hidden_districts.utils import PALETTE, mlflow_run, save_json, savefig  # noqa: E402


def group_gap_ci(df: pd.DataFrame, value: str, g1, g2, weight: str | None = None, n_boot=N_BOOT_CI, seed=0):
    """Difference of (weighted) group means g1 - g2 with a 95% stratified bootstrap over zones."""
    rng = np.random.default_rng(seed)
    a, b = df[g1].reset_index(drop=True), df[g2].reset_index(drop=True)

    def m(x):
        return np.average(x[value], weights=None if weight is None else x[weight])

    point = m(a) - m(b)
    boots = [m(a.iloc[rng.integers(0, len(a), len(a))]) - m(b.iloc[rng.integers(0, len(b), len(b))])
             for _ in range(n_boot)]
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"gap": float(point), "ci_low": float(lo), "ci_high": float(hi), "g1_mean": float(m(a)),
            "g2_mean": float(m(b)), "n1": int(len(a)), "n2": int(len(b))}


def mean_ci(x: pd.DataFrame, value, weight=None, n_boot=N_BOOT_CI, seed=0):
    rng = np.random.default_rng(seed)
    x = x.reset_index(drop=True)

    def m(d):
        return np.average(d[value], weights=None if weight is None else d[weight])

    boots = [m(x.iloc[rng.integers(0, len(x), len(x))]) for _ in range(n_boot)]
    return {"mean": float(m(x)), "ci_low": float(np.quantile(boots, 0.025)),
            "ci_high": float(np.quantile(boots, 0.975)), "n": int(len(x))}


def evaluate(df, meta_z, weights=None):
    model = fit_forecaster(df, weights, seed=SEED)
    te = df[~df.is_train]
    p = model.predict(te)
    ze = zone_errors(te, p).merge(meta_z, on="zone_id")
    pooled_wape = float(np.abs(te.y - p).sum() / te.y.sum())
    low, high = ze.income_group == "low", ze.income_group == "high"
    return model, ze, pooled_wape, float(ze.wape[low].mean() - ze.wape[high].mean())


def main():
    set_seed(SEED)
    c = load_counts()
    meta = load_zone_meta()
    zones = c.zone_ids[c.counts.sum((1, 2)) >= MIN_TRIPS_PER_ZONE]
    meta_z = meta[meta.zone_id.isin(zones)].copy()
    q1, q2 = meta_z.income.quantile([1 / 3, 2 / 3])
    meta_z["income_group"] = np.where(meta_z.income <= q1, "low", np.where(meta_z.income >= q2, "high", "mid"))
    meta_z["location"] = np.where(meta_z.borough == "Manhattan", "Manhattan", "Outer boroughs")
    meta_z = meta_z[["zone_id", "zone", "borough", "income", "income_group", "location", "dist_midtown_km"]]
    df = build_panel(c, zones)
    res = {"n_zones": len(zones), "income_tercile_cutoffs": [float(q1), float(q2)],
           "n_rows_train": int(df.is_train.sum()), "n_rows_test": int((~df.is_train).sum())}

    model, ze, pooled, _ = evaluate(df, meta_z)
    te = df[~df.is_train]
    p_naive = (0.5 * te.mean7_same_hour + 0.5 * te.lag_168).to_numpy()
    res["accuracy"] = {"pooled_wape_model": pooled,
                       "pooled_wape_seasonal_naive": float(np.abs(te.y - p_naive).sum() / te.y.sum()),
                       "pooled_bias_model": float((model.predict(te) - te.y).sum() / te.y.sum())}

    low, high = ze.income_group == "low", ze.income_group == "high"
    ze["low"] = low
    ze["high"] = high
    metrics = {
        # metric 1: accuracy parity - mean zone WAPE (each zone counts once)
        "wape_gap_low_minus_high": group_gap_ci(ze, "wape", low, high),
        # metric 2: under-prediction parity - volume-weighted signed bias (negative = under-served)
        "bias_gap_low_minus_high": group_gap_ci(ze, "bias", low, high, weight="test_volume"),
        # decomposition: how much of the WAPE gap is irreducible Poisson noise of small counts?
        "noise_floor_gap": group_gap_ci(ze, "noise_floor_wape", low, high),
        "excess_wape_gap": group_gap_ci(ze, "excess_wape", low, high),
    }
    metrics["wape_ratio_low_over_high"] = metrics["wape_gap_low_minus_high"]["g1_mean"] / \
        metrics["wape_gap_low_minus_high"]["g2_mean"]
    res["fairness"] = metrics

    # does income matter once volume is controlled for?  OLS with bootstrap CIs over zones
    X = np.column_stack([np.ones(len(ze)), np.log(ze.test_volume), np.log(ze.income)])
    y = ze.wape.to_numpy()
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    rng = np.random.default_rng(SEED)
    bb = []
    for _ in range(N_BOOT_CI):
        i = rng.integers(0, len(y), len(y))
        bb.append(np.linalg.lstsq(X[i], y[i], rcond=None)[0])
    bb = np.array(bb)
    res["wape_regression"] = {name: {"coef": float(beta[j]), "ci_low": float(np.quantile(bb[:, j], 0.025)),
                                     "ci_high": float(np.quantile(bb[:, j], 0.975))}
                              for j, name in enumerate(["intercept", "log_test_volume", "log_income"])}
    X1 = X[:, [0, 2]]
    b1 = np.linalg.lstsq(X1, y, rcond=None)[0]
    res["wape_regression"]["log_income_alone"] = float(b1[1])

    # intersectional subgroup: income tercile x location
    inter = {}
    for g in ("low", "high"):
        for loc in ("Manhattan", "Outer boroughs"):
            sub = ze[(ze.income_group == g) & (ze.location == loc)]
            if len(sub) >= 3:
                inter[f"{g}-income / {loc}"] = {"wape": mean_ci(sub, "wape"),
                                                "bias": mean_ci(sub, "bias", weight="test_volume"),
                                                "excess_wape": mean_ci(sub, "excess_wape")}
            else:
                inter[f"{g}-income / {loc}"] = {"n": int(len(sub)), "note": "too few zones"}
    res["intersectional"] = inter

    # proxy feature: the model never sees income, but zone_log_volume (a model input) encodes it
    zl = df.groupby("zone_id").zone_log_volume.first()
    zz = meta_z.set_index("zone_id").loc[zl.index]
    is_low = (zz.income_group == "low").to_numpy().astype(int)
    proxies = {}
    for nm, F in [("zone_log_volume (model input)", zl.to_numpy()[:, None]),
                  ("dist_midtown_km (not a model input)", np.log1p(zz.dist_midtown_km.to_numpy())[:, None]),
                  ("Bronx flag (not a model input)", (zz.borough == "Bronx").to_numpy().astype(float)[:, None])]:
        pr = cross_val_predict(LogisticRegression(), F, is_low, cv=5, method="predict_proba")[:, 1]
        proxies[nm] = {"auc_predict_low_income": float(roc_auc_score(is_low, pr)),
                       "spearman_with_log_income": float(spearmanr(F[:, 0], np.log(zz.income))[0])}
    res["proxy"] = proxies

    # ---------------------------------------------------------------- mitigation + trade-off curve
    zone_vol = df[df.is_train].groupby("zone_id").y.sum()
    vol_row = df.zone_id.map(zone_vol / zone_vol.median()).to_numpy()
    low_row = df.zone_id.map(meta_z.set_index("zone_id").income_group.eq("low")).to_numpy()
    curve = []
    for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
        w = vol_row ** (-alpha)
        _, zea, pw, gap = evaluate(df, meta_z, w)
        bg = group_gap_ci(zea, "bias", zea.income_group == "low", zea.income_group == "high", "test_volume",
                          n_boot=200)
        curve.append({"strategy": "volume reweighting (income-blind)", "param": alpha, "pooled_wape": pw,
                      "wape_gap": gap, "bias_gap": bg["gap"], "mean_zone_wape": float(zea.wape.mean())})
        print(f"alpha={alpha}: pooled WAPE={pw:.4f} gap={gap:.4f} bias_gap={bg['gap']:.4f}")
    for lam in [2.0, 4.0, 8.0]:
        w = np.where(low_row, lam, 1.0)
        _, zea, pw, gap = evaluate(df, meta_z, w)
        bg = group_gap_ci(zea, "bias", zea.income_group == "low", zea.income_group == "high", "test_volume",
                          n_boot=200)
        curve.append({"strategy": "group reweighting (uses income)", "param": lam, "pooled_wape": pw,
                      "wape_gap": gap, "bias_gap": bg["gap"], "mean_zone_wape": float(zea.wape.mean())})
        print(f"lambda={lam}: pooled WAPE={pw:.4f} gap={gap:.4f} bias_gap={bg['gap']:.4f}")
    # post-processing, income-blind: online level recalibration with the last 14 days of actuals
    full_pred = model.predict(df)
    daily = df.assign(pred=full_pred).groupby(["zone_id", "date"])[["y", "pred"]].sum()
    roll = daily.groupby(level=0).transform(lambda x: x.shift(1).rolling(14, min_periods=7).sum())
    factor = (roll.y / roll.pred).clip(0.5, 2.0).fillna(1.0).rename("factor")
    te_f = te.join(factor, on=["zone_id", "date"])["factor"].to_numpy()
    p0 = model.predict(te)
    for gamma in [0.25, 0.5, 0.75, 1.0]:
        pa = p0 * te_f ** gamma
        zea = zone_errors(te, pa).merge(meta_z, on="zone_id")
        lo_, hi_ = zea.income_group == "low", zea.income_group == "high"
        bg = group_gap_ci(zea, "bias", lo_, hi_, "test_volume", n_boot=200)
        pw = float(np.abs(te.y - pa).sum() / te.y.sum())
        curve.append({"strategy": "online recalibration (income-blind)", "param": gamma, "pooled_wape": pw,
                      "wape_gap": float(zea.wape[lo_].mean() - zea.wape[hi_].mean()), "bias_gap": bg["gap"],
                      "bias_gap_ci": [bg["ci_low"], bg["ci_high"]], "mean_zone_wape": float(zea.wape.mean())})
        print(f"gamma={gamma}: pooled WAPE={pw:.4f} gap={curve[-1]['wape_gap']:.4f} bias_gap={bg['gap']:.4f}")
    res["tradeoff"] = curve

    # ---------------------------------------------------------------- figures
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    colr = ze.income_group.map({"low": PALETTE[1], "mid": "#bbbbbb", "high": PALETTE[0]})
    axs[0].scatter(ze.income / 1e3, ze.wape, s=10, c=colr)
    axs[0].set_xscale("log")
    axs[0].set_xlabel("zone median household income, $k (log)")
    axs[0].set_ylabel("zone WAPE (test May-Jun)")
    axs[0].set_title("Forecast error vs income (orange = low tercile)")
    axs[1].scatter(ze.test_volume, ze.wape, s=10, c=colr, label="model")
    order = np.argsort(ze.test_volume.to_numpy())
    axs[1].plot(ze.test_volume.to_numpy()[order], ze.noise_floor_wape.to_numpy()[order], color="k", lw=0.8,
                label="Poisson noise floor")
    axs[1].set_xscale("log")
    axs[1].set_xlabel("test-period pickups in zone (log)")
    axs[1].set_title("...but error is mostly a function of volume")
    axs[1].legend(fontsize=7)
    names = ["WAPE gap", "noise-floor gap", "excess WAPE gap", "bias gap"]
    keys = ["wape_gap_low_minus_high", "noise_floor_gap", "excess_wape_gap", "bias_gap_low_minus_high"]
    vals = [metrics[k]["gap"] for k in keys]
    err = [[metrics[k]["gap"] - metrics[k]["ci_low"] for k in keys], [metrics[k]["ci_high"] - metrics[k]["gap"]
                                                                      for k in keys]]
    axs[2].bar(names, vals, yerr=err, capsize=4, color=[PALETTE[1], "#999999", PALETTE[2], PALETTE[3]])
    axs[2].axhline(0, color="k", lw=0.6)
    axs[2].set_title("Low minus high income tercile (95% bootstrap CI)")
    axs[2].tick_params(axis="x", labelsize=7)
    savefig(fig, "s3_error_gap")

    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
    keys_i = [k for k, v in inter.items() if "wape" in v]
    for j, met in enumerate(["wape", "bias"]):
        m_ = [inter[k][met]["mean"] for k in keys_i]
        e_ = [[inter[k][met]["mean"] - inter[k][met]["ci_low"] for k in keys_i],
              [inter[k][met]["ci_high"] - inter[k][met]["mean"] for k in keys_i]]
        axs[j].barh([f"{k} (n={inter[k]['wape']['n']})" for k in keys_i], m_, xerr=e_, capsize=3,
                    color=PALETTE[j])
        axs[j].axvline(0, color="k", lw=0.6)
        axs[j].set_title(f"Intersectional: {'mean zone WAPE' if met == 'wape' else 'volume-weighted bias'}")
    savefig(fig, "s3_intersectional")

    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
    for strat, colr_, mk, sym in [("volume reweighting (income-blind)", PALETTE[0], "o-", "a"),
                                  ("group reweighting (uses income)", PALETTE[1], "s-", "l"),
                                  ("online recalibration (income-blind)", PALETTE[3], "^-", "g")]:
        pts = [curve[0]] + [r for r in curve if r["strategy"] == strat and r is not curve[0]]
        for ax, key in zip(axs, ["wape_gap", "bias_gap"]):
            ax.plot([r["pooled_wape"] for r in pts], [r[key] for r in pts], mk, color=colr_, label=strat, ms=4)
            for r in pts[1:]:
                ax.annotate(f"{sym}={r['param']:g}", (r["pooled_wape"], r[key]), fontsize=6, xytext=(3, 3),
                            textcoords="offset points")
    axs[0].set_ylabel("WAPE gap (low - high income)")
    axs[1].set_ylabel("bias gap (low - high); 0 = parity")
    axs[1].axhline(0, color="k", lw=0.6)
    for ax in axs:
        ax.set_xlabel("pooled WAPE, all zones (lower = more accurate)")
    axs[0].set_title("Accuracy parity: reweighting barely moves it")
    axs[1].set_title("Under-prediction parity: recalibration closes most of it")
    axs[0].legend(fontsize=6)
    savefig(fig, "s3_tradeoff")

    ze.to_csv(Path(__file__).resolve().parents[1] / "reports" / "results" / "stage3_zone_errors.csv", index=False)
    path = save_json(res, "stage3")
    with mlflow_run("stage3_fairness", {"model": "HGB poisson ratio-to-seasonal", "train_end": "2015-04-30"}) as log:
        log({"pooled_wape": pooled, "wape_gap": metrics["wape_gap_low_minus_high"]["gap"],
             "bias_gap": metrics["bias_gap_low_minus_high"]["gap"],
             "excess_wape_gap": metrics["excess_wape_gap"]["gap"]}, [path])
    print({k: {kk: round(vv, 4) for kk, vv in v.items() if isinstance(vv, float)} for k, v in metrics.items()
           if isinstance(v, dict)})
    print(res["wape_regression"])


if __name__ == "__main__":
    main()

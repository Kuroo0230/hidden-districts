"""Stage 3 building blocks: an hourly zone-demand forecaster and zone-level error metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.ensemble import HistGradientBoostingRegressor

from .data import Counts

TRAIN_END = "2015-04-30"  # train Jan-Apr, test May-Jun
FEATURES = ["hour", "dow", "is_special", "lag_24", "lag_168", "mean7_same_hour", "zone_mean_hour",
            "zone_log_volume"]


def build_panel(c: Counts, zone_ids) -> pd.DataFrame:
    """Long table zone x day x hour with day-ahead features (only information known the day before)."""
    zi = np.array([np.where(c.zone_ids == z)[0][0] for z in zone_ids])
    C = c.counts[zi].astype(np.float32)  # (Z, D, 24)
    Z, D, H = C.shape
    flat = C.reshape(Z, D * H)

    def lag(k):
        out = np.full_like(flat, np.nan)
        out[:, k:] = flat[:, :-k]
        return out

    lag24, lag168 = lag(24), lag(168)
    with np.errstate(all="ignore"):
        import warnings

        warnings.simplefilter("ignore", RuntimeWarning)
        m7 = np.nanmean(np.stack([lag(24 * k) for k in range(1, 8)]), axis=0)
    train_days = c.dates <= pd.Timestamp(TRAIN_END)
    zone_mean_hour = C[:, train_days].mean(1)  # (Z, 24) - computed on train only
    zone_logvol = np.log1p(C[:, train_days].sum((1, 2)) / train_days.sum())
    dates = np.repeat(c.dates.values, H)
    df = pd.DataFrame({
        "zone_id": np.repeat(np.asarray(zone_ids), D * H),
        "date": np.tile(dates, Z),
        "hour": np.tile(np.tile(np.arange(H), D), Z),
        "dow": np.tile(np.repeat(c.dates.dayofweek.values, H), Z),
        "is_special": np.tile(np.repeat(c.calendar_special.astype(int), H), Z),
        "lag_24": lag24.ravel(), "lag_168": lag168.ravel(), "mean7_same_hour": m7.ravel(),
        "zone_mean_hour": np.tile(zone_mean_hour, (1, D)).ravel(),
        "zone_log_volume": np.repeat(zone_logvol, D * H),
        "y": flat.ravel(),
    })
    df = df.dropna(subset=["lag_168"]).reset_index(drop=True)
    df["is_train"] = df["date"] <= pd.Timestamp(TRAIN_END)
    return df


def seasonal_base(d: pd.DataFrame) -> np.ndarray:
    """Seasonal-naive level: average of last week's same hour and the 7-day same-hour mean (+0.5)."""
    return (0.5 * d["mean7_same_hour"] + 0.5 * d["lag_168"] + 0.5).to_numpy()


class Forecaster:
    """Gradient boosting on the *ratio* y / seasonal_base (Poisson loss, weighted by the base).

    Trees cannot extrapolate levels; Uber demand grew ~50% Jan->Jun 2015, so modelling the ratio
    to a recent baseline keeps forecasts on the current level (bias -8% instead of -21%).
    """

    def __init__(self, seed: int = 0):
        self.m = HistGradientBoostingRegressor(loss="poisson", max_iter=300, learning_rate=0.08,
                                               max_leaf_nodes=63, early_stopping=False, random_state=seed)

    def fit(self, d: pd.DataFrame, sample_weight=None):
        b = seasonal_base(d)
        w = b if sample_weight is None else b * np.asarray(sample_weight)
        self.m.fit(d[FEATURES], d["y"].to_numpy() / b, sample_weight=w)
        return self

    def predict(self, d: pd.DataFrame) -> np.ndarray:
        return self.m.predict(d[FEATURES]) * seasonal_base(d)


def fit_forecaster(df: pd.DataFrame, sample_weight=None, seed: int = 0) -> Forecaster:
    tr = df.is_train.to_numpy()
    return Forecaster(seed).fit(df[tr], None if sample_weight is None else np.asarray(sample_weight)[tr])


def poisson_mae_floor(lam: np.ndarray) -> np.ndarray:
    """E|Y - lam| for Y ~ Poisson(lam): the error even a perfect-rate oracle cannot avoid."""
    lam = np.clip(lam, 1e-6, None)
    k = np.floor(lam)
    # closed form (mean absolute deviation of a Poisson): 2 * lam^(k+1) * exp(-lam) / k!,  k = floor(lam)
    return 2 * np.exp((k + 1) * np.log(lam) - lam - _lgamma(k + 1))


def _lgamma(x):
    from scipy.special import gammaln

    return gammaln(x)


def zone_errors(test: pd.DataFrame, pred: np.ndarray) -> pd.DataFrame:
    t = test.assign(pred=pred, abs_err=np.abs(test.y - pred), signed=pred - test.y,
                    floor=poisson_mae_floor(pred))
    g = t.groupby("zone_id")
    out = pd.DataFrame({
        "wape": g.abs_err.sum() / g.y.sum(),
        "bias": g.signed.sum() / g.y.sum(),  # < 0: demand under-predicted
        "noise_floor_wape": g.floor.sum() / g.y.sum(),
        "test_volume": g.y.sum(),
    })
    out["excess_wape"] = out.wape - out.noise_floor_wape
    return out.reset_index()


def check_poisson_floor():
    lam = np.array([0.5, 3.0, 20.0])
    mc = [np.abs(poisson.rvs(l_, size=200000, random_state=0) - l_).mean() for l_ in lam]
    return np.allclose(poisson_mae_floor(lam), mc, rtol=0.02)

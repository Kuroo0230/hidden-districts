"""Data loading: raw Uber pickups -> zone x day x hour tensor, zone metadata, zone profiles.

Raw sources (public, aggregated, no personal data):
  * Uber pickups in NYC, Jan-Jun 2015, released by the NYC TLC under a FOIL request
    and published by FiveThirtyEight (github.com/fivethirtyeight/uber-tlc-foil-response).
    Each row is one pickup with a timestamp and a TLC taxi-zone id -- no rider data.
  * TLC taxi-zone polygons (shapefile mirrored in github.com/toddwschneider/nyc-taxi-data).
  * Median household income per NYC ZIP code (ACS 5-year estimates, as compiled in
    github.com/jdawson-projects/Bracket-Breakdown) -> mapped to zones = sensitive proxy.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import AIRPORT_ZONES, DATA_PROC, DATA_RAW, HOLIDAYS, MIDTOWN_LATLON, RARE_DEVIATION_RATIO, SNOW_DAYS

COUNTS_FILE = DATA_PROC / "counts_zone_day_hour.npz"
META_FILE = DATA_PROC / "zone_meta.csv"


# --------------------------------------------------------------------------- counts
def build_counts(raw_csv=None) -> None:
    """Aggregate 14.3M raw pickups into a (263 zones, 181 days, 24 hours) count tensor."""
    raw_csv = raw_csv or DATA_RAW / "uber-raw-data-janjune-15.csv"
    df = pd.read_csv(raw_csv, usecols=["Pickup_date", "locationID"])
    ts = pd.to_datetime(df["Pickup_date"])
    dates = pd.date_range("2015-01-01", "2015-06-30", freq="D")
    day_idx = (ts.dt.normalize() - dates[0]).dt.days.to_numpy()
    hour = ts.dt.hour.to_numpy()
    zone = df["locationID"].to_numpy()
    keep = (zone >= 1) & (zone <= 263) & (day_idx >= 0) & (day_idx < len(dates))
    counts = np.zeros((263, len(dates), 24), dtype=np.int32)
    np.add.at(counts, (zone[keep] - 1, day_idx[keep], hour[keep]), 1)
    np.savez_compressed(
        COUNTS_FILE,
        counts=counts,
        zone_ids=np.arange(1, 264),
        dates=np.array([d.strftime("%Y-%m-%d") for d in dates]),
    )
    print(f"saved {COUNTS_FILE}  total pickups={counts.sum():,}  dropped={(~keep).sum():,}")


@dataclass
class Counts:
    counts: np.ndarray  # (zones, days, 24)
    zone_ids: np.ndarray
    dates: pd.DatetimeIndex
    _day_type: np.ndarray | None = None

    @property
    def is_weekend(self) -> np.ndarray:
        return np.asarray(self.dates.dayofweek >= 5)

    @property
    def calendar_special(self) -> np.ndarray:
        rare = {**HOLIDAYS, **SNOW_DAYS}
        return np.array([d in rare for d in self.dates.strftime("%Y-%m-%d")])

    def special_day_deviation(self) -> pd.DataFrame:
        """For each calendar-special day: L1 distance of its city-wide hourly share curve to the mean
        curve of its nominal type (weekday/weekend), relative to the median distance of ordinary days."""
        d = self.counts.sum(0).astype(float)
        sh = d / d.sum(1, keepdims=True)
        spec = self.calendar_special
        rows = []
        for nominal in (False, True):
            ordinary = (self.is_weekend == nominal) & ~spec
            mean = sh[ordinary].mean(0)
            typical = np.median(np.abs(sh[ordinary] - mean).sum(1))
            for i in np.where(spec & (self.is_weekend == nominal))[0]:
                same_wd = [j for j in (i - 14, i - 7, i + 7, i + 14) if 0 <= j < len(d)]
                rows.append(dict(date=self.dates[i].strftime("%Y-%m-%d"), weekday=self.dates[i].day_name(),
                                 l1=float(np.abs(sh[i] - mean).sum()), typical_l1=float(typical),
                                 deviation_ratio=float(np.abs(sh[i] - mean).sum() / typical),
                                 volume_vs_same_weekday=float(d[i].sum() / np.median(d[same_wd].sum(1)))))
        return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)

    @property
    def day_type(self) -> np.ndarray:
        """0 = weekday, 1 = weekend, 2 = rare.

        "Rare" is behavioural, not just calendar: a holiday or snow day counts as rare only if its
        city-wide hourly profile is > 3x further from its nominal type's mean than a typical day.
        (Presidents Day and two snowstorms looked exactly like ordinary weekdays -> not rare.)
        """
        if getattr(self, "_day_type", None) is None:
            t = self.is_weekend.astype(int)
            dev = self.special_day_deviation()
            rare = set(dev.date[dev.deviation_ratio > RARE_DEVIATION_RATIO])
            for i, d in enumerate(self.dates.strftime("%Y-%m-%d")):
                if d in rare:
                    t[i] = 2
            self._day_type = t
        return self._day_type


def load_counts() -> Counts:
    z = np.load(COUNTS_FILE, allow_pickle=False)
    return Counts(z["counts"], z["zone_ids"], pd.DatetimeIndex(z["dates"]))


# --------------------------------------------------------------------------- zone metadata
def _haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dl = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def build_zone_meta() -> pd.DataFrame:
    """Zone centroid, area, borough, distance to Midtown, airport flag and median income.

    Income per zone: median household income of the ZIP codes whose centroid lies inside the
    zone (mean if several); zones with no ZIP centroid inside get an inverse-distance-weighted
    average of the 3 nearest ZIP centroids. This is an approximation and is reported as such.
    """
    import shapefile
    import zipcodes
    from pyproj import Transformer
    from shapely.geometry import Point, shape
    from shapely.ops import unary_union

    to_wgs = Transformer.from_crs("EPSG:2263", "EPSG:4326", always_xy=True)
    to_sp = Transformer.from_crs("EPSG:4326", "EPSG:2263", always_xy=True)
    r = shapefile.Reader(str(DATA_RAW / "taxi_zones"))
    geoms: dict[int, list] = {}
    info: dict[int, tuple] = {}
    for sr in r.shapeRecords():
        rec = sr.record.as_dict()
        lid = int(rec["LocationID"])
        geoms.setdefault(lid, []).append(shape(sr.shape.__geo_interface__))
        info[lid] = (rec["zone"], rec["borough"])

    inc = json.loads((DATA_RAW / "zip_incomes.json").read_text())["New York City"]
    zips = []
    for z, v in inc.items():
        m = zipcodes.matching(z)
        if m and v is not None and v > 0:
            x, y = to_sp.transform(float(m[0]["long"]), float(m[0]["lat"]))
            zips.append((z, float(v), x, y))
    zdf = pd.DataFrame(zips, columns=["zip", "income", "x", "y"])

    rows = []
    for lid in sorted(geoms):
        g = unary_union(geoms[lid])
        c = g.centroid
        lon, lat = to_wgs.transform(c.x, c.y)
        inside = [i for i, rr in zdf.iterrows() if g.contains(Point(rr.x, rr.y))]
        if inside:
            income = float(zdf.loc[inside, "income"].mean())
            method = "inside"
        else:
            d = np.hypot(zdf.x - c.x, zdf.y - c.y).to_numpy()
            nn = np.argsort(d)[:3]
            w = 1.0 / np.maximum(d[nn], 1.0)
            income = float(np.sum(w * zdf.income.to_numpy()[nn]) / w.sum())
            method = "idw3"
        rows.append(
            dict(
                zone_id=lid,
                zone=info[lid][0],
                borough=info[lid][1],
                lat=lat,
                lon=lon,
                area_km2=g.area * 0.09290304e-6,  # ft^2 -> km^2
                dist_midtown_km=float(_haversine_km(lat, lon, *MIDTOWN_LATLON)),
                is_airport=int(lid in AIRPORT_ZONES),
                is_manhattan=int(info[lid][1] == "Manhattan"),
                income=income,
                income_method=method,
            )
        )
    meta = pd.DataFrame(rows)
    meta.to_csv(META_FILE, index=False)
    print(f"saved {META_FILE}: {len(meta)} zones, income inside={(meta.income_method=='inside').sum()}")
    return meta


def load_zone_meta() -> pd.DataFrame:
    return pd.read_csv(META_FILE)


# --------------------------------------------------------------------------- profiles
HOUR_COLS = [f"wd_{h:02d}" for h in range(24)] + [f"we_{h:02d}" for h in range(24)]


def profile_from_counts(weekday_counts: np.ndarray, weekend_counts: np.ndarray) -> np.ndarray:
    """48-dim shape profile: share of a zone's weekday (resp. weekend) demand in each hour.

    Shares, not raw counts: the profile describes *when* a zone is used, not *how much*, so
    a quiet zone and a busy zone with the same rhythm look alike. Volume is kept separately.
    """
    wd = np.asarray(weekday_counts, dtype=float)
    we = np.asarray(weekend_counts, dtype=float)
    wd = wd / max(wd.sum(), 1e-9)
    we = we / max(we.sum(), 1e-9)
    return np.concatenate([wd, we])


def build_zone_profiles(c: Counts, day_mask: np.ndarray | None = None, min_trips: int = 0) -> pd.DataFrame:
    """One row per zone: 48 hourly shares + log daily volume + weekend/weekday volume ratio."""
    day_mask = np.ones(len(c.dates), bool) if day_mask is None else day_mask
    wk = c.is_weekend & day_mask
    wd = (~c.is_weekend) & day_mask & ~c.calendar_special
    rows = []
    for i, zid in enumerate(c.zone_ids):
        tot = c.counts[i, day_mask].sum()
        if tot < min_trips:
            continue
        wd_c = c.counts[i, wd].sum(0)
        we_c = c.counts[i, wk].sum(0)
        prof = profile_from_counts(wd_c, we_c)
        rows.append(
            [int(zid), *prof, np.log10(tot / day_mask.sum() + 1),
             (we_c.sum() / max(wk.sum(), 1)) / max(wd_c.sum() / max(wd.sum(), 1), 1e-9)]
        )
    return pd.DataFrame(rows, columns=["zone_id", *HOUR_COLS, "log_daily_volume", "weekend_ratio"])


if __name__ == "__main__":
    build_counts()
    build_zone_meta()

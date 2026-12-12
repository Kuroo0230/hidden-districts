# Data

All data are public and aggregated; no record describes an individual person.

| File | Source | What it is |
|---|---|---|
| `raw/uber-raw-data-janjune-15.csv` | NYC TLC via FOIL request, published by FiveThirtyEight (`fivethirtyeight/uber-tlc-foil-response`) | 14.27 M Uber pickups, Jan-Jun 2015: timestamp + TLC taxi-zone id only |
| `raw/taxi_zones.*` | NYC TLC taxi-zone shapefile (mirror in `toddwschneider/nyc-taxi-data`) | 263 zone polygons, EPSG:2263 |
| `raw/zip_incomes.json` | ACS 5-year median household income by NYC ZIP (compiled in `jdawson-projects/Bracket-Breakdown`) | 201 ZIP codes |
| `processed/counts_zone_day_hour.npz` | built by `python -m hidden_districts.data` | int32 tensor (263 zones, 181 days, 24 hours) |
| `processed/zone_meta.csv` | same | centroid, area, borough, distance to Midtown, airport flag, income per zone |
| `processed/zone_clusters.csv` | `pipelines/stage1_clustering.py` | Stage 1 cluster labels per zone |

Raw files are not committed (size). Rebuild with `bash scripts/download_data.sh && PYTHONPATH=src python -m hidden_districts.data`.

**Income per zone is an approximation.** It is the mean income of the ZIP codes whose centroid falls inside the
zone (151 zones) or an inverse-distance-weighted mean of the 3 nearest ZIP centroids (109 zones). The ACS vintage
(about 2021) is later than the trips (2015). Both points are listed as limitations in the report.

The city is New York, not Almaty: Almaty has no public zone-level trip data. The method transfers directly
(see the 2030 essay in the report).

#!/usr/bin/env bash
# Download the raw public data (~70 MB zipped). Only needed to rebuild data/processed from scratch;
# the aggregated tensors used by every pipeline are already committed in data/processed/.
set -euo pipefail
cd "$(dirname "$0")/../data/raw"
GH=https://raw.githubusercontent.com
curl -fL -o uber-raw-data-janjune-15.csv.zip \
  $GH/fivethirtyeight/uber-tlc-foil-response/master/uber-trip-data/uber-raw-data-janjune-15.csv.zip
unzip -o -q uber-raw-data-janjune-15.csv.zip uber-raw-data-janjune-15.csv
curl -fL -o taxi-zone-lookup.csv \
  $GH/fivethirtyeight/uber-tlc-foil-response/master/uber-trip-data/taxi-zone-lookup.csv
tr '\r' '\n' < taxi-zone-lookup.csv > lookup.csv
for ext in shp shx dbf prj; do
  curl -fL -o taxi_zones.$ext $GH/toddwschneider/nyc-taxi-data/master/shapefiles/taxi_zones/taxi_zones.$ext
done
curl -fL -o zip_incomes.json $GH/jdawson-projects/Bracket-Breakdown/main/assets/data/incomes.json
echo "raw data ready in data/raw"

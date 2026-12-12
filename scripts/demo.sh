#!/usr/bin/env bash
# 2-minute demo script for the video: start the API, show health, a prediction, a rejected input.
set -euo pipefail
cd "$(dirname "$0")/.."
uvicorn api.main:app --port 8000 > /tmp/api.log 2>&1 &
PID=$!; trap "kill $PID" EXIT; sleep 3
echo "== GET /health"; curl -s localhost:8000/health | python -m json.tool
WD='[30,15,8,6,8,20,60,110,150,120,100,105,115,110,120,140,180,230,260,240,210,190,150,90]'
WE='[120,90,60,35,20,15,18,30,55,80,110,130,150,160,165,170,180,190,200,190,180,175,165,140]'
echo "== POST /predict (Midtown-like zone)"
curl -s -X POST localhost:8000/predict -H 'content-type: application/json' \
  -d "{\"zone_id\":161,\"weekday_hourly\":$WD,\"weekend_hourly\":$WE}" | python -m json.tool
# real Jan-Jun 2015 averages for Jackson Heights (zone 129) and East Village (zone 79)
CM='[5,4,2,2,3,5,7,13,16,10,8,8,7,7,7,7,8,8,9,9,8,8,8,7]'
CE='[11,9,7,5,6,5,5,6,9,11,11,13,12,13,12,13,14,14,15,15,14,15,15,13]'
echo "== POST /predict (Jackson Heights, Queens)"
curl -s -X POST localhost:8000/predict -H 'content-type: application/json' \
  -d "{\"zone_id\":129,\"weekday_hourly\":$CM,\"weekend_hourly\":$CE}" | python -m json.tool
NM='[85,50,30,21,23,32,52,81,107,129,83,57,52,50,52,58,62,67,90,115,130,148,165,169]'
NE='[342,306,204,137,76,34,26,27,38,52,69,83,96,101,104,111,126,130,146,164,171,177,208,221]'
echo "== POST /predict (East Village, Manhattan)"
curl -s -X POST localhost:8000/predict -H 'content-type: application/json' \
  -d "{\"zone_id\":79,\"weekday_hourly\":$NM,\"weekend_hourly\":$NE}" | python -m json.tool
echo "== POST /predict with 23 hours -> 422"
curl -s -o /dev/null -w "HTTP %{http_code}\n" -X POST localhost:8000/predict -H 'content-type: application/json' \
  -d '{"weekday_hourly":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23],"weekend_hourly":[1]}'
echo "== drift alert summary"; python - <<'PY'
import json; d = json.load(open("reports/results/stage4_drift.json"))
t = d["weekly_psi_am_peak"]
for w, a, b in zip(t["week_start"], t["natural / corridor"], t["bus lane / corridor"]):
    print(w, f"natural {a:.2f}", f"bus lane {b:.2f}", "ALERT" if b > 0.25 else "")
PY

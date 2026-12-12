# The Hidden Districts — urban mobility types without labels

**Machine Learning II · RK2 final project · Variant 1** · Орынбек Ақниет Ерланұлы · instructor Kaussylkhanova A.T.

> **Thesis defended:** *Clusters of urban behaviour reflect infrastructure, not people.*
>
> **For:** zone types are predicted much better from infrastructure (distance to Midtown, airport, Manhattan,
> zone size; balanced accuracy 0.70 for k = 2) than from census income (0.57, chance 0.50), and the forecast-error gap
> between poor and rich zones disappears once trip volume is controlled for (income coefficient 0.014,
> 95% CI [-0.018, 0.044]).
> **Against:** income still correlates with the main demand axis after removing distance (partial ρ = -0.22), and
> low-income zones are systematically *under-predicted* (-19% vs -6%), a harm that sits in the data, not in the
> label "infrastructure".

The city is **New York** (Uber pickups by TLC taxi zone, Jan–Jun 2015, 14.26 M trips): Almaty publishes no
zone-level trip data. Every method here transfers to Almaty once such data exist (see the 2030 essay in the report).

## Repository map

```
data/            raw (downloaded) and processed (committed, 0.8 MB) data — see data/README.md
src/hidden_districts/
  config.py      paths, seeds, constants          data.py        raw → zone×day×hour tensor, profiles, income
  clustering.py  features, k selection, ARI, null models, naming
  generative.py  daily curves, VAE, conditional WGAN-GP, FD / C2ST / NDB / DCR metrics
  fairness.py    day-ahead forecaster, Poisson noise floor, zone errors
  model.py       deployable MobilityTypeModel        drift.py       PSI and KS
  utils.py       figures, JSON, bootstrap, MLflow
pipelines/       stage1_clustering.py · stage2_generative.py · stage3_fairness.py ·
                 stage4_train_model.py · stage4_drift.py
api/main.py      FastAPI service (/health, /predict, /predict/batch, /model-info)
tests/           16 pytest tests (API contract + validation, drift, data, fairness)
notebooks/       01–04: one executed notebook per stage (reads pipeline outputs; RUN=True recomputes)
models/          mobility_model.joblib + mobility_model.json (version card)
reports/         figures/*.png, results/*.json (every number in the report), report.pdf
docs/            model_card.md / model_card.pdf
mlruns/          MLflow tracking (local file store)
```

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt                      # Python 3.13, CPU only

# optional: rebuild data/processed from the raw public files (~70 MB download)
bash scripts/download_data.sh && PYTHONPATH=src python -m hidden_districts.data

python pipelines/stage1_clustering.py      # ~30 s
python pipelines/stage2_generative.py      # ~20 min on 2 CPU cores (5 seeds + beta sweep); --quick for 1 min
python pipelines/stage3_fairness.py        # ~1.5 min
python pipelines/stage4_train_model.py     # ~5 s  -> models/mobility_model.joblib
python pipelines/stage4_drift.py           # ~5 s
python scripts/make_notebooks.py           # re-executes notebooks/
python scripts/build_report.py             # reports/report.pdf and docs/model_card.pdf from results/*.json
pytest -q && ruff check src api pipelines tests
mlflow ui --backend-store-uri ./mlruns     # browse all runs (set MLFLOW_ALLOW_FILE_STORE=true)
```

Seeds are fixed (`config.SEED = 42`, `config.SEEDS = [0..4]`). Every result that depends on randomness is reported as
mean ± sd over 5 runs; uncertainty on group gaps uses 1000-sample bootstraps over zones.

## Serve the model

```bash
uvicorn api.main:app --reload                       # local
docker build -t hidden-districts-api . && docker run -p 8000:8000 hidden-districts-api
curl localhost:8000/health
curl -X POST localhost:8000/predict -H 'content-type: application/json' -d '{
  "zone_id": 161,
  "weekday_hourly": [30,15,8,6,8,20,60,110,150,120,100,105,115,110,120,140,180,230,260,240,210,190,150,90],
  "weekend_hourly": [120,90,60,35,20,15,18,30,55,80,110,130,150,160,165,170,180,190,200,190,180,175,165,140]}'
```

Input = average pickups per hour on a typical weekday and weekend day (24 + 24 non-negative numbers). Pydantic
rejects wrong lengths, negative/NaN values, all-zero or too-sparse profiles and zone ids outside 1–263 (HTTP 422).
The response gives the type, a soft confidence, the margin to the second type and an out-of-distribution flag.
The serving image installs only `requirements-api.txt` (no torch).

**CI** (`.github/workflows/ci.yml`): ruff lint → pytest → `docker build` → container smoke test on `/health`.
CI does not check model quality, data drift, or that results still match the report; those are covered by the
pipelines and by monitoring (below).

## Monitoring and drift

`pipelines/stage4_drift.py` simulates a bus lane opening on 4 May 2015 in 23 Bronx commuter zones (40% of weekday
peak-hour pickups removed). Findings:

* **Global monitoring misses it.** PSI of AM-peak share over all zones: 0.029 ± 0.000 (stable).
  In the corridor segment: 0.148 ± 0.008 over the 12-week window, and weekly PSI 0.28–1.14 after opening
  (natural spring drift in the same zones never exceeds 0.17).
* **KS is too sensitive at this sample size.** With ~18 000 zone-days the KS test flags even the no-intervention
  control; PSI with thresholds 0.10 / 0.25 is used for alerting, KS as a secondary signal.
* **Weekly re-labelling is noisy for sparse zones**: 62% of corridor zone-weeks already differ from the training
  label in the reference period, so type changes are only acted on after 4+ consecutive weeks.

Alert policy: segment-level PSI > 0.25 on any shape feature in 2 of 3 consecutive weeks → page the owner;
0.10–0.25 → ticket. Volume features are expected to drift (Uber grew ~50% Jan→Jun) and do not page.

**Data drift or concept drift?** A PSI alert on input shares is *data drift* (the profiles changed). It becomes
*concept drift* if the same profile should now map to a different type or demand — e.g. after a bus lane, a
"commuter" rhythm with fewer peak pickups no longer means fewer commuters. First step on an alert: check whether
the shift is localised (segment PSI) and coincides with a known infrastructure change; then re-estimate types on
the new window and compare with ARI before switching.

## Rollback plan

1. Every model is versioned: `models/mobility_model.json` (version, training window, data hash, silhouette,
   ARI vs Stage 1) and logged as an MLflow run with the artifact. Images are tagged with the git SHA.
2. **Trigger** a rollback if any of: `/health` not `ok` after deploy; > 1% of requests return 5xx; the share of
   `out_of_distribution` predictions doubles vs the previous version; ARI between the new and previous model's
   labels on the reference zones < 0.5 without an explained infrastructure change.
3. **Roll back** by redeploying the previous image tag (`docker run … hidden-districts-api:<previous-sha>`), or
   locally by restoring the artifact: `git checkout <tag> -- models/mobility_model.joblib` or downloading it from
   the previous MLflow run, then restart the service (`MODEL_PATH` env var points to the file).
4. Freeze retraining, record the incident, and re-run `pipelines/stage4_drift.py` on the new window before
   trying again.

## Ethics in one paragraph

The types describe *when* pickups happen in a zone, never who lives there. The forecaster used in the bias
audit is 1.9× less accurate in low-income zones because they produce fewer trips (Poisson noise explains 85% of
the gap), but it also under-predicts them by 13 points more, which would send fewer cars there. Online
recalibration (income-blind) closes that bias gap (-0.131 → -0.007) at no accuracy cost. Do not use either model
to rank neighbourhoods or allocate public money without the noise-floor caveat in `docs/model_card.md`.

## Use of AI tools

Stated as required by the course rules; see the last section of `reports/report.pdf`.

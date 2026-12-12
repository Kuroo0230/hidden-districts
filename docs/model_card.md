# Model Card — Hidden Districts mobility models

Version 1.0.0 · owner: Orynbek Akniet (RK2, Variant 1) · trained 2015-01-01…2015-03-31 · data hash `5ca8c0df6b87b8b0`

## Models

(A) **Mobility-type classifier** (served by the API): Hellinger features of 48 hourly shares + weekend ratio → PCA-8 → k-means, k = 5 types: Downtown mixed (evening peak), Core hubs: Midtown & airports, Outer-borough commuter (AM origin), Nightlife, Manhattan residential (balanced week). (B) **Day-ahead demand forecaster** (audit model, not served): gradient boosting, Poisson loss, on the ratio to a seasonal baseline.

## Intended use

Exploratory planning support: describe when a zone is used, compare zones, flag zones whose rhythm changes after an infrastructure change. Inputs are aggregated pickups per zone and hour. **Not intended** for ranking neighbourhoods, allocating public budgets, pricing, or any decision about individuals, and not for cities other than NYC without re-fitting.

## Data

Uber pickups NYC Jan–Jun 2015 (TLC FOIL, FiveThirtyEight), 14.26 M trips, no personal fields; TLC taxi zones; ACS ZIP median income mapped to zones (used only for auditing).

## Performance

(A) silhouette 0.20; bootstrap stability ARI 0.74 ± 0.15 (20 samples); only k = 2 is strongly supported (ARI 0.85 ± 0.17); real silhouette beats a Gaussian null at k = 5 (0.22 vs 95th pct 0.18) but modestly. Seasonal consistency: ARI 0.46 vs full-period labels. (B) pooled WAPE 0.234 (seasonal naive 0.285), test May–Jun 2015.

## Fairness (B, income terciles, 95% bootstrap CI)

Mean zone WAPE low 0.595 vs high 0.310, gap 0.285 [0.214, 0.352]; 85% of it is the Poisson noise floor. Volume-weighted bias low -0.191 vs high -0.060, gap -0.131 [-0.157, -0.110] (under-prediction). Worst subgroup: low-income outer boroughs, bias -0.227. Proxy: zone level predicts low income (AUC 0.74).

## Mitigation

Income-blind online recalibration (14-day actual/predicted ratio, power γ). Recommended γ = 0.75: bias gap -0.042, pooled WAPE 0.2314. Reweighting did not help. Accuracy parity cannot be reached without more data in quiet zones.

## Limitations and risks

Uber demand is not all mobility; 2015 data; income is approximate and later than the trips; k = 5 types partition a continuum, so use probabilities and the margin; 43 low-volume zones receive no type; weekly re-classification is noisy for sparse zones. Feedback loop risk: under-forecasting reduces service, which reduces future demand.

## Monitoring and maintenance

Weekly PSI (and KS as secondary) on AM/PM/night shares per segment; alert at PSI > 0.25 in 2 of 3 weeks. Out-of-distribution share and 5xx rate trigger rollback to the previous image tag / MLflow artifact (README).

## Ethical considerations

Types describe infrastructure rhythms, not residents; do not present a zone type as a description of its people. Who could be harmed: residents of low-income, outer-borough zones, through fewer vehicles dispatched or lower priority in planning. Sign-off: I would sign this card for exploratory use with the noise-floor and under-prediction caveats shown next to every map, and not for allocation decisions.

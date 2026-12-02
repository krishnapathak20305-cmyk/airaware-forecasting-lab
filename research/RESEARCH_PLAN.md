# Research plan

## Research question

Can hourly metal-oxide sensor responses and weather measurements predict the reference analyzer's CO concentration one hour later, and how does that compare with a persistence forecast?

## Why this is more than a model demo

The experiment has a defined forecast horizon, a leakage-aware feature boundary, chronological validation, a final held-out test period, two explicit baselines, and a written limitations section. Model selection uses validation MAE; the final test period is reserved for reporting.

## Hypotheses

1. A persistence forecast using the current reference CO reading will be a difficult baseline at a one-hour horizon.
2. Nonlinear tree models may improve on Ridge Regression because sensor-response relationships can be nonlinear.
3. Sensor and meteorological variables may provide predictive signal, but the model may be affected by documented sensor drift and site-specific conditions.

These are hypotheses to evaluate, not results.

## Variables and prediction boundary

- Target: next-hour CO(GT), in mg/m³.
- Model inputs: five PT08 sensor-response columns plus temperature, relative humidity, and absolute humidity at the current hour; trailing sensor features; target-hour calendar features.
- Excluded from learned-model inputs: current and future reference-analyzer pollutant measurements such as CO(GT), NOx(GT), NO2(GT), C6H6(GT), and NMHC(GT).
- Persistence baseline: current-hour CO(GT), kept separate from model inputs.
- Missing marker: -200 is converted to missing before imputation.
- Forecast examples require consecutive timestamps exactly one hour apart.

## Evaluation design

Sort by timestamp and split in order: first 70% train, following 15% validation, final 15% test. Fit imputation and models only on the relevant training window. Select among Ridge, Random Forest, and Histogram Gradient Boosting using validation MAE; refit the selected pipeline on train plus validation and evaluate the test set once. Report MAE, RMSE, and R².

## Limitations

The source is historical (2004–2005), from one Italian city, and includes sensor drift and missing values. One chronological holdout measures performance on a later period in this dataset; it does not prove geographic transfer, future generalization, causal relationships, or suitability for public warnings.

## Good next experiments

- Compare the final-period holdout with rolling-origin validation.
- Evaluate performance by season, hour, and concentration range.
- Measure uncertainty with time-aware bootstrap intervals.
- Compare sensor-only predictions with persistence when current reference readings are missing.
- Add a second city only after checking its license, column meanings, units, and sampling interval.
- Track feature and target drift before attempting deployment.

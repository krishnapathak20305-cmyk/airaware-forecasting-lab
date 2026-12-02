# AirAware Lab: One-Hour Air Quality Forecasting

**Live Jaipur dashboard:** [See the latest area-level estimate](https://krishnapathak20305-cmyk.github.io/airaware-forecasting-lab/). It fetches modelled PM2.5, PM10, and European AQI from the CAMS global forecast through Open-Meteo. The page is set to Jaipur and lets visitors search by city. These are broad-grid model estimates, not CPCB station observations or India's National AQI. The historical ML experiment below is a separate study using 2004–05 records from Italy; it does not forecast Jaipur.

A reproducible machine-learning research project that forecasts the next hour's carbon monoxide (CO) concentration from historical air-quality sensor readings.

The project uses the UCI Air Quality dataset: hourly sensor and reference-analyzer observations collected in an Italian city from March 2004 to February 2005. UCI reports 9,358 usable instances and 15 features. The data contains missing values marked as -200. Source and attribution: https://archive.ics.uci.edu/dataset/360/air+quality and https://doi.org/10.24432/C59K5F. Dataset license: CC BY 4.0; credit Saverio Vito and the UCI Machine Learning Repository.

## What it does

- Downloads the dataset from UCI when first run.
- Cleans date/time fields, converts the -200 missing-value marker, and removes invalid timestamps.
- Defines a genuine one-hour-ahead target; rows separated by gaps are not treated as adjacent hours.
- Uses sensor responses and weather readings available at prediction time. Reference-analyzer pollutant measurements are excluded from model features to avoid target leakage.
- Creates time-of-day, weekday, sensor-lag, and trailing sensor-average features.
- Compares Ridge Regression, Random Forest, and Histogram Gradient Boosting using chronological train/validation/test windows.
- Selects a model using validation MAE, then evaluates the chosen model once on the held-out test period.
- Compares against a persistence baseline (current reference CO reading) and a training-median baseline.
- Saves metrics, predictions, permutation importance, plots, and a run report to artifacts/.
- Includes a Streamlit dashboard for exploring generated results.

## Project status

This repository was prepared with AI assistance as a student learning project. Review the code, rerun the experiment, and make your own contribution before presenting it as independently built work.

## Quick start

Use Python 3.10 or newer.

    python -m venv .venv
    source .venv/bin/activate

On Windows PowerShell, activate with:

    .venv/Scripts/Activate.ps1

Install and run:

    python -m pip install -e .
    python -m airquality_lab

Open the dashboard after the experiment finishes:

    streamlit run src/airquality_lab/dashboard.py

The first run needs an internet connection to download the public UCI data. It does not need API keys or user data. If you already have the UCI archive, set AIRQUALITY_DATA_ZIP to its local path before running.

## Method

The observations stay in chronological order: the earliest 70% is training, the next 15% is validation, and the latest 15% is the final test set. Imputation is fitted inside each model pipeline using training data only. The selected model is chosen by validation MAE, then refitted on train plus validation before the single final test evaluation. No random row split is used.

The persistence baseline answers: “How well would the forecast do if next hour looked like the current reference CO reading?” It is an intentionally strong, clearly labelled baseline. The learned models receive sensor responses and weather variables, not current reference pollutant readings.

## Results from the first run

On the final chronological test window (1,151 examples), Random Forest was selected by validation MAE and achieved **0.4180 mg/m³ MAE**, **0.5895 mg/m³ RMSE**, and **0.7862 R²**. The persistence baseline achieved **0.5240 mg/m³ MAE** and **0.8029 mg/m³ RMSE** on rows with a current reference reading. That is about **20.2% lower MAE** for this one held-out period. The training-median baseline MAE was 0.9782 mg/m³.

These are measured results for this dataset and split, not a guarantee of performance elsewhere. See artifacts/run_report.md, artifacts/metrics.json, and artifacts/test_predictions.csv for the full record. Do not use this historical single-site model for present-day or health decisions.

![Held-out forecasts](artifacts/test_forecast.png)


## Responsible use and limitations

This is a learning and research project, not a current air-quality service. The dataset is historical, from one monitoring location, and may contain sensor drift. A good score here does not show that the model works in another city, with modern sensors, or during future pollution events. It must not be used for health, emergency, or policy decisions.

## Project map

- src/airquality_lab/data.py — download and clean the UCI source.
- src/airquality_lab/features.py — create leakage-aware one-hour-ahead examples.
- src/airquality_lab/experiment.py — chronological evaluation and artifacts.
- src/airquality_lab/dashboard.py — results viewer.
- research/RESEARCH_PLAN.md — research question, hypotheses, and extension ideas.
- research/RESUME_NOTES.md — accurate résumé wording guidance.
- artifacts/ — generated outputs after running the experiment.

## Live forecast data source

The Jaipur page requests city coordinates and air-quality estimates from the public Open-Meteo Geocoding and Air Quality APIs. The global CAMS forecast grid is approximately 45 km and updates about twice daily. The page requests no GPS or street address. Open-Meteo and Copernicus Atmosphere Monitoring Service (CAMS) attribution is shown on the site. Open-Meteo's free API is limited to non-commercial use and requires attribution; review its [terms](https://open-meteo.com/en/terms) before changing how this project is used.

## Historical data citation

Vito, S. (2008). Air Quality [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C59K5F

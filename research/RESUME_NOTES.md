# Résumé notes

This project was initially prepared with AI assistance. Before listing it as your project, study the code, rerun the experiment, and make a contribution you can explain clearly. Describe your own work accurately.

## Project title

**AirAware Lab — One-Hour Air Quality Forecasting**

## Evidence from the recorded run

The selected Random Forest achieved 0.4180 mg/m³ MAE on 1,151 rows in the final chronological test window. The persistence baseline scored 0.5240 mg/m³ MAE on rows where a current reference reading was available. The project report records RMSE and R² too. These numbers describe one historical, single-site holdout only.

## Draft bullet after you understand and personalize the project

Compared Ridge Regression, Random Forest, and Histogram Gradient Boosting for one-hour-ahead CO forecasting on UCI sensor data, using leakage-aware features, chronological validation, and a held-out test set; Random Forest achieved 0.4180 mg/m³ test MAE versus 0.5240 mg/m³ for the persistence baseline.

Adjust “compared” and other verbs to match what you personally did. If you have not rerun and reviewed the results yourself, leave the metrics off your public profile.

## Do not claim

- That this predicts current air quality in your city.
- That it provides health advice or public warnings.
- That it demonstrates original scientific discovery.
- Any accuracy, impact, or deployment metric that is not in the generated artifacts.

## Skills shown in the repository

Python, pandas, NumPy, scikit-learn, regression, feature engineering, missing-data handling, time-aware validation, leakage prevention, baseline comparison, model interpretation, and Streamlit.

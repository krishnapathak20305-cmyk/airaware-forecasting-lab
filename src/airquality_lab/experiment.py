from __future__ import annotations

import json
from pathlib import Path
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from airquality_lab.data import dataset_summary, load_air_quality
from airquality_lab.features import make_supervised

DEFAULT_ARTIFACTS = Path("artifacts")
SEED = 42


def _pipeline(estimator) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
        ("model", estimator),
    ])


def _metrics(actual: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
    }


def _write_plot_files(predictions: pd.DataFrame, importance: pd.DataFrame, out: Path) -> None:
    test = predictions.tail(min(240, len(predictions)))
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(test["target_time"], test["actual"], label="Observed CO", linewidth=1.5, color="#111827")
    ax.plot(test["target_time"], test["model_prediction"], label="Selected model", linewidth=1.2, color="#2563eb")
    ax.plot(test["target_time"], test["persistence_prediction"], label="Persistence baseline", linewidth=1, alpha=0.75, color="#f97316")
    ax.set_title("Held-out test period: observed vs predicted CO")
    ax.set_ylabel("CO concentration (mg/m³)")
    ax.set_xlabel("Target timestamp")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out / "test_forecast.png", dpi=160)
    plt.close(fig)

    model_mae = mean_absolute_error(predictions["actual"], predictions["model_prediction"])
    persistence_rows = predictions.dropna(subset=["persistence_prediction"])
    persistence_mae = mean_absolute_error(
        persistence_rows["actual"], persistence_rows["persistence_prediction"]
    )
    median_mae = mean_absolute_error(
        predictions["actual"], predictions["training_median_baseline"]
    )
    labels = ["Selected model", "Persistence", "Training median"]
    values = [model_mae, persistence_mae, median_mae]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(labels, values, color=["#2563eb", "#f97316", "#9ca3af"])
    ax.set_title("Test MAE (lower is better)")
    ax.set_ylabel("MAE (mg/m³)")
    ax.tick_params(axis="x", rotation=12)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / "test_mae.png", dpi=160)
    plt.close(fig)

    if not importance.empty:
        top = importance.head(15).sort_values("importance_mean")
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"], color="#14b8a6")
        ax.set_title("Permutation importance on the held-out test period")
        ax.set_xlabel("Increase in MAE when feature is shuffled")
        ax.grid(axis="x", alpha=0.2)
        fig.tight_layout()
        fig.savefig(out / "feature_importance.png", dpi=160)
        plt.close(fig)


def _write_markdown_report(summary: dict[str, object], destination: Path) -> None:
    metrics = summary["test_metrics"]
    lines = [
        "# AirAware Lab run report",
        "",
        f"Selected using validation MAE: **{summary['selected_model']}**",
        "",
        f"Dataset observations: {summary['dataset']['rows']:,}; supervised one-hour examples: {summary['supervised_rows']:,}.",
        f"Chronological split: {summary['split']['train_rows']:,} train, {summary['split']['validation_rows']:,} validation, {summary['split']['test_rows']:,} test.",
        "",
        "| Test model | MAE (mg/m³) | RMSE (mg/m³) | R² |",
        "|---|---:|---:|---:|",
    ]
    for name, scores in metrics.items():
        lines.append(
            f"| {name.replace('_', ' ').title()} | {scores['mae']:.4f} | {scores['rmse']:.4f} | {scores['r2']:.4f} |"
        )
    lines.extend([
        "",
        "## Interpretation",
        "",
        "The model was chosen using validation data; the test period was held out until final evaluation. "
        "Persistence uses the current reference-analyzer CO value and is a strong naive benchmark. "
        "Permutation importance describes predictive reliance and does not establish causation.",
        "",
        "This historical, single-site dataset is for learning and research. These scores are not a current pollution forecast and must not guide health or emergency decisions.",
        "",
    ])
    destination.write_text("\\n".join(lines), encoding="utf-8")


def run_experiment(artifacts: Path = DEFAULT_ARTIFACTS) -> dict[str, object]:
    artifacts.mkdir(parents=True, exist_ok=True)
    frame = load_air_quality()
    X, y, meta = make_supervised(frame)

    n_rows = len(X)
    train_end = int(n_rows * 0.70)
    validation_end = int(n_rows * 0.85)
    if train_end < 100 or validation_end - train_end < 50 or n_rows - validation_end < 50:
        raise ValueError("Not enough data for chronological train, validation, and test windows.")

    candidates = {
        "Ridge Regression": _pipeline(Ridge(alpha=10.0)),
        "Random Forest": _pipeline(RandomForestRegressor(
            n_estimators=300, min_samples_leaf=3, max_features=0.8,
            random_state=SEED, n_jobs=-1,
        )),
        "Histogram Gradient Boosting": _pipeline(HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.06, l2_regularization=1.0,
            random_state=SEED,
        )),
    }

    X_train, y_train = X.iloc[:train_end], y.iloc[:train_end]
    X_validation, y_validation = X.iloc[train_end:validation_end], y.iloc[train_end:validation_end]
    validation_scores = {}
    for name, model in candidates.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            model.fit(X_train, y_train)
        validation_scores[name] = _metrics(y_validation, model.predict(X_validation))

    selected_name = min(validation_scores, key=lambda name: validation_scores[name]["mae"])
    selected_model = candidates[selected_name]
    X_fit, y_fit = X.iloc[:validation_end], y.iloc[:validation_end]
    X_test, y_test = X.iloc[validation_end:], y.iloc[validation_end:]
    meta_test = meta.iloc[validation_end:].reset_index(drop=True)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        selected_model.fit(X_fit, y_fit)
    model_prediction = selected_model.predict(X_test)
    training_median = float(y_fit.median())
    persistence = meta_test["current_reference_co"].to_numpy(dtype=float)

    prediction_frame = pd.DataFrame({
        "input_time": meta_test["input_time"],
        "target_time": meta_test["target_time"],
        "actual": y_test.to_numpy(),
        "model_prediction": model_prediction,
        "persistence_prediction": persistence,
        "training_median_baseline": np.full(len(y_test), training_median),
    })
    prediction_frame.to_csv(artifacts / "test_predictions.csv", index=False)

    comparable = prediction_frame.dropna(subset=["persistence_prediction"])
    test_metrics = {
        "selected_model": _metrics(y_test, model_prediction),
        "persistence_baseline": _metrics(
            comparable["actual"], comparable["persistence_prediction"].to_numpy()
        ),
        "training_median_baseline": _metrics(
            y_test, np.full(len(y_test), training_median)
        ),
    }

    importance_result = permutation_importance(
        selected_model,
        X_test,
        y_test,
        n_repeats=8,
        random_state=SEED,
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
    )
    importance = pd.DataFrame({
        "feature": X.columns,
        "importance_mean": importance_result.importances_mean,
        "importance_std": importance_result.importances_std,
    }).sort_values("importance_mean", ascending=False)
    importance.to_csv(artifacts / "permutation_importance.csv", index=False)

    joblib.dump(selected_model, artifacts / "selected_model.joblib")
    _write_plot_files(prediction_frame, importance, artifacts)

    summary = {
        "project": "AirAware Lab",
        "target": "Next-hour CO(GT), mg/m³",
        "selected_model": selected_name,
        "dataset": dataset_summary(frame),
        "supervised_rows": n_rows,
        "split": {
            "train_rows": train_end,
            "validation_rows": validation_end - train_end,
            "test_rows": n_rows - validation_end,
            "method": "chronological 70% / 15% / 15%",
        },
        "validation_metrics": validation_scores,
        "test_metrics": test_metrics,
        "test_persistence_rows": int(len(comparable)),
        "interpretation_note": (
            "Permutation importance is descriptive, not causal. The dataset is historical and from one site."
        ),
    }
    (artifacts / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_markdown_report(summary, artifacts / "run_report.md")
    return summary


def main() -> None:
    summary = run_experiment()
    print(f"Selected model: {summary['selected_model']}")
    print("Held-out test metrics:")
    for name, scores in summary["test_metrics"].items():
        print(
            f"  {name}: MAE={scores['mae']:.4f}, RMSE={scores['rmse']:.4f}, R²={scores['r2']:.4f}"
        )
    print("Saved detailed results to artifacts/run_report.md")


if __name__ == "__main__":
    main()

from pathlib import Path
import json

import pandas as pd
import streamlit as st

ARTIFACTS = Path("artifacts")

st.set_page_config(page_title="AirAware Lab", page_icon="🌿", layout="wide")
st.title("🌿 AirAware Lab")
st.caption("One-hour-ahead CO forecasting research dashboard")

metrics_file = ARTIFACTS / "metrics.json"
predictions_file = ARTIFACTS / "test_predictions.csv"
importance_file = ARTIFACTS / "permutation_importance.csv"

if not all(path.exists() for path in (metrics_file, predictions_file, importance_file)):
    st.info("Run the experiment first: python -m airquality_lab")
    st.stop()

summary = json.loads(metrics_file.read_text(encoding="utf-8"))
predictions = pd.read_csv(predictions_file, parse_dates=["target_time", "input_time"])
importance = pd.read_csv(importance_file)

selected = summary["test_metrics"]["selected_model"]
baseline = summary["test_metrics"]["persistence_baseline"]
left, mid, right = st.columns(3)
left.metric("Selected model", summary["selected_model"])
mid.metric("Model test MAE", f"{selected['mae']:.3f} mg/m³")
right.metric("Persistence test MAE", f"{baseline['mae']:.3f} mg/m³")

st.subheader("Held-out test period")
st.caption("Showing up to the first 500 rows of the final chronological test window.")
chart_data = predictions.set_index("target_time")[[
    "actual", "model_prediction", "persistence_prediction"
]].head(500)
st.line_chart(chart_data.rename(columns={
    "actual": "Observed",
    "model_prediction": "Selected model",
    "persistence_prediction": "Persistence baseline",
}))

st.subheader("Test metrics")
metric_rows = []
for name, values in summary["test_metrics"].items():
    metric_rows.append({
        "Model": name.replace("_", " ").title(),
        "MAE (mg/m³)": values["mae"],
        "RMSE (mg/m³)": values["rmse"],
        "R²": values["r2"],
    })
st.dataframe(pd.DataFrame(metric_rows), hide_index=True, use_container_width=True)

st.subheader("Permutation importance")
st.caption("A feature's value is descriptive and is not evidence of a causal effect.")
st.bar_chart(importance.head(15).set_index("feature")["importance_mean"])

with st.expander("Dataset and evaluation notes"):
    st.write(
        f"UCI rows: {summary['dataset']['rows']:,}; "
        f"supervised examples: {summary['supervised_rows']:,}; "
        f"date range: {summary['dataset']['start']} to {summary['dataset']['end']}."
    )
    st.write(summary["interpretation_note"])
    st.warning(
        "Historical data from one Italian monitoring site. This dashboard is for learning only, "
        "not current air-quality guidance."
    )

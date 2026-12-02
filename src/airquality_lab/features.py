from __future__ import annotations

import numpy as np
import pandas as pd

from airquality_lab.data import TARGET_COLUMN, TIMESTAMP_COLUMN

SENSOR_AND_WEATHER_COLUMNS = [
    "PT08.S1(CO)",
    "PT08.S2(NMHC)",
    "PT08.S3(NOx)",
    "PT08.S4(NO2)",
    "PT08.S5(O3)",
    "T",
    "RH",
    "AH",
]


def make_supervised(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Predict next-hour CO using only measurements available at the current timestamp."""
    missing = [name for name in SENSOR_AND_WEATHER_COLUMNS + [TARGET_COLUMN] if name not in frame]
    if missing:
        raise ValueError(f"Required dataset columns are missing: {', '.join(missing)}")

    ordered = frame.sort_values(TIMESTAMP_COLUMN).reset_index(drop=True)
    observed = ordered[SENSOR_AND_WEATHER_COLUMNS].copy()
    target_now = ordered[TARGET_COLUMN].copy()
    timestamps = ordered[TIMESTAMP_COLUMN]

    features = observed.copy()
    by_time = observed.copy()
    by_time.index = pd.DatetimeIndex(timestamps)
    for column in SENSOR_AND_WEATHER_COLUMNS:
        for lag in (1, 3, 6):
            lag_times = pd.DatetimeIndex(timestamps) - pd.Timedelta(hours=lag)
            features[f"{column}__lag_{lag}h"] = by_time[column].reindex(lag_times).to_numpy()
        for window in (3, 6, 24):
            trailing = by_time[column].rolling(f"{window}h", min_periods=1).mean()
            features[f"{column}__mean_{window}h"] = trailing.to_numpy()

    target_time = timestamps.shift(-1)
    next_target = target_now.shift(-1)
    consecutive_hour = (target_time - timestamps) == pd.Timedelta(hours=1)

    next_hour = target_time.dt.hour
    next_weekday = target_time.dt.dayofweek
    features["target_hour_sin"] = np.sin(2 * np.pi * next_hour / 24)
    features["target_hour_cos"] = np.cos(2 * np.pi * next_hour / 24)
    features["target_weekday_sin"] = np.sin(2 * np.pi * next_weekday / 7)
    features["target_weekday_cos"] = np.cos(2 * np.pi * next_weekday / 7)

    valid = consecutive_hour & next_target.notna()
    X = features.loc[valid].replace([np.inf, -np.inf], np.nan).reset_index(drop=True)
    y = next_target.loc[valid].astype(float).reset_index(drop=True)
    meta = pd.DataFrame({
        "input_time": timestamps.loc[valid].reset_index(drop=True),
        "target_time": target_time.loc[valid].reset_index(drop=True),
        "current_reference_co": target_now.loc[valid].reset_index(drop=True),
    })
    if len(X) < 500:
        raise ValueError(f"Too few one-hour forecast rows remain after cleaning ({len(X)}).")
    return X, y, meta

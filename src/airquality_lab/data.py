from __future__ import annotations

from io import BytesIO
import os
from pathlib import Path
import urllib.request
import zipfile

import numpy as np
import pandas as pd

UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/360/air+quality.zip"
DEFAULT_ARCHIVE = Path("data/raw/air-quality-uci.zip")
TIMESTAMP_COLUMN = "timestamp"
TARGET_COLUMN = "CO(GT)"


def _download_archive(destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    local_override = os.environ.get("AIRQUALITY_DATA_ZIP")
    if local_override:
        source = Path(local_override).expanduser()
        if not source.is_file():
            raise FileNotFoundError("AIRQUALITY_DATA_ZIP does not point to a file.")
        return source

    if not destination.exists():
        request = urllib.request.Request(
            UCI_ZIP_URL,
            headers={"User-Agent": "AirAware-Lab/1.0 (educational research project)"},
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                destination.write_bytes(response.read())
        except Exception as exc:
            raise RuntimeError(
                "Could not download the UCI dataset. Check your connection or set "
                "AIRQUALITY_DATA_ZIP to a local copy of the UCI ZIP archive."
            ) from exc
    return destination


def load_air_quality(archive_path: Path = DEFAULT_ARCHIVE) -> pd.DataFrame:
    """Load the official UCI CSV and return sorted, cleaned hourly observations."""
    archive_path = _download_archive(archive_path)
    with zipfile.ZipFile(archive_path) as archive:
        candidates = [
            name for name in archive.namelist()
            if name.lower().endswith(".csv") and "airquality" in name.lower()
        ]
        if not candidates:
            candidates = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if not candidates:
            raise ValueError("The UCI archive did not contain a CSV file.")
        raw = archive.read(candidates[0])

    frame = pd.read_csv(BytesIO(raw), sep=";", decimal=",", encoding="latin1")
    frame.columns = [str(column).strip() for column in frame.columns]
    frame = frame.dropna(axis=1, how="all")
    if "Date" not in frame.columns or "Time" not in frame.columns:
        raise ValueError("Expected Date and Time columns in the UCI CSV.")
    if TARGET_COLUMN not in frame.columns:
        raise ValueError("Expected the CO(GT) reference-analyzer target column.")

    timestamp_text = frame["Date"].astype(str).str.strip() + " " + frame["Time"].astype(str).str.strip()
    frame[TIMESTAMP_COLUMN] = pd.to_datetime(
        timestamp_text,
        format="%d/%m/%Y %H.%M.%S",
        errors="coerce",
    )
    for column in frame.columns:
        if column not in {"Date", "Time", TIMESTAMP_COLUMN}:
            values = frame[column].astype(str).str.strip().str.replace(",", ".", regex=False)
            frame[column] = pd.to_numeric(values, errors="coerce")

    numeric_columns = frame.select_dtypes(include=[np.number]).columns
    frame.loc[:, numeric_columns] = frame.loc[:, numeric_columns].replace(-200, np.nan)
    frame = frame.dropna(subset=[TIMESTAMP_COLUMN])
    frame = frame.sort_values(TIMESTAMP_COLUMN).drop_duplicates(TIMESTAMP_COLUMN, keep="last")
    frame = frame.reset_index(drop=True)
    if len(frame) < 500:
        raise ValueError(f"Too few valid rows were loaded ({len(frame)}). Check the source file.")
    return frame


def dataset_summary(frame: pd.DataFrame) -> dict[str, object]:
    return {
        "rows": int(len(frame)),
        "columns": int(len(frame.columns)),
        "start": frame[TIMESTAMP_COLUMN].min().isoformat(),
        "end": frame[TIMESTAMP_COLUMN].max().isoformat(),
        "missing_target_rows": int(frame[TARGET_COLUMN].isna().sum()),
    }

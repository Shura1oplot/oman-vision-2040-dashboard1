"""Load Vision 2040 indicator metadata and yearly timeseries from CSV."""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

INDICATOR_COLUMNS = [
    "indicator_id",
    "pillar",
    "priority",
    "indicator_name",
    "unit",
    "direction",
    "target_type",
    "target_2030",
    "target_2040",
    "target_2030_max",
    "target_2040_max",
    "baseline_year",
    "baseline_value",
    "source_notes",
]

TIMESERIES_COLUMNS = [
    "indicator_id",
    "year",
    "value",
    "source",
    "is_estimated",
]


def load_indicators(path: Path | None = None) -> pd.DataFrame:
    csv_path = path or DATA_DIR / "vision2040_indicators.csv"
    df = pd.read_csv(csv_path)

    missing = [c for c in INDICATOR_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"vision2040_indicators.csv missing columns: {missing}")

    if df["indicator_id"].isna().any():
        raise ValueError("vision2040_indicators.csv has rows with empty indicator_id")

    if df["indicator_id"].duplicated().any():
        dupes = df.loc[df["indicator_id"].duplicated(), "indicator_id"].tolist()
        raise ValueError(f"Duplicate indicator_id rows in metadata: {dupes}")

    numeric_cols = [
        "target_2030",
        "target_2040",
        "target_2030_max",
        "target_2040_max",
        "baseline_year",
        "baseline_value",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    required_numeric = ["target_2030", "target_2040", "baseline_year", "baseline_value"]
    for col in required_numeric:
        if df[col].isna().any():
            bad = df.loc[df[col].isna(), "indicator_id"].tolist()
            raise ValueError(f"Column {col} has non-numeric or missing values for: {bad}")

    df["baseline_year"] = df["baseline_year"].astype(int)
    return df


def load_timeseries(path: Path | None = None) -> pd.DataFrame:
    csv_path = path or DATA_DIR / "vision2040_timeseries.csv"
    df = pd.read_csv(csv_path)

    missing = [c for c in TIMESERIES_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"vision2040_timeseries.csv missing columns: {missing}")

    df = df.dropna(how="all")

    if df["indicator_id"].isna().any() or df["year"].isna().any():
        raise ValueError("vision2040_timeseries.csv has rows missing indicator_id or year")

    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")

    if df["year"].isna().any():
        raise ValueError("vision2040_timeseries.csv has non-numeric year values")
    if df["value"].isna().any():
        bad = df.loc[df["value"].isna(), ["indicator_id", "year"]].to_dict("records")
        raise ValueError(f"vision2040_timeseries.csv has non-numeric value rows: {bad}")

    df["year"] = df["year"].astype(int)
    df["is_estimated"] = df["is_estimated"].astype(str).str.upper().eq("TRUE")

    df = df.sort_values(["indicator_id", "year"]).reset_index(drop=True)
    return df

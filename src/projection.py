"""Trend computation, forward projection, and target-status classification."""

from __future__ import annotations

import pandas as pd

ON_TRACK = "on_track"
AT_RISK = "at_risk"
OFF_TRACK = "off_track"


def compute_trend(series: pd.DataFrame, indicator_meta: pd.Series) -> dict:
    if series.empty:
        raise ValueError(f"No timeseries data for indicator {indicator_meta['indicator_id']}")

    s = series.sort_values("year")
    first_row = s.iloc[0]
    last_row = s.iloc[-1]
    first_year = int(first_row["year"])
    last_year = int(last_row["year"])
    first_value = float(first_row["value"])
    last_value = float(last_row["value"])

    if first_year == last_year:
        return {
            "method": "linear",
            "rate": 0.0,
            "first_year": first_year,
            "first_value": first_value,
            "last_year": last_year,
            "last_value": last_value,
        }

    values = s["value"].astype(float)
    use_cagr = (values > 0).all() and values.min() >= 5

    span = last_year - first_year
    if use_cagr:
        rate = (last_value / first_value) ** (1.0 / span) - 1.0
        method = "cagr"
    else:
        rate = (last_value - first_value) / span
        method = "linear"

    return {
        "method": method,
        "rate": float(rate),
        "first_year": first_year,
        "first_value": first_value,
        "last_year": last_year,
        "last_value": last_value,
    }


def project(trend: dict, effort_multiplier: float, horizon_year: int) -> pd.DataFrame:
    start_year = trend["last_year"] + 1
    if horizon_year < start_year:
        return pd.DataFrame({"year": [], "value": []})

    years = list(range(start_year, horizon_year + 1))
    last_value = trend["last_value"]
    last_year = trend["last_year"]
    rate = trend["rate"] * effort_multiplier

    if trend["method"] == "cagr":
        values = [last_value * ((1.0 + rate) ** (y - last_year)) for y in years]
    else:
        values = [last_value + (y - last_year) * rate for y in years]

    return pd.DataFrame({"year": years, "value": values})


def project_value_at(trend: dict, effort_multiplier: float, target_year: int) -> float:
    if target_year <= trend["last_year"]:
        return trend["last_value"]
    rate = trend["rate"] * effort_multiplier
    delta = target_year - trend["last_year"]
    if trend["method"] == "cagr":
        return float(trend["last_value"] * ((1.0 + rate) ** delta))
    return float(trend["last_value"] + delta * rate)


def _target_for_year(indicator_meta: pd.Series, target_year: int) -> tuple[float, float | None]:
    if target_year <= 2030:
        primary = float(indicator_meta["target_2030"])
        upper = indicator_meta.get("target_2030_max")
    else:
        primary = float(indicator_meta["target_2040"])
        upper = indicator_meta.get("target_2040_max")
    upper_val = float(upper) if pd.notna(upper) else None
    return primary, upper_val


def classify_status(
    projected_value: float, indicator_meta: pd.Series, target_year: int
) -> str:
    target_type = str(indicator_meta["target_type"])
    direction = str(indicator_meta["direction"])
    target, target_max = _target_for_year(indicator_meta, target_year)

    if target_type == "floor":
        if projected_value >= target:
            return ON_TRACK
        cushion = abs(target) * 0.15 if target != 0 else 0.5
        if projected_value >= target - cushion:
            return AT_RISK
        return OFF_TRACK

    if target_type == "ceiling":
        if projected_value <= target:
            return ON_TRACK
        if projected_value <= target * 1.10:
            return AT_RISK
        return OFF_TRACK

    if target_type == "band":
        lower = target
        upper = target_max if target_max is not None else target
        if lower <= projected_value <= upper:
            return ON_TRACK
        if (lower - 1.0) <= projected_value <= (upper + 1.0):
            return AT_RISK
        return OFF_TRACK

    if direction == "higher_better":
        if projected_value >= target:
            return ON_TRACK
        if projected_value >= 0.85 * target:
            return AT_RISK
        return OFF_TRACK

    if direction == "lower_better":
        if projected_value <= target:
            return ON_TRACK
        if projected_value <= 1.15 * target:
            return AT_RISK
        return OFF_TRACK

    return OFF_TRACK


def progress_pct(projected_value: float, indicator_meta: pd.Series) -> float:
    baseline = float(indicator_meta["baseline_value"])
    target_2040 = float(indicator_meta["target_2040"])
    denom = target_2040 - baseline
    if denom == 0:
        return 100.0 if projected_value == target_2040 else 0.0
    pct = (projected_value - baseline) / denom * 100.0
    return float(max(0.0, min(150.0, pct)))

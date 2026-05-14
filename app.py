"""Oman Vision 2040 Progress Cockpit — Streamlit dashboard entrypoint."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.data_loader import load_indicators, load_timeseries
from src.plots import (
    COLOR_ACTUAL,
    COLOR_PROJECTION,
    COLOR_TARGET,
    STATUS_COLORS,
    progress_bars,
    trajectory_chart,
)
from src.projection import (
    classify_status,
    compute_trend,
    progress_pct,
    project,
    project_value_at,
)

DEFAULT_INDICATORS = [
    "real_gdp_growth",
    "non_oil_share_gdp",
    "fdi_net_inflow_gdp",
    "omanis_share_pvt_jobs",
]

STATUS_LABEL = {
    "on_track": "On track",
    "at_risk": "At risk",
    "off_track": "Off track",
}

st.set_page_config(
    page_title="Oman Vision 2040 Progress Cockpit",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def cached_indicators() -> pd.DataFrame:
    return load_indicators()


@st.cache_data
def cached_timeseries() -> pd.DataFrame:
    return load_timeseries()


def required_multiplier(
    trend: dict, indicator_meta: pd.Series, target_year: int = 2040
) -> float | None:
    target_type = str(indicator_meta["target_type"])
    if target_type == "band":
        lower = float(indicator_meta["target_2040"])
        upper_raw = indicator_meta.get("target_2040_max")
        upper = float(upper_raw) if pd.notna(upper_raw) else lower
        target = (lower + upper) / 2.0
    else:
        target = float(indicator_meta["target_2040"])

    last_value = trend["last_value"]
    last_year = trend["last_year"]
    span = target_year - last_year
    if span <= 0:
        return None
    rate = trend["rate"]
    if rate == 0:
        return None

    if trend["method"] == "cagr":
        if last_value <= 0 or target <= 0:
            return None
        implied = (target / last_value) ** (1.0 / span) - 1.0
        mult = implied / rate
    else:
        implied = (target - last_value) / span
        mult = implied / rate

    return float(max(0.0, min(3.0, mult)))


def vision_aligned_multiplier(
    selected_ids: list[str],
    indicators: pd.DataFrame,
    timeseries: pd.DataFrame,
) -> float:
    mults: list[float] = []
    for ind_id in selected_ids:
        meta_rows = indicators.loc[indicators["indicator_id"] == ind_id]
        if meta_rows.empty:
            continue
        meta = meta_rows.iloc[0]
        series = timeseries.loc[timeseries["indicator_id"] == ind_id]
        if series.empty:
            continue
        trend = compute_trend(series, meta)
        m = required_multiplier(trend, meta)
        if m is not None:
            mults.append(m)
    if not mults:
        return 1.0
    mults.sort()
    return float(mults[len(mults) // 2])


def render_kpi_card(
    meta: pd.Series,
    latest_actual_year: int,
    latest_actual_value: float,
    projected_value: float,
    horizon_year: int,
    status: str,
) -> None:
    unit = meta["unit"]
    target_2030 = float(meta["target_2030"])
    target_2040 = float(meta["target_2040"])

    if str(meta["target_type"]) == "ceiling" or str(meta["direction"]) == "lower_better":
        gap_2030 = target_2030 - projected_value
        gap_2040 = target_2040 - projected_value
    else:
        gap_2030 = projected_value - target_2030
        gap_2040 = projected_value - target_2040

    badge_color = STATUS_COLORS.get(status, "#999999")
    badge_text = STATUS_LABEL.get(status, status)

    fmt = "{:.2f}" if unit != "OMR" else "{:,.0f}"
    latest_str = fmt.format(latest_actual_value)
    projected_str = fmt.format(projected_value)
    gap_2030_str = ("{:+.2f}" if unit != "OMR" else "{:+,.0f}").format(gap_2030)
    gap_2040_str = ("{:+.2f}" if unit != "OMR" else "{:+,.0f}").format(gap_2040)

    st.markdown(
        f"""
        <div style="border:1px solid #E0E0E0; border-radius:8px; padding:12px 14px; background:white; height:100%;">
          <div style="font-size:13px; color:#555; font-weight:600; min-height:34px; line-height:1.25;">{meta['indicator_name']}</div>
          <div style="display:flex; justify-content:space-between; align-items:baseline; margin-top:6px;">
            <span style="font-size:11px; color:#888;">Latest {latest_actual_year}</span>
            <span style="font-size:18px; color:#264653; font-weight:700;">{latest_str}</span>
          </div>
          <div style="display:flex; justify-content:space-between; align-items:baseline; margin-top:2px;">
            <span style="font-size:11px; color:#888;">Projected {horizon_year}</span>
            <span style="font-size:18px; color:#2A9D8F; font-weight:700;">{projected_str}</span>
          </div>
          <div style="display:flex; justify-content:space-between; font-size:11px; color:#555; margin-top:6px;">
            <span>Gap to 2030</span><span>{gap_2030_str} {unit}</span>
          </div>
          <div style="display:flex; justify-content:space-between; font-size:11px; color:#555;">
            <span>Gap to 2040</span><span>{gap_2040_str} {unit}</span>
          </div>
          <div style="margin-top:8px;">
            <span style="background:{badge_color}; color:white; padding:2px 8px; border-radius:10px; font-size:11px; font-weight:600;">{badge_text}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    indicators = cached_indicators()
    timeseries = cached_timeseries()

    st.title("Oman Vision 2040 Progress Cockpit")
    st.caption(
        "Trajectory and target progress across Vision 2040 indicators. "
        "Move the effort multiplier to scale the post-2024 trend; status badges update live."
    )

    if "effort_multiplier" not in st.session_state:
        st.session_state["effort_multiplier"] = 1.0
    if "horizon_year" not in st.session_state:
        st.session_state["horizon_year"] = 2030

    with st.sidebar:
        st.header("Controls")

        pillars = ["All"] + sorted(indicators["pillar"].unique().tolist())
        pillar_choice = st.selectbox("Pillar", pillars, index=0)

        if pillar_choice == "All":
            priority_pool = indicators
        else:
            priority_pool = indicators.loc[indicators["pillar"] == pillar_choice]
        priority_options = sorted(priority_pool["priority"].unique().tolist())
        priority_choice = st.multiselect(
            "Priority",
            options=priority_options,
            default=priority_options,
        )

        if not priority_choice:
            priority_choice = priority_options
        indicator_pool = priority_pool.loc[priority_pool["priority"].isin(priority_choice)]

        ind_options = indicator_pool["indicator_id"].tolist()
        ind_labels = dict(
            zip(indicator_pool["indicator_id"], indicator_pool["indicator_name"])
        )
        default_ind = [i for i in DEFAULT_INDICATORS if i in ind_options]
        if not default_ind and ind_options:
            default_ind = ind_options[: min(4, len(ind_options))]

        selected_ids = st.multiselect(
            "Indicators",
            options=ind_options,
            default=default_ind,
            format_func=lambda x: ind_labels.get(x, x),
        )

        st.slider(
            "Effort multiplier",
            min_value=0.0,
            max_value=3.0,
            step=0.1,
            key="effort_multiplier",
            help="Scales the post-2024 trend. 1.0 = continue current pace.",
        )
        st.slider(
            "Projection horizon",
            min_value=2025,
            max_value=2040,
            step=1,
            key="horizon_year",
        )

        st.markdown("**Scenario presets**")
        c1, c2, c3 = st.columns(3)
        if c1.button("Status Quo", use_container_width=True):
            st.session_state["effort_multiplier"] = 1.0
            st.rerun()
        if c2.button("Accelerated", use_container_width=True):
            st.session_state["effort_multiplier"] = 1.5
            st.rerun()
        if c3.button("Vision-Aligned", use_container_width=True):
            if selected_ids:
                m = vision_aligned_multiplier(selected_ids, indicators, timeseries)
                st.session_state["effort_multiplier"] = round(m * 10) / 10
            st.rerun()

        st.markdown("---")
        st.markdown(
            f"<span style='color:{COLOR_ACTUAL};'>■</span> Actuals &nbsp; "
            f"<span style='color:{COLOR_PROJECTION};'>■</span> Projection &nbsp; "
            f"<span style='color:{COLOR_TARGET};'>■</span> Targets",
            unsafe_allow_html=True,
        )

    if not selected_ids:
        st.info("Select at least one indicator from the sidebar to view the cockpit.")
        return

    effort = float(st.session_state["effort_multiplier"])
    horizon = int(st.session_state["horizon_year"])

    kpi_rows: list[dict] = []
    progress_rows: list[dict] = []
    cards: list[dict] = []

    for ind_id in selected_ids:
        meta = indicators.loc[indicators["indicator_id"] == ind_id].iloc[0]
        series = timeseries.loc[timeseries["indicator_id"] == ind_id].copy()
        if series.empty:
            continue
        trend = compute_trend(series, meta)
        proj_df = project(trend, effort, horizon)
        projected_at_horizon = project_value_at(trend, effort, horizon)
        projected_at_2040 = project_value_at(trend, effort, 2040)
        status_at_horizon = classify_status(projected_at_horizon, meta, horizon)
        status_at_2040 = classify_status(projected_at_2040, meta, 2040)
        prog = progress_pct(projected_at_2040, meta)

        kpi_rows.append(
            {
                "ind_id": ind_id,
                "meta": meta,
                "series": series,
                "projection": proj_df,
                "latest_year": int(series.iloc[-1]["year"]),
                "latest_value": float(series.iloc[-1]["value"]),
                "projected_value": projected_at_horizon,
                "status": status_at_horizon,
            }
        )
        cards.append(
            {
                "meta": meta,
                "latest_year": int(series.iloc[-1]["year"]),
                "latest_value": float(series.iloc[-1]["value"]),
                "projected_value": projected_at_horizon,
                "status": status_at_horizon,
            }
        )
        progress_rows.append(
            {
                "indicator_name": meta["indicator_name"],
                "progress_pct": prog,
                "status": status_at_2040,
            }
        )

    if not kpi_rows:
        st.warning("Selected indicators have no timeseries data.")
        return

    st.subheader(f"Headline KPIs at {horizon} (effort multiplier {effort:.1f}×)")
    columns_per_row = 4
    for i in range(0, len(cards), columns_per_row):
        cols = st.columns(columns_per_row)
        chunk = cards[i : i + columns_per_row]
        for col, card in zip(cols, chunk):
            with col:
                render_kpi_card(
                    card["meta"],
                    card["latest_year"],
                    card["latest_value"],
                    card["projected_value"],
                    horizon,
                    card["status"],
                )

    st.markdown("")
    st.subheader("Trajectories")
    if len(kpi_rows) == 1:
        row = kpi_rows[0]
        st.plotly_chart(
            trajectory_chart(row["series"], row["projection"], row["meta"]),
            use_container_width=True,
        )
    else:
        for i in range(0, len(kpi_rows), 2):
            chart_cols = st.columns(2)
            for col, row in zip(chart_cols, kpi_rows[i : i + 2]):
                with col:
                    st.plotly_chart(
                        trajectory_chart(row["series"], row["projection"], row["meta"]),
                        use_container_width=True,
                    )

    st.markdown("")
    st.subheader("Progress to 2040 target")
    progress_df = pd.DataFrame(progress_rows)
    st.plotly_chart(progress_bars(progress_df), use_container_width=True)

    with st.expander("Source reports and data caveats"):
        st.markdown(
            """
            **Source reports**
            - Oman Vision 2040 Annual Report 2022-2023
            - Oman Vision 2040 Annual Report 2023-2024 (issued September 2024)
            - Oman Vision 2040 Annual Report 2024-2025 (issued October 2025)

            **Caveats**
            - Where the 2024-2025 report revises baselines or methodology, the newer figure is used.
            - A small number of mid-series values are linearly interpolated where reports skipped a year;
              these are flagged with `is_estimated = TRUE` in `vision2040_timeseries.csv`.
            - Real GDP growth is constant prices throughout.
            - Youth Development Index has only two readings (2020 and 2023) since the index is published every 3-4 years.
            """
        )


if __name__ == "__main__":
    main()

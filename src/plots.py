"""Plotly figure builders for trajectory and progress charts."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

COLOR_ACTUAL = "#264653"
COLOR_PROJECTION = "#2A9D8F"
COLOR_TARGET = "#E9C46A"
COLOR_OFF_TRACK = "#E76F51"

STATUS_COLORS = {
    "on_track": "#2A9D8F",
    "at_risk": "#E9C46A",
    "off_track": "#E76F51",
}

X_AXIS_MIN = 2020
X_AXIS_MAX = 2040


def _y_range(values: list[float]) -> tuple[float, float]:
    finite = [v for v in values if v is not None and pd.notna(v)]
    if not finite:
        return (0.0, 1.0)
    lo, hi = min(finite), max(finite)
    span = hi - lo
    if span == 0:
        pad = abs(hi) * 0.1 if hi != 0 else 1.0
    else:
        pad = span * 0.1
    return (lo - pad, hi + pad)


def trajectory_chart(
    actuals: pd.DataFrame,
    projection: pd.DataFrame,
    indicator_meta: pd.Series,
) -> go.Figure:
    fig = go.Figure()

    name = indicator_meta["indicator_name"]
    unit = indicator_meta["unit"]
    target_type = str(indicator_meta["target_type"])
    target_2030 = float(indicator_meta["target_2030"])
    target_2040 = float(indicator_meta["target_2040"])
    target_2030_max = indicator_meta.get("target_2030_max")
    target_2040_max = indicator_meta.get("target_2040_max")

    if not actuals.empty:
        fig.add_trace(
            go.Scatter(
                x=actuals["year"],
                y=actuals["value"],
                mode="lines+markers",
                line=dict(color=COLOR_ACTUAL, width=3),
                marker=dict(size=8, color=COLOR_ACTUAL),
                name="Actual",
                hovertemplate=f"%{{x}}<br>%{{y:.2f}} {unit}<extra></extra>",
            )
        )

    if not projection.empty and not actuals.empty:
        last_actual = actuals.iloc[-1]
        proj_x = [int(last_actual["year"])] + projection["year"].tolist()
        proj_y = [float(last_actual["value"])] + projection["value"].tolist()
        fig.add_trace(
            go.Scatter(
                x=proj_x,
                y=proj_y,
                mode="lines+markers",
                line=dict(color=COLOR_PROJECTION, width=3, dash="dash"),
                marker=dict(size=6, color=COLOR_PROJECTION),
                name="Projection",
                hovertemplate=f"%{{x}}<br>%{{y:.2f}} {unit}<extra></extra>",
            )
        )

    if target_type == "band":
        upper_2030 = float(target_2030_max) if pd.notna(target_2030_max) else target_2030
        upper_2040 = float(target_2040_max) if pd.notna(target_2040_max) else target_2040
        fig.add_trace(
            go.Scatter(
                x=[2030, 2030, 2040, 2040],
                y=[target_2030, upper_2030, upper_2040, target_2040],
                fill="toself",
                fillcolor="rgba(233, 196, 106, 0.18)",
                line=dict(color="rgba(0,0,0,0)"),
                name="Target band",
                hoverinfo="skip",
                showlegend=True,
            )
        )

    for year, value, label in [
        (2030, target_2030, f"2030 target: {target_2030:g}"),
        (2040, target_2040, f"2040 target: {target_2040:g}"),
    ]:
        fig.add_shape(
            type="line",
            x0=X_AXIS_MIN,
            x1=X_AXIS_MAX,
            y0=value,
            y1=value,
            line=dict(color=COLOR_TARGET, width=2, dash="dot"),
            xref="x",
            yref="y",
        )
        fig.add_annotation(
            x=X_AXIS_MAX,
            y=value,
            xanchor="right",
            yanchor="bottom",
            text=label,
            showarrow=False,
            font=dict(color=COLOR_TARGET, size=11),
        )

    all_values = (
        list(actuals["value"]) if not actuals.empty else []
    ) + (
        list(projection["value"]) if not projection.empty else []
    ) + [target_2030, target_2040]
    if pd.notna(target_2030_max):
        all_values.append(float(target_2030_max))
    if pd.notna(target_2040_max):
        all_values.append(float(target_2040_max))
    y_lo, y_hi = _y_range(all_values)

    fig.update_layout(
        title=dict(text=name, font=dict(size=14)),
        xaxis=dict(range=[X_AXIS_MIN, X_AXIS_MAX], dtick=2, title="Year"),
        yaxis=dict(range=[y_lo, y_hi], title=unit),
        margin=dict(l=50, r=20, t=50, b=40),
        height=360,
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, x=0),
        plot_bgcolor="white",
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=True, gridcolor="#EFEFEF")
    fig.update_yaxes(showgrid=True, gridcolor="#EFEFEF", zeroline=True, zerolinecolor="#CCCCCC")
    return fig


def progress_bars(progress_df: pd.DataFrame) -> go.Figure:
    if progress_df.empty:
        fig = go.Figure()
        fig.update_layout(height=200, title="Progress to 2040 target")
        return fig

    df = progress_df.copy().sort_values("progress_pct")
    colors = [STATUS_COLORS.get(s, "#999999") for s in df["status"]]
    labels = [f"{p:.0f}%" for p in df["progress_pct"]]

    fig = go.Figure(
        go.Bar(
            x=df["progress_pct"],
            y=df["indicator_name"],
            orientation="h",
            marker=dict(color=colors),
            text=labels,
            textposition="outside",
            hovertemplate="%{y}<br>Progress: %{x:.1f}%<extra></extra>",
        )
    )

    fig.add_shape(
        type="line",
        x0=100,
        x1=100,
        y0=-0.5,
        y1=len(df) - 0.5,
        line=dict(color="#264653", width=2, dash="dash"),
        xref="x",
        yref="y",
    )
    fig.add_annotation(
        x=100,
        y=len(df) - 0.5,
        text="2040 target",
        showarrow=False,
        font=dict(color="#264653", size=11),
        yanchor="bottom",
        xanchor="left",
    )

    fig.update_layout(
        title="Progress from baseline to 2040 target (%)",
        xaxis=dict(range=[0, 155], title="Percent of journey", ticksuffix="%"),
        yaxis=dict(title=""),
        margin=dict(l=40, r=40, t=60, b=40),
        height=max(220, 45 * len(df) + 120),
        plot_bgcolor="white",
        showlegend=False,
    )
    fig.update_xaxes(showgrid=True, gridcolor="#EFEFEF")
    return fig

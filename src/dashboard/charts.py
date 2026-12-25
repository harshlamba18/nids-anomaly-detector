"""Plotly views for the hybrid intrusion detection dashboard."""

from html import escape
from math import log10
from textwrap import wrap
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

SEVERITY_ORDER: tuple[str, ...] = ("CRITICAL", "HIGH", "LOW", "BENIGN")
SEVERITY_COLORS = {
    "CRITICAL": "#ff647e",
    "HIGH": "#ffad56",
    "LOW": "#64b5ff",
    "BENIGN": "#36d5ae",
}
TEXT = "#f1f5fc"
MUTED = "#a6b4cb"
GRID = "rgba(152,174,208,0.13)"
CLEAR = "rgba(0,0,0,0)"
FONT = 'Inter, "Segoe UI", Arial, sans-serif'


def _apply_soc_layout(fig: go.Figure, title: str, height: int = 300) -> go.Figure:
    # Keep a title for standalone figures. The app renders it in the panel header.
    fig.update_layout(
        template="plotly_dark",
        autosize=True,
        height=height,
        title={"text": title, "x": 0, "xanchor": "left", "font": {"size": 15, "color": TEXT}},
        margin={"l": 6, "r": 12, "t": 46, "b": 8},
        paper_bgcolor=CLEAR,
        plot_bgcolor=CLEAR,
        font={"family": FONT, "color": MUTED, "size": 12},
        hoverlabel={
            "bgcolor": "#202c43",
            "bordercolor": "#536580",
            "align": "left",
            "font": {"family": FONT, "color": TEXT, "size": 12},
        },
        legend={
            "orientation": "h",
            "x": 0.5,
            "xanchor": "center",
            "y": -0.24,
            "yanchor": "top",
            "bgcolor": CLEAR,
            "font": {"size": 11, "color": "#c6d1e2"},
            "itemsizing": "trace",
            "tracegroupgap": 0,
        },
        modebar={"bgcolor": "rgba(18,27,42,0.94)", "color": MUTED, "activecolor": "#89afff"},
        bargap=0.32,
    )
    axis = {
        "automargin": True,
        "gridcolor": GRID,
        "zeroline": False,
        "showline": False,
        "ticks": "",
        "tickfont": {"color": MUTED, "size": 11},
        "title_font": {"color": MUTED, "size": 12},
        "title_standoff": 10,
        "nticks": 6,
    }
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    # The corner radius is cosmetic and optional for older Plotly versions.
    if hasattr(fig.layout, "barcornerradius"):
        fig.update_layout(barcornerradius=5)
    return fig


def build_tier_bar_chart(tier_counts: dict[str, int]) -> go.Figure:
    counts = [int(tier_counts.get(tier, 0)) for tier in SEVERITY_ORDER]
    colors = [SEVERITY_COLORS[tier] for tier in SEVERITY_ORDER]
    nonzero = [c for c in counts if c > 0]
    use_log = len(nonzero) >= 2 and (max(nonzero) / max(min(nonzero), 1)) > 25
    total = sum(counts)
    fig = go.Figure(
        go.Bar(
            x=list(SEVERITY_ORDER),
            y=counts,
            marker_color=colors,
            width=0.55,
            customdata=[100 * c / total if total else 0 for c in counts],
            text=[f"<b>{c:,}</b>" if c else "" for c in counts],
            textfont={"color": TEXT, "size": 13},
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{x}</b><br>%{y:,} flows · %{customdata:.2f}%<extra></extra>",
        )
    )
    _apply_soc_layout(fig, "Severity distribution", height=292)
    fig.update_xaxes(
        showgrid=False,
        type="category",
        tickfont_size=11,
        tickmode="array",
        tickvals=list(SEVERITY_ORDER),
        ticktext=[t.title() for t in SEVERITY_ORDER],
        tickangle=0,
    )
    # Show just the major ticks even when one tier dominates by several orders.
    if use_log:
        fig.update_yaxes(
            type="log",
            range=[-0.30, log10(max(counts)) + 0.56],
            tick0=0,
            dtick=1,
            tickformat=",.0f",
            showexponent="none",
        )
    else:
        top = max(1, max(counts))
        fig.update_yaxes(
            type="linear", range=[0, top * 1.18], tickformat=",.0f", dtick=1 if top <= 5 else None
        )
    for tier, count in zip(SEVERITY_ORDER, counts):
        if count == 0:
            # Zero has no coordinate on a log axis. Place the label at the baseline.
            fig.add_annotation(
                x=tier,
                y=0.02,
                yref="paper",
                yanchor="bottom",
                text="0",
                showarrow=False,
                font={"color": MUTED, "size": 12},
            )
    return fig


def build_dual_brain_scatter(
    scored_df: pd.DataFrame,
    tau_b1: float,
    tau_b2_strict: float,
    tau_b2_watch: float,
    max_points: int = 3500,
) -> go.Figure:
    rng = np.random.default_rng(42)
    sampled_parts: list[pd.DataFrame] = []
    budgets = {"CRITICAL": 1200, "HIGH": 800, "LOW": 600, "BENIGN": 900}

    for tier in SEVERITY_ORDER:
        sub = scored_df[scored_df["severity"] == tier]
        if len(sub) == 0:
            continue
        cap = min(budgets[tier], max_points)
        if len(sub) > cap:
            chosen = rng.choice(sub.index.to_numpy(), size=cap, replace=False)
            sub = sub.loc[chosen]
        sampled_parts.append(sub)

    plot_df = pd.concat(sampled_parts, ignore_index=False) if sampled_parts else scored_df.iloc[:0]
    fig = go.Figure()

    for tier in ("BENIGN", "LOW", "HIGH", "CRITICAL"):
        sub = plot_df[plot_df["severity"] == tier]
        if len(sub) == 0:
            continue
        fig.add_trace(
            go.Scattergl(
                x=sub["brain1_attack_score"],
                y=sub["brain2_distance"],
                mode="markers",
                name=tier.title(),
                marker={
                    "color": SEVERITY_COLORS[tier],
                    "size": 5 if tier == "BENIGN" else 6.5,
                    "opacity": 0.48 if tier == "BENIGN" else 0.86,
                },
                customdata=np.stack(
                    [sub["row_index"].to_numpy(), sub["verdict"].astype(str).to_numpy()],
                    axis=-1,
                ),
                hovertemplate=(
                    "<b>Flow #%{customdata[0]}</b> · %{customdata[1]}<br>"
                    "Brain 1 · 1 − P(benign): %{x:.6f}<br>"
                    "Brain 2 · Euclidean distance: %{y:.3f}<extra></extra>"
                ),
            )
        )

    # Threshold values live in the panel key so labels never cover the markers.
    fig.add_vline(x=tau_b1, line_dash="dash", line_width=1.4, line_color=SEVERITY_COLORS["CRITICAL"])
    fig.add_hline(y=tau_b2_strict, line_dash="dash", line_width=1.4, line_color=SEVERITY_COLORS["HIGH"])
    fig.add_hline(y=tau_b2_watch, line_dash="dot", line_width=1.6, line_color=SEVERITY_COLORS["LOW"])

    _apply_soc_layout(fig, "Dual-brain decision space", height=292)
    fig.update_layout(legend={"traceorder": "reversed", "y": -0.26}, showlegend=True)
    fig.update_xaxes(title_text="Brain 1 · Attack score", range=[-0.03, 1.04], dtick=0.2)
    y_cap = (
        max(float(plot_df["brain2_distance"].quantile(0.995)) * 1.15, tau_b2_strict * 1.5)
        if len(plot_df) > 0
        else 15.0
    )
    fig.update_yaxes(title_text="Brain 2 · Distance", range=[0.0, min(y_cap, 45.0)])
    return fig


def _feature_axis(fig: go.Figure, features: list[str], limit: int = 16) -> None:
    # Keep the full feature in the data and hover, even in a narrow chart.
    short = [
        "<br>".join(escape(line) for line in wrap(f, limit, max_lines=2, placeholder="…")) for f in features
    ]
    fig.update_yaxes(
        type="category",
        tickmode="array",
        tickvals=features,
        ticktext=short,
        showgrid=False,
        tickangle=0,
        tickfont_size=11,
    )


def build_explanation_chart(card: dict[str, Any]) -> go.Figure:
    severity = str(card["severity"])
    explanation = card["explanation"]
    reasons: list[dict[str, Any]] = list(explanation.get("top_reasons", []))
    fig = go.Figure()
    if not reasons:
        _apply_soc_layout(fig, "Alert attribution", height=205)
        text = (
            "<b>Both checks passed</b><br>No attack attribution required."
            if severity == "BENIGN"
            else "No attribution available."
        )
        fig.add_annotation(
            text=text,
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
            font={"size": 14, "color": MUTED},
        )
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
        return fig

    ordered = list(reversed(reasons))
    features = [str(r["feature"]) for r in ordered]
    raws = [float(r["raw_value"]) for r in ordered]
    directions = None
    if severity == "CRITICAL":
        title = "TreeSHAP attribution"
        values = [float(r["shap_log_odds"]) for r in ordered]
        positive = [v >= 0.0 for v in values]
        labels = [f"{v:+.3f}" for v in values]
        customdata = raws
        hover = "<b>%{y}</b><br>SHAP log-odds: %{x:+.4f}<br>Raw value: %{customdata:.4f}<extra></extra>"
        axis = "SHAP log-odds"
    else:
        title = "Centroid distance attribution"
        values = [float(r["pct_of_distance_sq"]) for r in ordered]
        z_devs = [float(r["z_deviation"]) for r in ordered]
        directions = [str(r["direction"]) for r in ordered]
        positive = [d == "HIGH" for d in directions]
        labels = [f"{p:.1f}%" for p in values]
        customdata = np.stack([z_devs, raws], axis=-1)
        hover = (
            "<b>%{y}</b><br>Share of d²: %{x:.2f}%<br>"
            "Z-deviation: %{customdata[0]:+.3f} · %{hovertext}"
            "<br>Raw value: %{customdata[1]:.4f}<extra></extra>"
        )
        axis = "Share of d² (%)"

    colors = [SEVERITY_COLORS["CRITICAL" if p else "LOW"] for p in positive]
    fig.add_trace(
        go.Bar(
            x=values,
            y=features,
            orientation="h",
            marker_color=colors,
            text=labels,
            textfont={"size": 11, "color": TEXT},
            textposition="outside",
            cliponaxis=False,
            customdata=customdata,
            hovertemplate=hover,
            hovertext=directions,
        )
    )
    _apply_soc_layout(fig, title, height=max(280, 36 * len(features) + 84))
    _feature_axis(fig, features)
    lo, hi = min(0, min(values)), max(0, max(values))
    span = hi - lo or 1
    fig.update_xaxes(title_text=axis, range=[lo - (span * 0.45 if lo < 0 else 0), hi + span * 0.32])
    fig.update_layout(bargap=0.42, margin_r=18)
    fig.add_vline(x=0.0, line_color="#8193ad", line_width=1)
    return fig


def build_zeroday_audit_chart(zd_per_label: dict[str, Any]) -> go.Figure:
    families = [k for k in ("Heartbleed", "Infiltration", "Bot") if k in zd_per_label]
    series = (
        ("brain1_rate", "Brain 1", "#8093b5", "Brain 1 only"),
        ("hybrid_strict_rate", "Strict", "#8c98ff", "Hybrid strict (HIGH)"),
        ("hybrid_watch_rate", "Watchlist", SEVERITY_COLORS["BENIGN"], "Hybrid + watchlist (HIGH + LOW)"),
    )
    fig = go.Figure()
    for key, name, color, description in series:
        rates = [float(zd_per_label[f][key]) * 100.0 for f in families]
        fig.add_bar(
            name=name,
            x=families,
            y=rates,
            marker_color=color,
            hovertemplate="<b>%{x}</b><br>" + description + "<br>Recall: %{y:.2f}%<extra></extra>",
        )
    _apply_soc_layout(fig, "Zero-day detection recall", height=360)
    fig.update_layout(barmode="group", bargap=0.26, bargroupgap=0.1, legend_y=-0.14)
    fig.update_yaxes(range=[0, 108], ticksuffix="%", dtick=20)
    fig.update_xaxes(showgrid=False)
    return fig


def build_portscan_forensics_chart(forensics: list[dict[str, Any]]) -> go.Figure:
    top_rows = list(reversed(forensics[:8]))
    features = [str(r["feature"]) for r in top_rows]
    fig = go.Figure()
    for field, label, tier in (
        ("tp_mean_shap", "Caught (TP)", "BENIGN"),
        ("fn_mean_shap", "Missed (FN)", "CRITICAL"),
    ):
        vals = [float(r[field]) for r in top_rows]
        fig.add_bar(
            name=label,
            y=features,
            x=vals,
            orientation="h",
            marker_color=SEVERITY_COLORS[tier],
            hovertemplate="<b>%{y}</b><br>" + label + "<br>Mean SHAP: %{x:+.4f}<extra></extra>",
        )
    _apply_soc_layout(fig, "PortScan attribution", height=360)
    _feature_axis(fig, features)
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.12, legend_y=-0.2)
    fig.add_vline(x=0.0, line_color="#8193ad", line_width=1)
    fig.update_xaxes(title_text="Mean SHAP log-odds")
    return fig

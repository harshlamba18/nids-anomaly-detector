"""Presentation helpers. All dynamic text in HTML is escaped before display."""

from base64 import b64encode
from html import escape
from typing import Any

import plotly.graph_objects as go
import streamlit as st
from src.dashboard.charts import SEVERITY_COLORS

# Inlined line icons keep the dashboard self-contained on offline SOC networks.
_PATHS = {
    "layers": "M2 7 12 2 22 7 12 12Z M2 12l10 5 10-5 M2 17l10 5 10-5",
    "pulse": "M2 12h5l3-9 4 18 3-9h5",
    "alert": "M8 3h8l5 5v8l-5 5H8l-5-5V8Z M12 7v6 M12 16.5v.2",
    "warning": "M10.3 4.3a2 2 0 0 1 3.4 0l8 14A1.8 1.8 0 0 1 20 21H4a1.8 1.8 0 0 1-1.7-2.7Z M12 9v5 M12 17v.2",
    "eye": "M2 12s3-7 10-7 10 7 10 7-3 7-10 7S2 12 2 12Z M15 12a3 3 0 1 1-6 0 3 3 0 0 1 6 0Z",
    "chart": "M4 20v-7 M12 20V4 M20 20V9",
    "scatter": "M3 3v18h18 M7 14v.3 M11 9v.3 M16 12v.3 M20 5v.3 M13 16v.3 M7 7v.3",
    "list": "M9 5h12 M9 12h12 M9 19h12 M3 5h.5 M3 12h.5 M3 19h.5",
    "lock": "M6 10h12a2 2 0 0 1 2 2v7a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2v-7a2 2 0 0 1 2-2Z M7 10V7a5 5 0 1 1 10 0v3 M12 14v3",
    "search": "M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 1 1 15 0Z M16 16l5 5",
    "adjust": "M4 7h7 M15 7h5 M4 17h4 M12 17h8 M15 7a2 2 0 1 1-4 0 2 2 0 1 1 4 0 M12 17a2 2 0 1 1-4 0 2 2 0 1 1 4 0",
    "data": "M20 5.5a8 3.5 0 1 1-16 0 8 3.5 0 1 1 16 0Z M4 5.5v13a8 3.5 0 0 0 16 0v-13 M4 12a8 3.5 0 0 0 16 0",
    "table": "M3 4h18v16H3Z M3 10h18 M3 15h18 M10 4v16",
    "file": "M14 3H5v18h14V8Z M14 3v5h5 M9 12h6 M9 16h4",
}


def _image(svg: str, alt: str = "") -> str:
    # Embedded images work with st.html builds that remove inline SVG elements.
    payload = b64encode(svg.encode("utf-8")).decode("ascii")
    return f'<img class="nids-symbol" src="data:image/svg+xml;base64,{payload}" alt="{alt}">'


def icon(name: str, size: int = 18, color: str = "#82a9ff") -> str:
    width = 2.6 if name in {"chart", "scatter"} else 1.8
    return _image(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" '
        f'fill="none" stroke="{color}" stroke-linecap="round" stroke-linejoin="round" '
        f'stroke-width="{width}"><path d="{_PATHS[name]}"/></svg>'
    )


def brand() -> None:
    logo = _image("""
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 44" width="36" height="40" fill="none" aria-hidden="true">
            <path d="M20 1 38 8v12c0 11-8 18-18 23C10 38 2 31 2 20V8Z" fill="#4879fb"/>
            <path d="M20 1 2 8v12c0 11 8 18 18 23Z" fill="#699eff"/>
            <path d="M8 21h6l3-8 5 16 4-11 2 3h4" stroke="white"
                  stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
    """)
    st.html(f"""
    <div class="nids-brand">
        {logo}
        <div>Hybrid NIDS<small>Network intrusion detection</small></div>
    </div>
    """)


def console_header(source: str) -> None:
    st.html(
        '<div class="nids-mast"><h1>SOC Triage Console</h1><div class="nids-context">'
        f'<span class="nids-source">{icon("data", 16)}{escape(source)}</span>'
        '<span class="nids-ready"><i></i>Engine ready</span></div></div>'
    )


def heading(symbol: str, title: str, detail: str = "", tag: str = "") -> None:
    label = f'<span class="nids-tag">{escape(tag)}</span>' if tag else ""
    note = f'<div class="nids-note">{escape(detail)}</div>' if detail else ""
    st.html(f'<div class="nids-head"><h2>{icon(symbol, 19)}{escape(title)}</h2>{label}</div>{note}')


def metrics(items: list[tuple[str, str, str, str, str]], kind: str = "batch") -> None:
    """Render the entire group together so it can reflow without rerunning the app."""
    cards = []
    for label, value, caption, symbol, color in items:
        badge = f'<span class="nids-icon">{icon(symbol, 17, color)}</span>' if symbol else ""
        sub = f"<small>{escape(caption)}</small>" if caption else ""
        cards.append(
            f'<div class="nids-stat" style="--tone:{color}">'
            f'<div class="nids-label">{escape(label)}{badge}</div>'
            f"<strong>{escape(value)}</strong>{sub}</div>"
        )
    st.html(f'<div class="nids-stats nids-{kind}">{"".join(cards)}</div>')


def verdict_badge(severity: str, verdict: str) -> None:
    tone = SEVERITY_COLORS.get(severity, "#a4b1c9")
    st.html(
        f'<div class="nids-verdict" style="--tone:{tone}">'
        f"<span><i></i>{escape(severity)}</span><strong>{escape(verdict)}</strong></div>"
    )


def engine_summary(cfg: Any) -> None:
    heading("lock", "Locked engine", tag=f"{len(cfg.feature_names)} features")

    def model(name: str, number: int, exp: str, lines: list[tuple[str, str]]) -> str:
        values = "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in lines)
        return (
            f'<div class="nids-model"><b>Brain {number}</b> {escape(str(name))}'
            f"<small>{escape(str(exp))}</small><dl>{values}</dl></div>"
        )

    first = model(
        "XGBoost",
        1,
        cfg.brain1_exp_id,
        [
            ("Attack threshold", f"{cfg.brain1_threshold:.6f}"),
        ],
    )
    second = model(
        cfg.brain2_model_name,
        2,
        cfg.brain2_exp_id,
        [
            ("Strict cutoff", f"{cfg.brain2_strict_threshold:.4f}"),
            ("Watchlist cutoff", f"{cfg.brain2_watchlist_threshold:.4f}"),
        ],
    )
    st.html(f'<div class="nids-engine">{first}{second}</div>')


def threshold_key(cfg: Any) -> str:
    limits = (
        ("CRITICAL", "B1 τ", f"{cfg.brain1_threshold:.5f}"),
        ("HIGH", "B2 strict", f"{cfg.brain2_strict_threshold:.2f}"),
        ("LOW", "B2 watch", f"{cfg.brain2_watchlist_threshold:.2f}"),
    )
    return "".join(
        f'<span><i style="color:{SEVERITY_COLORS[tier]}"></i>{name} {value}</span>'
        for tier, name, value in limits
    )


def chart(
    fig: go.Figure, key: str, symbol: str, detail: str = "", tag: str = "", thresholds: Any = None
) -> None:
    with st.container(key=f"panel_{key}"):
        heading(symbol, fig.layout.title.text, detail, tag)
        if thresholds is not None:
            st.html(f'<div class="nids-limits">{threshold_key(thresholds)}</div>')
        # Reserve space above feature bars for Plotly’s hover controls.
        top = 32 if any(trace.type == "bar" and trace.orientation == "h" for trace in fig.data) else 12
        fig.update_layout(title=None, margin_t=top)
        st.plotly_chart(
            fig,
            key=key,
            width="stretch",
            theme=None,
            config={"displaylogo": False, "responsive": True},
        )


def apply_styles() -> None:
    st.html(_STYLES)


_STYLES = """
<style>
:root {
    --panel: #121b2a;
    --edge: #253146;
    --quiet: #9cacc4;
    --primary: #82a9ff;
    --ink: #f0f4fc;
    --ui: Inter, "Segoe UI", system-ui, sans-serif;
}
[data-testid="stAppViewContainer"] {font-family: var(--ui);}
[data-testid="stMainBlockContainer"] {
    max-width: 1740px;
    padding: 3.6rem clamp(1.25rem, 2.6vw, 3rem) 3rem;
    container-type: inline-size;
    container-name: workspace;
}
[data-testid="stHeader"] {height: 2.9rem; background: #0a0f19ed;}
[data-testid="stToolbar"] {top: .25rem;}
[data-testid="stSidebar"] {border-right: 1px solid var(--edge);}
[data-testid="stSidebarContent"] {padding: 0 13px;}
[data-testid="stSidebarHeader"] {padding: 0; height: 3.15rem;}
[data-testid="stSidebarUserContent"] {padding: 0 0 2rem;}
[data-testid="stSidebarUserContent"] [data-testid="stVerticalBlock"] {gap: 1.1rem;}
[data-testid="stSidebar"] hr {margin: .3rem 0; border-color: var(--edge);}
[data-testid="stSidebar"] [data-testid="stCode"] code {font-size: .75rem;}
.nids-brand, .nids-mast, .nids-context, .nids-source, .nids-ready, .nids-head,
.nids-head h2, .nids-label, .nids-limits, .nids-limits span, .nids-verdict,
.nids-verdict span {display: flex; align-items: center; gap: .55rem; font-family: var(--ui);}
.nids-brand {
    font-weight: 720; font-size: 1.27rem; color: var(--ink); letter-spacing: -.04em;
    gap: .7rem; margin: -.6rem 0 .25rem; padding: 0 0 1.55rem;
    border-bottom: 1px solid var(--edge); line-height: 1.32;
}
.nids-brand small {display: block; font-size: .72rem; color: var(--quiet); font-weight: 450; letter-spacing: 0; margin-top: .23rem;}
.nids-mast, .nids-head {flex-wrap: wrap; justify-content: space-between; gap: .6rem;}
.nids-mast h1, .nids-head h2 {
    padding: 0; margin: 0; font-family: var(--ui);
    font-size: 1.8rem; line-height: 1.25; letter-spacing: -.045em;
    color: var(--ink); font-weight: 670;
}
.nids-context {flex-wrap: wrap; gap: 1.05rem; color: #b8c6da; font-size: .82rem;}
.nids-source {overflow-wrap: anywhere;}
.nids-symbol {display: block; flex: none; margin: 0; border: none;}
.nids-ready, .nids-verdict span {
    color: #59e1b8; background: #102a28; border: 1px solid #1d4840;
    border-radius: 99px; padding: .32rem .68rem; font-size: .75rem; font-weight: 550;
    white-space: nowrap; gap: .47rem;
}
.nids-ready i, .nids-verdict i {
    width: 7px; height: 7px; background: currentColor; border-radius: 50%;
    box-shadow: 0 0 0 3px #34d4a516;
}
.nids-head h2 {font-size: 1rem; letter-spacing: -.02em; font-weight: 620;}
.nids-tag {
    font-family: var(--ui); font-size: .72rem; color: #b6c6df; font-weight: 500;
    padding: .2rem .52rem; border-radius: 6px; background: #1e2a3e;
}
.nids-note {font: 400 .81rem/1.5 var(--ui); color: var(--quiet); margin: .45rem 0 0;}
.nids-limits {font-size: .78rem; color: #bac8dd; flex-wrap: wrap; gap: .3rem 1rem;}
.nids-limits span {gap: .35rem; white-space: nowrap;}
.nids-limits i {width: 15px; border-top: 2px dashed;}
.nids-limits span:last-child i {border-top-style: dotted;}
[data-testid="stSidebar"] .nids-head {gap: .35rem;}
[data-testid="stSidebar"] .nids-head h2 {font-size: .95rem;}
[data-testid="stSidebar"] .nids-tag {font-size: .69rem; padding-inline: .42rem;}
.nids-model {font: 550 .85rem/1.5 var(--ui); overflow-wrap: anywhere;}
.nids-model + .nids-model {margin-top: 1rem; padding-top: 1rem; border-top: 1px solid var(--edge);}
.nids-model b {font-size: .7rem; color: #97baff; background: #1c2c49; padding: .2rem .38rem; border-radius: 5px; margin-right: .4rem;}
.nids-model small {display:block; color: var(--quiet); font: 400 .75rem/1.35 ui-monospace, Consolas, monospace; margin-top: .48rem;}
.nids-model dl {
    margin: .52rem 0 0; padding: 0; display: grid; gap: .25rem; grid-template-columns: 1fr auto;
    font-size: .79rem; color: var(--quiet); font-weight: 450;
}
.nids-model dd {margin: 0; text-align: right; font-variant-numeric: tabular-nums; color: #e0e8f7;}
[data-testid="stWidgetLabel"] p, [data-testid="stRadio"] p, [data-testid="stButton"] p,
[data-testid="stDownloadButton"] p, [data-testid="stExpander"] summary p {
    font: 500 .82rem/1.45 var(--ui);
}
[data-testid="stWidgetLabel"] p {color: #bdcbe0;}
[data-testid="stRadio"] [role="radiogroup"] {gap: .5rem;}
[data-testid="stButton"] button[kind="primary"] {
    background: #416fef; border-color: #5784ff; border-radius: 9px;
    min-height: 2.65rem; box-shadow: 0 3px 12px #1e51ee20; color: white;
}
[data-testid="stButton"] button[kind="primary"]:hover {background: #517dff;}
[data-baseweb="tag"], [data-testid="stMultiSelect"] [data-tag] {
    background-color: #24344f; color: #d4e5ff; border-radius: 6px;
    font-size: .76rem; font-weight: 500;
}
[data-testid="stMultiSelect"] [data-tag] button {color: inherit;}
[data-testid="stMultiSelect"] [data-tag][aria-label="CRITICAL"] {background: #442333; color: #ff96a8;}
[data-testid="stMultiSelect"] [data-tag][aria-label="HIGH"] {background: #3e2d20; color: #ffc47d;}
[data-testid="stMultiSelect"] [data-tag][aria-label="LOW"] {background: #183550; color: #97caff;}
[data-testid="stMultiSelect"] [data-tag][aria-label="BENIGN"] {background: #133834; color: #67e4be;}
[data-baseweb="tag"] svg {color: inherit;}
[role="tablist"] {gap: 1.85rem;}
[role="tab"] {padding: .6rem 0 .78rem; height: auto; color: var(--quiet);}
[role="tab"] p {font: 550 .87rem/1.5 var(--ui); white-space: nowrap;}
[role="tab"][aria-selected="true"], [role="tab"]:hover {color: var(--primary);}
[data-baseweb="tab-highlight"], [role="tab"] .react-aria-SelectionIndicator {background: #739dff;}
[data-baseweb="tab-border"] {height: 1px; background: var(--edge);}
[data-testid="stTabPanel"] {padding-top: 1.25rem;}
.nids-stats {
    display: grid; grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: .9rem; font-family: var(--ui); font-variant-numeric: tabular-nums;
}
.nids-inspect {grid-template-columns: repeat(4, minmax(0, 1fr));}
.nids-stat, [class*="st-key-panel_"] {
    background: var(--panel); border: 1px solid var(--edge); border-radius: 14px;
    box-shadow: 0 3px 8px #03060d12; min-width: 0;
}
.nids-stat {padding: .95rem 1.05rem; display: flex; flex-direction: column; justify-content: space-between;}
.nids-label {justify-content: space-between; font-size: .82rem; font-weight: 520; color: #c1cde0; gap: .3rem;}
.nids-icon {
    flex: none; display: grid; place-items: center; width: 30px; height: 30px;
    border-radius: 9px; color: var(--tone); background: color-mix(in srgb, var(--tone) 13%, transparent);
}
.nids-stat strong {
    color: var(--ink); font-size: clamp(1.42rem, 2.42cqw, 2rem); letter-spacing: -.045em;
    font-weight: 650; margin: .2rem 0; line-height: 1.25; overflow-wrap: anywhere;
}
.nids-batch .nids-stat:nth-child(n+3) strong {color: var(--tone);}
.nids-inspect strong, .nids-audit strong {font-size: clamp(1rem, 1.73cqw, 1.4rem); margin-top: .55rem;}
.nids-stat small {color: var(--quiet); font-size: .76rem; font-weight: 420; line-height: 1.55;}
[class*="st-key-panel_"] {padding: 1.15rem 1.2rem;}
[class*="st-key-panel_plot_"] {padding-bottom: .72rem; gap: .42rem;}
[class*="st-key-panel_plot_"] .js-plotly-plot .plotly .modebar {background: transparent;}
.nids-verdict {flex-wrap: wrap; gap: .8rem; overflow-wrap: anywhere;}
.nids-verdict span {
    color: var(--tone); background: color-mix(in srgb, var(--tone) 11%, transparent);
    border-color: color-mix(in srgb, var(--tone) 22%, transparent); font-weight: 650;
}
.nids-verdict i {box-shadow: none;}
.nids-verdict strong {font-size: 1.1rem; font-weight: 620; letter-spacing: -.025em;}
/* Use available panel width, including changes caused by the resizable sidebar. */
@container workspace (max-width: 930px) {
    .nids-stats {gap: .65rem;}
    .nids-stat {padding: .85rem .75rem;}
    .nids-icon {width: 25px; height: 25px; border-radius: 7px;}
    .nids-label {font-size: .77rem;}
    .nids-batch .nids-stat:nth-child(2) strong {font-size: 1.25rem;}
    .nids-audit {grid-template-columns: repeat(3, minmax(0, 1fr));}
    [class*="st-key-panel_"] {padding: 1rem;}
}
@container workspace (max-width: 790px) {
    [data-testid="stHorizontalBlock"] {flex-wrap: wrap;}
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {width: 100%; flex: 1 1 100%; min-width: 0;}
    .st-key-lab_inputs [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {flex: 1 1 45%; width: 45%;}
    .nids-batch {grid-template-columns: repeat(6, minmax(0, 1fr));}
    .nids-batch .nids-stat {grid-column: span 2;}
    .nids-batch .nids-stat:nth-child(-n+2) {grid-column: span 3;}
    .nids-inspect {grid-template-columns: repeat(2, minmax(0, 1fr));}
    .nids-context {gap: .7rem;}
}
@container workspace (max-width: 600px) {
    .nids-mast h1 {font-size: 1.45rem;}
    .nids-context {width: 100%; justify-content: space-between; font-size: .75rem;}
    .nids-ready {font-size: .69rem;}
    [role="tablist"] {gap: .75rem; justify-content: space-between;}
    [role="tab"] [role="img"] {display: none !important;}
    [role="tab"] p {font-size: .79rem;}
    .nids-audit {grid-template-columns: repeat(2, minmax(0, 1fr));}
    .nids-audit .nids-stat:last-child {grid-column: span 2;}
    .nids-audit strong {font-size: .92rem;}
    .nids-stats {gap: .55rem;}
    .nids-stat {padding: .75rem .68rem; border-radius: 11px;}
    .nids-stat small {font-size: .70rem;}
    .nids-label {font-size: .78rem;}
    .nids-batch .nids-stat:nth-child(n+3) .nids-icon {display: none;}
    .nids-head h2 {font-size: .94rem;}
    [class*="st-key-panel_"] {padding: .95rem .8rem;}
    .nids-limits {font-size: .7rem; gap: .35rem .65rem;}
}
@container workspace (max-width: 420px) {
    .st-key-lab_inputs [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {flex: 1 1 100%; width: 100%;}
    .nids-batch .nids-stat:nth-child(n+3) strong {font-size: clamp(1rem, 5.3cqw, 1.25rem);}
    .nids-stat strong {letter-spacing: -.025em;}
    .nids-tag {font-size: .67rem;}
    .nids-batch .nids-stat:nth-child(2) strong {font-size: clamp(1rem, 5.4cqw, 1.38rem);}
    .nids-icon {display: none;}
    [role="tab"] p {font-size: clamp(.70rem, 3.4cqw, .80rem);}
    [role="tablist"] {gap: .4rem; padding-inline: .4rem;}
    .nids-limits i {width: 10px;}
    .nids-tag {overflow-wrap: anywhere;}
    .nids-source {max-width: 100%;}
}
@media (max-width: 760px) {
    [data-testid="stMainBlockContainer"] {padding: 3.7rem .9rem 2rem;}
    [data-testid="stSidebarContent"] {padding-inline: .85rem;}
}
</style>
"""

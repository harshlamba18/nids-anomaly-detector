import json
from typing import Any

import pandas as pd
import streamlit as st
from src.dashboard.charts import (
    SEVERITY_COLORS,
    SEVERITY_ORDER,
    build_dual_brain_scatter,
    build_explanation_chart,
    build_portscan_forensics_chart,
    build_tier_bar_chart,
    build_zeroday_audit_chart,
)
from src.dashboard.loader import (
    PRESET_OPTIONS,
    load_curated_lab_samples,
    load_json_report,
    load_nids_services,
    load_preset_dataset,
    load_uploaded_file,
)
from src.dashboard.ui import (
    apply_styles,
    brand,
    chart,
    console_header,
    engine_summary,
    heading,
    metrics,
    verdict_badge,
)
from src.engine import BatchInferenceResult, HybridNIDSEngine
from src.explainer import AlertExplainer

st.set_page_config(
    page_title="Hybrid NIDS | SOC Triage Console",
    page_icon=":material/shield:",
    layout="wide",
    initial_sidebar_state="auto",
)

apply_styles()

KEY_LAB_FEATURES: tuple[str, ...] = (
    "Fwd Seg Size Min",
    "FWD Init Win Bytes",
    "Bwd Init Win Bytes",
    "Total Length of Fwd Packet",
    "Total Fwd Packet",
    "Fwd Act Data Pkts",
    "Fwd PSH Flags",
    "Flow Bytes/s",
)

SEVERITY_RANK: dict[str, int] = {"CRITICAL": 0, "HIGH": 1, "LOW": 2, "BENIGN": 3}


def build_scored_table(raw_df: pd.DataFrame, res: BatchInferenceResult) -> pd.DataFrame:
    scored = res.to_dataframe()
    scored.insert(0, "row_index", range(len(scored)))
    if "raw_label" in raw_df.columns:
        scored["true_label"] = raw_df["raw_label"].astype(str).to_numpy()
    if "Dst Port" in raw_df.columns:
        scored["dst_port"] = raw_df["Dst Port"].to_numpy()
    if "Protocol" in raw_df.columns:
        scored["protocol"] = raw_df["Protocol"].to_numpy()
    scored["_rank"] = scored["severity"].map(SEVERITY_RANK).astype(int)
    return scored


def get_or_score_batch(
    engine: HybridNIDSEngine,
    source_key: str,
    raw_df: pd.DataFrame,
    force_rescore: bool,
) -> tuple[BatchInferenceResult, pd.DataFrame]:
    cache_key = (source_key, len(raw_df))
    if (
        force_rescore
        or "scored_cache_key" not in st.session_state
        or st.session_state["scored_cache_key"] != cache_key
    ):
        with st.spinner(f"Scoring {len(raw_df):,} flows across Brain 1 + Brain 2..."):
            res = engine.predict_batch(raw_df)
            scored_df = build_scored_table(raw_df, res)
        st.session_state["scored_cache_key"] = cache_key
        st.session_state["scored_result"] = res
        st.session_state["scored_df"] = scored_df
    return st.session_state["scored_result"], st.session_state["scored_df"]


def render_inspector_panel(
    card: dict[str, Any],
    true_label: str | None,
    download_key: str,
) -> None:
    severity = str(card["severity"])
    verdict_badge(severity, str(card["verdict"]))
    explanation = card["explanation"]
    if "strict_threshold_ratio" in explanation:
        third = ("Strict cutoff ratio", f"{explanation['strict_threshold_ratio']:.2f}x")
    elif "base_log_odds" in explanation:
        third = ("Base log-odds", f"{explanation['base_log_odds']:.4f}")
    else:
        third = ("Attribution", "None")
    metrics(
        [
            ("Brain 1 attack score", f"{card['brain1_attack_score']:.6f}", "", "", "#82a9ff"),
            ("Brain 2 distance", f"{card['brain2_distance']:.4f}", "", "", "#82a9ff"),
            (*third, "", "", "#82a9ff"),
            ("Ground truth", true_label if true_label is not None else "Unlabeled", "", "", "#82a9ff"),
        ],
        kind="inspect",
    )

    # Independent keys also handle identical explanations in the queue and lab.
    view = "queue" if download_key.startswith("dl_queue_") else "lab"
    detail = ""
    if explanation.get("top_reasons"):
        if severity == "CRITICAL":
            detail = "Red pushes the score toward attack. Blue pushes it toward benign."
        else:
            detail = "Red marks high deviations and blue marks low ones. Hover for z-scores."

    left_col, right_col = st.columns([1.35, 1.0])
    with left_col:
        chart(build_explanation_chart(card), f"plot_{view}", "chart", detail)
    with right_col, st.container(key=f"panel_reasons_{view}"):
        heading("file", "Alert details", tag=str(explanation["method"]))
        if "nearest_benign_cluster" in explanation:
            st.caption(f"Nearest Benign Centroid: Cluster #{explanation['nearest_benign_cluster']}")
        reasons = explanation.get("top_reasons", [])
        if reasons:
            st.dataframe(
                pd.DataFrame(reasons),
                width="stretch",
                hide_index=True,
                key=f"reasons_{view}",
                column_config={
                    "feature": "Feature",
                    "raw_value": "Raw value",
                    "shap_log_odds": "SHAP log-odds",
                    "pct_of_distance_sq": "Share of d² (%)",
                    "z_deviation": "Z-score",
                    "direction": "Direction",
                },
            )
        with st.expander("Raw JSON Alert Card", expanded=False):
            st.json(card)
        st.download_button(
            label="Download Alert JSON",
            icon=":material/download:",
            data=json.dumps(card, indent=2),
            file_name=f"alert_{card['severity'].lower()}_{card['verdict'].lower().replace(' ', '_')}.json",
            mime="application/json",
            key=download_key,
            width="stretch",
        )


def render_live_triage_tab(
    engine: HybridNIDSEngine,
    explainer: AlertExplainer,
    raw_df: pd.DataFrame,
    source_key: str,
    top_k: int,
    force_rescore: bool,
) -> None:
    res, scored_df = get_or_score_batch(engine, source_key, raw_df, force_rescore)
    tiers = res.tier_counts()

    metrics(
        [
            ("Flows scored", f"{res.n_flows:,}", f"{tiers.get('BENIGN', 0):,} benign", "layers", "#7ea7ff"),
            (
                "Throughput",
                f"{res.flows_per_sec:,.0f}/s",
                f"{res.total_ms_per_1k:.2f} ms / 1k flows",
                "pulse",
                "#b197ff",
            ),
            ("Critical", f"{tiers['CRITICAL']:,}", "Brain 1", "alert", SEVERITY_COLORS["CRITICAL"]),
            ("High", f"{tiers['HIGH']:,}", "Brain 2", "warning", SEVERITY_COLORS["HIGH"]),
            ("Low", f"{tiers['LOW']:,}", "Watchlist", "eye", SEVERITY_COLORS["LOW"]),
        ]
    )

    cfg = engine.config
    ch1, ch2 = st.columns([1.0, 1.45])
    with ch1:
        bars = build_tier_bar_chart(tiers)
        scale = "Log scale" if bars.layout.yaxis.type == "log" else "Linear scale"
        chart(bars, "plot_tiers", "chart", "Flow count across all four severity tiers", scale)
    with ch2:
        scatter = build_dual_brain_scatter(
            scored_df,
            cfg.brain1_threshold,
            cfg.brain2_strict_threshold,
            cfg.brain2_watchlist_threshold,
        )
        sample_size = sum(len(trace.x) for trace in scatter.data)
        points = "1 point" if sample_size == 1 else f"{sample_size:,} points"
        chart(scatter, "plot_space", "scatter", tag=points, thresholds=cfg)

    with st.container(key="panel_queue"):
        batch_size = "1 flow" if len(scored_df) == 1 else f"{len(scored_df):,} flows"
        heading("list", "Alert triage queue", tag=batch_size)
        f1, f2, f3 = st.columns([1.35, 1.55, 0.72])
        default_tiers = [t for t in ("CRITICAL", "HIGH", "LOW") if tiers.get(t, 0) > 0]
        if not default_tiers:
            default_tiers = ["BENIGN"]

        selected_tiers = f1.multiselect(
            "Filter Severity Tiers",
            options=list(SEVERITY_ORDER),
            default=default_tiers,
        )
        filtered = (
            scored_df[scored_df["severity"].isin(selected_tiers)] if selected_tiers else scored_df.iloc[:0]
        )

        available_verdicts = sorted(filtered["verdict"].astype(str).unique().tolist())
        selected_verdicts = f2.multiselect(
            "Filter Verdicts",
            options=available_verdicts,
            default=available_verdicts,
        )
        if selected_verdicts:
            filtered = filtered[filtered["verdict"].astype(str).isin(selected_verdicts)]

        queue_limit = int(
            f3.number_input("Max Rows Shown", min_value=20, max_value=2000, value=300, step=50)
        )
        queue_df = (
            filtered.sort_values(
                by=["_rank", "brain1_attack_score", "brain2_distance"],
                ascending=[True, False, False],
            )
            .head(queue_limit)
            .drop(columns=["_rank", "brain1_pred_id", "is_strict_alert", "is_watchlist_alert"])
            .reset_index(drop=True)
        )

        if len(queue_df) == 0:
            st.info("No flows match the active severity and verdict filters.")
            return

        st.caption(
            f"Showing {len(queue_df):,} of {len(filtered):,} matches. "
            "Select a row to inspect its TreeSHAP or centroid distance explanation."
        )
        event = st.dataframe(
            queue_df.style.apply(
                lambda col: [f"color: {SEVERITY_COLORS.get(str(value), '#a6b4cb')}" for value in col],
                subset=["severity"],
            ),
            column_config={
                "row_index": "Flow row",
                "severity": "Severity",
                "verdict": "Verdict",
                "brain1_attack_score": st.column_config.NumberColumn("Attack score", format="%.6f"),
                "brain2_distance": st.column_config.NumberColumn("Distance", format="%.4f"),
                "true_label": "True label",
                "dst_port": "Dest. port",
                "protocol": "Protocol",
            },
            width="stretch",
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            height=310,
        )

    selection = getattr(event, "selection", None)
    selected_rows = (
        list(selection.rows) if selection is not None and getattr(selection, "rows", None) else []
    )
    active_queue_pos = int(selected_rows[0]) if selected_rows else 0
    active_row_idx = int(queue_df.iloc[active_queue_pos]["row_index"])

    heading("search", "Forensic alert inspector", tag=f"Flow #{active_row_idx:,}")
    single_df = raw_df.iloc[[active_row_idx]]
    card = explainer.explain_single_flow(single_df, top_k=top_k)
    true_lbl = str(raw_df.iloc[active_row_idx]["raw_label"]) if "raw_label" in raw_df.columns else None
    render_inspector_panel(card, true_lbl, download_key=f"dl_queue_{active_row_idx}")


def render_whatif_lab_tab(
    engine: HybridNIDSEngine,
    explainer: AlertExplainer,
    top_k: int,
) -> None:
    heading(
        "adjust",
        "Single-flow what-if lab",
        "Edit TCP header or traffic features to see how the verdict and its explanation change. "
        "Try the PortScan FN example with Fwd Seg Size Min set to 40 and FWD Init Win Bytes set to 29200.",
    )

    samples = load_curated_lab_samples()
    sample_names = list(samples.keys())
    with st.container(key="lab_inputs"):
        chosen_sample = st.selectbox("Select Curated Holdout Flow", options=sample_names, index=0)
        sample_payload = samples[chosen_sample]
        base_features: dict[str, float] = dict(sample_payload["features"])
        true_label = str(sample_payload["true_label"])

        edited_features: dict[str, Any] = dict(base_features)
        cols = st.columns(4)
        for idx, feat in enumerate(KEY_LAB_FEATURES):
            col = cols[idx % 4]
            val = float(base_features[feat])
            edited_features[feat] = col.number_input(
                feat,
                value=val,
                format="%.4f",
                key=f"lab_{chosen_sample}_{feat}",
            )

        other_features = [f for f in engine.config.feature_names if f not in KEY_LAB_FEATURES]
        with st.expander(
            f"Edit Additional Features ({len(other_features)} remaining columns)", expanded=False
        ):
            extra_feat = st.selectbox(
                "Pick Feature", options=other_features, key=f"extra_sel_{chosen_sample}"
            )
            edited_features[extra_feat] = st.number_input(
                f"Value for {extra_feat}",
                value=float(base_features[extra_feat]),
                format="%.4f",
                key=f"extra_val_{chosen_sample}_{extra_feat}",
            )

    card = explainer.explain_single_flow(edited_features, top_k=top_k)
    heading("search", "Flow analysis")
    render_inspector_panel(card, true_label, download_key=f"dl_lab_{chosen_sample}")


def render_audit_tab() -> None:
    audit = load_json_report("stage_2_4_final_audit.json")
    exp_summary = load_json_report("stage_3_1_explainability_summary.json")

    test_audit = audit["test"]
    zd_audit = audit["zero_day_test"]

    heading("lock", "Holdout audit", "Locked results from the test and zero-day holdouts.", "Stage 2.4")
    metrics(
        [
            ("Test macro-F1", f"{test_audit['brain1_only']['macro_f1']:.4f}", "Brain 1", "", "#82a9ff"),
            (
                "Benign FPR",
                f"{test_audit['brain1_only']['benign_fpr'] * 100:.4f}% / {test_audit['hybrid_strict_alerts']['benign_fpr'] * 100:.2f}%",
                "Test · Brain 1 / hybrid",
                "",
                "#82a9ff",
            ),
            ("Zero-day ROC-AUC", f"{zd_audit['brain2_roc_auc']:.4f}", "Brain 2", "", "#82a9ff"),
            ("Heartbleed recall", "90.9% / 100%", "Strict / watchlist", "", "#82a9ff"),
            (
                "Audit throughput",
                f"{1e6 / test_audit['timings']['total_ms_per_1k']:,.0f}",
                "Flows per second",
                "",
                "#82a9ff",
            ),
        ],
        kind="audit",
    )

    c1, c2 = st.columns(2)
    with c1:
        chart(
            build_zeroday_audit_chart(zd_audit["per_label"]),
            "plot_recall",
            "chart",
            "Brain 1, hybrid strict and hybrid with watchlist on zero_day_test.parquet",
        )
    with c2:
        chart(
            build_portscan_forensics_chart(exp_summary["portscan_tp_vs_fn_forensics"]),
            "plot_portscan",
            "chart",
            "Mean SHAP for caught (nmap -sT) and missed (nmap -sS) flows",
        )

    heading("table", "Per-class test performance", tag="test.parquet")
    per_class_rows = [
        {"Attack Family": fam, **scores} for fam, scores in test_audit["brain1_only"]["per_class"].items()
    ]
    st.dataframe(pd.DataFrame(per_class_rows), width="stretch", hide_index=True)

    heading("layers", "Brain 2 zero-day attribution drivers", tag="Stage 3.1")
    for col, label in zip(st.columns(2), ("Heartbleed", "Infiltration")):
        with col, st.container(key=f"panel_drivers_{label}"):
            item = exp_summary["brain2_zeroday_attribution"][label]
            heading(
                "pulse",
                label,
                f"{item['caught_strict_count']} HIGH alerts · Mean distance {item['mean_distance']:.2f}",
            )
            st.dataframe(
                pd.DataFrame(item["top_drivers"][:6]),
                width="stretch",
                hide_index=True,
                key=f"drivers_{label}",
            )


def main() -> None:
    engine, explainer = load_nids_services()
    cfg = engine.config

    source_label = "No capture loaded"
    with st.sidebar:
        brand()
        heading("adjust", "Traffic ingestion")
        source_mode = st.radio(
            "Source Mode",
            options=("Preset Holdout Replay", "Upload Capture File"),
            label_visibility="collapsed",
        )
        raw_df: pd.DataFrame | None = None
        source_key = ""

        if source_mode == "Preset Holdout Replay":
            preset = st.selectbox(
                "Select Dataset",
                options=PRESET_OPTIONS,
                index=0,
                format_func=lambda option: option.replace(" Sample (", " (").replace(" flows)", ")"),
            )
            source_label = preset.rsplit(" (", 1)[0]
            raw_df = load_preset_dataset(preset)
            source_key = f"preset::{preset}"
        else:
            uploaded = st.file_uploader("Upload .parquet or .csv (58 features)", type=["parquet", "csv"])
            if uploaded is not None:
                try:
                    raw_df = load_uploaded_file(uploaded)
                    source_label = uploaded.name
                    source_key = f"upload::{uploaded.name}::{uploaded.size}"
                except Exception as exc:  # noqa: BLE001 - show parser errors from both supported file formats
                    st.error(f"Failed to read file: {exc}")

        top_k = int(st.slider("Top-K Explanation Features", min_value=3, max_value=12, value=6))
        force_rescore = st.button(
            "Re-Score Active Batch", width="stretch", type="primary", icon=":material/refresh:"
        )
        st.divider()
        engine_summary(cfg)
        with st.expander("Engine specification"):
            st.code(
                f"Features   : {len(cfg.feature_names)}\n"
                f"Brain 1    : XGBoost ({cfg.brain1_exp_id})\n"
                f"B1 Tau     : {cfg.brain1_threshold:.6f}\n"
                f"Brain 2    : {cfg.brain2_model_name}\n"
                f"B2 Strict  : {cfg.brain2_strict_threshold:.4f}\n"
                f"B2 Watch   : {cfg.brain2_watchlist_threshold:.4f}",
                language="text",
            )

    console_header(source_label)
    tab_triage, tab_lab, tab_audit = st.tabs(
        [
            ":material/monitor_heart: Live triage",
            ":material/science: What-if lab",
            ":material/analytics: Audit & forensics",
        ]
    )

    with tab_triage:
        if raw_df is None:
            st.info(
                "Upload a `.parquet` or `.csv` capture from the sidebar, or switch to Preset Holdout Replay."
            )
        else:
            try:
                render_live_triage_tab(engine, explainer, raw_df, source_key, top_k, force_rescore)
            except ValueError as exc:
                st.error(f"Schema validation error: {exc}")

    with tab_lab:
        render_whatif_lab_tab(engine, explainer, top_k)

    with tab_audit:
        render_audit_tab()


if __name__ == "__main__":
    main()

"""Tab 5: Model Benchmarks, Leakage Ablation, Error Analysis & Responsible AI Fairness.

Project 7 — Customer 360: Churn Prediction, Segmentation & Next-Best-Action (Group 7)
"""

from __future__ import annotations

import html
from typing import Any, Dict, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.data_access import PROVENANCE_BADGES, extract_model_summary
from app.views.shared import (
    CRM_COLORS,
    render_html,
    render_missing_stage_notice,
    render_non_causal_banner,
    render_plotly,
    render_section_header,
    style_plotly_fig,
)


def render(
    master_df: pd.DataFrame,
    avail: Dict[str, Any],
    status_summary: Dict[str, Any],
    benchmarks: Optional[Dict[str, Any]],
) -> None:
    """Render Tab 5: Model Benchmarks, Error Analysis & Responsible AI."""
    if not benchmarks:
        render_missing_stage_notice(avail, require_stage2=True)
        return

    meta = benchmarks.get("metadata", {})
    model_sum = extract_model_summary(benchmarks)
    primary_name = model_sum["primary_model"]
    models_dict = benchmarks.get("models", {})
    primary_detail = models_dict.get(primary_name, {})

    # ------------------------------------------------------------------
    # 1. Six-Model Benchmark Comparison (Including Honest SMOTE Experiment)
    # ------------------------------------------------------------------
    render_section_header(
        title="6-Model Holdout Benchmark Leaderboard (Including In-Fold SMOTE Experiment)",
        provenance_codes=["PREDICTION_CHURN_MODEL"],
        subtitle=(
            f"Strict Stratified 60/20/20 Split (Train={meta.get('n_train', '—')}, "
            f"Val={meta.get('n_val', '—')}, Holdout Test={meta.get('n_test', '—')}, seed={meta.get('random_seed', 42)}). "
            f"Champion selected strictly on Validation: **{meta.get('primary_model_display_name', primary_name)}** "
            f"(Calibration: `{meta.get('calibration_method', '—')}`)."
        ),
    )

    tbl_rows = model_sum.get("models_table", [])
    if tbl_rows:
        b_df = pd.DataFrame(tbl_rows)
        display_b = b_df[
            [
                "display_name",
                "is_primary",
                "imbalance_strategy",
                "calibration_method",
                "val_roc_auc",
                "test_roc_auc",
                "test_pr_auc",
                "test_brier",
                "test_ece",
                "precision_at_500",
                "lift_at_500",
            ]
        ].copy()
        display_b["is_primary"] = display_b["is_primary"].map({True: "CHAMPION", False: ""})
        display_b.columns = [
            "Model Candidate",
            "Role",
            "Imbalance Strategy",
            "Calibration",
            "Val ROC-AUC",
            "Test ROC-AUC",
            "Test PR-AUC",
            "Test Brier",
            "Test ECE",
            "Prec@500",
            "Lift@500",
        ]
        st.dataframe(
            display_b,
            width="stretch",
            hide_index=True,
            column_config={
                "Val ROC-AUC": st.column_config.NumberColumn(format="%.4f"),
                "Test ROC-AUC": st.column_config.NumberColumn(format="%.4f"),
                "Test PR-AUC": st.column_config.NumberColumn(format="%.4f"),
                "Test Brier": st.column_config.NumberColumn(format="%.4f"),
                "Test ECE": st.column_config.NumberColumn(format="%.4f"),
                "Prec@500": st.column_config.NumberColumn(format="%.3f"),
                "Lift@500": st.column_config.NumberColumn(format="%.2fx"),
            },
        )

    # ROC & PR Curves Overlay (legends placed cleanly below so titles never collide)
    c_roc, c_pr = st.columns(2)
    curve_models = [
        ("rule_baseline", "Rule Heuristic", CRM_COLORS["muted"], "dot"),
        ("logistic_regression", "LogReg (Balanced)", CRM_COLORS["blue"], "solid"),
        ("lightgbm_balanced", "LightGBM (Balanced)", CRM_COLORS["teal"], "solid"),
        ("xgboost_balanced", "XGBoost (Balanced)", CRM_COLORS["indigo"], "dash"),
        ("lightgbm_smote_experiment", "LGBM + In-Fold SMOTE", CRM_COLORS["amber"], "dashdot"),
    ]
    with c_roc:
        fig_roc = go.Figure()
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                name="Random (0.500)",
                mode="lines",
                line={"color": "#CBD5E1", "dash": "dash"},
            )
        )
        for m_key, m_lbl, color, dash in curve_models:
            md = models_dict.get(m_key, {})
            rc = md.get("roc_curve_test", {})
            auc_v = (md.get("test_metrics") or {}).get("roc_auc")
            if rc.get("fpr") and rc.get("tpr"):
                fig_roc.add_trace(
                    go.Scatter(
                        x=rc["fpr"],
                        y=rc["tpr"],
                        name=f"{m_lbl} ({auc_v:.3f})" if auc_v else m_lbl,
                        mode="lines",
                        line={"color": color, "width": 2.6 if m_key == primary_name else 1.8, "dash": dash},
                    )
                )
        style_plotly_fig(
            fig_roc,
            height=400,
            title="Holdout ROC Curves (20% Test Split)",
            legend_horizontal=True,
            margin={"l": 60, "r": 25, "t": 55, "b": 115},
        )
        fig_roc.update_xaxes(title="False Positive Rate", range=[0, 1])
        fig_roc.update_yaxes(title="True Positive Rate", range=[0, 1.02])
        render_plotly(fig_roc)

    with c_pr:
        fig_pr = go.Figure()
        base_r = float(meta.get("test_churn_rate", 0.265))
        fig_pr.add_hline(
            y=base_r,
            line_dash="dash",
            line_color="#94A3B8",
            annotation_text=f"Base Rate ({base_r:.1%})",
            annotation_position="top right",
            annotation_font={"color": "#475569", "size": 11},
        )
        for m_key, m_lbl, color, dash in curve_models:
            md = models_dict.get(m_key, {})
            pc = md.get("pr_curve_test", {})
            pr_v = (md.get("test_metrics") or {}).get("pr_auc")
            if pc.get("recall") and pc.get("precision"):
                fig_pr.add_trace(
                    go.Scatter(
                        x=pc["recall"],
                        y=pc["precision"],
                        name=f"{m_lbl} ({pr_v:.3f})" if pr_v else m_lbl,
                        mode="lines",
                        line={"color": color, "width": 2.6 if m_key == primary_name else 1.8, "dash": dash},
                    )
                )
        style_plotly_fig(
            fig_pr,
            height=400,
            title="Holdout Precision-Recall Curves (20% Test Split)",
            legend_horizontal=True,
            margin={"l": 60, "r": 25, "t": 55, "b": 115},
        )
        fig_pr.update_xaxes(title="Recall", range=[0, 1])
        fig_pr.update_yaxes(title="Precision", range=[0, 1.05])
        render_plotly(fig_pr)

    # ------------------------------------------------------------------
    # 2. Observed-Only vs Full-C360 Leakage Ablation + Calibration Reliability Plot
    # ------------------------------------------------------------------
    st.markdown("---")
    c_abl, c_cal = st.columns([1.05, 1.05])

    with c_abl:
        render_section_header(
            title="Observed-Only vs. Full-C360 Leakage Ablation & SMOTE Check",
            provenance_codes=["OBSERVED_IBM_PUBLIC", "SYNTHETIC_DOCUMENTED", "PREDICTION_CHURN_MODEL"],
            subtitle="Verifies synthetic operational features do NOT create artificial target leakage.",
        )
        ablation = benchmarks.get("ablation_observed_vs_c360", {})
        if ablation:
            obs_a = ablation.get("observed_ibm_only", {})
            full_a = ablation.get("full_c360", {})
            smote_cmp = ablation.get("smote_vs_balanced_comparison", {})
            passed = bool(ablation.get("leakage_ablation_passed", False))

            if passed:
                st.success(f"LEAKAGE ABLATION PASSED — {ablation.get('interpretation', '')}")
            else:
                st.warning(ablation.get("interpretation", "Review ablation delta carefully."))

            abl_rows = [
                {
                    "Configuration": f"Observed Only ({obs_a.get('n_features', '—')}f)",
                    "Holdout ROC-AUC": obs_a.get("test_roc_auc"),
                    "Holdout PR-AUC": obs_a.get("test_pr_auc"),
                    "Brier Score": obs_a.get("test_brier"),
                    "Lift@500": obs_a.get("test_lift_at_500"),
                },
                {
                    "Configuration": f"Full C360 ({full_a.get('n_features', '—')}f)",
                    "Holdout ROC-AUC": full_a.get("test_roc_auc"),
                    "Holdout PR-AUC": full_a.get("test_pr_auc"),
                    "Brier Score": full_a.get("test_brier"),
                    "Lift@500": full_a.get("test_lift_at_500"),
                },
            ]
            if smote_cmp:
                abl_rows.append(
                    {
                        "Configuration": "Full C360 + SMOTE",
                        "Holdout ROC-AUC": smote_cmp.get("smote_test_roc_auc"),
                        "Holdout PR-AUC": smote_cmp.get("smote_test_pr_auc"),
                        "Brier Score": smote_cmp.get("smote_test_brier"),
                        "Lift@500": smote_cmp.get("smote_test_lift_at_500"),
                    }
                )
            abl_df = pd.DataFrame(abl_rows)
            fig_abl = go.Figure()
            fig_abl.add_bar(
                x=abl_df["Configuration"],
                y=abl_df["Holdout ROC-AUC"],
                name="ROC-AUC",
                marker_color=CRM_COLORS["indigo"],
                text=[f"{v:.4f}" for v in abl_df["Holdout ROC-AUC"]],
                textposition="outside",
                textfont={"color": "#0F172A", "size": 11},
                cliponaxis=False,
            )
            fig_abl.add_bar(
                x=abl_df["Configuration"],
                y=abl_df["Holdout PR-AUC"],
                name="PR-AUC",
                marker_color=CRM_COLORS["teal"],
                text=[f"{v:.4f}" for v in abl_df["Holdout PR-AUC"]],
                textposition="outside",
                textfont={"color": "#0F172A", "size": 11},
                cliponaxis=False,
            )
            style_plotly_fig(
                fig_abl,
                height=340,
                legend_horizontal=True,
                margin={"l": 58, "r": 25, "t": 35, "b": 85},
            )
            fig_abl.update_layout(barmode="group", yaxis={"range": [0, 1.12], "title": "Holdout Score"})
            render_plotly(fig_abl)
            if smote_cmp.get("takeaway"):
                st.caption(f"**SMOTE Takeaway:** {smote_cmp['takeaway']}")

    with c_cal:
        render_section_header(
            title="Calibration Reliability Diagram (Before vs. After Calibration)",
            provenance_codes=["PREDICTION_CHURN_MODEL"],
            subtitle="Well-calibrated probabilities are essential because Expected Value at Risk = p_hat x Annualized Revenue.",
        )
        cal_block = primary_detail.get("calibration_curve_test", {})
        pm = primary_detail.get("test_metrics", {})
        uncal = cal_block.get("uncalibrated", {})
        cal = cal_block.get("calibrated", {})

        fig_cal = go.Figure()
        fig_cal.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                name="Perfect Calibration",
                mode="lines",
                line={"color": "#94A3B8", "dash": "dash"},
            )
        )
        if uncal.get("mean_predicted"):
            fig_cal.add_trace(
                go.Scatter(
                    x=uncal["mean_predicted"],
                    y=uncal["fraction_positives"],
                    name=f"Raw (ECE={pm.get('ece_uncalibrated', 0):.4f}, Brier={pm.get('brier_score_uncalibrated', 0):.4f})",
                    mode="lines+markers",
                    line={"color": CRM_COLORS["rose"], "width": 2.2, "dash": "dot"},
                    marker={"size": 7},
                )
            )
        if cal.get("mean_predicted"):
            fig_cal.add_trace(
                go.Scatter(
                    x=cal["mean_predicted"],
                    y=cal["fraction_positives"],
                    name=f"Calibrated ({primary_detail.get('calibration_method', '')}: ECE={pm.get('ece', 0):.4f}, Brier={pm.get('brier_score', 0):.4f})",
                    mode="lines+markers",
                    line={"color": CRM_COLORS["teal"], "width": 2.8},
                    marker={"size": 8},
                )
            )
        style_plotly_fig(
            fig_cal,
            height=410,
            legend_horizontal=True,
            margin={"l": 60, "r": 25, "t": 32, "b": 110},
        )
        fig_cal.update_xaxes(title="Mean Predicted Churn Probability", range=[0, 1])
        fig_cal.update_yaxes(title="Observed Fraction of Churners", range=[0, 1.02])
        render_plotly(fig_cal)

    # ------------------------------------------------------------------
    # 3. Global SHAP Feature Importance + Tenure Cohort Stability
    # ------------------------------------------------------------------
    st.markdown("---")
    c_sh, c_tc = st.columns([1.2, 0.95])

    with c_sh:
        render_section_header(
            title="Global Top-15 SHAP Feature Importance (Provenance-Colored)",
            provenance_codes=["PREDICTION_CHURN_MODEL"],
            subtitle=f"Explainer method: `{meta.get('shap_method', 'TreeExplainer')}` aggregated back to raw Gold feature grain.",
        )
        shap_glob = benchmarks.get("shap_global_importance", [])
        if shap_glob:
            sg_df = pd.DataFrame(shap_glob).iloc[::-1]
            max_sv = float(sg_df["mean_abs_shap"].max()) if not sg_df.empty else 0.8
            bar_colors = [
                PROVENANCE_BADGES.get(p, PROVENANCE_BADGES["OBSERVED_IBM_PUBLIC"])["color"]
                for p in sg_df["provenance"]
            ]
            fig_sg = go.Figure(
                go.Bar(
                    x=sg_df["mean_abs_shap"],
                    y=sg_df["display_name"],
                    orientation="h",
                    marker_color=bar_colors,
                    text=[f"{v:.4f}" for v in sg_df["mean_abs_shap"]],
                    textposition="outside",
                    textfont={"color": "#0F172A", "size": 10.5},
                    cliponaxis=False,
                    customdata=sg_df["provenance"],
                    hovertemplate="<b>%{y}</b><br>Mean |SHAP|: %{x:.5f}<br>Provenance: %{customdata}<extra></extra>",
                )
            )
            style_plotly_fig(
                fig_sg,
                height=445,
                legend_horizontal=False,
                margin={"l": 195, "r": 62, "t": 25, "b": 50},
            )
            fig_sg.update_xaxes(
                title="Mean |SHAP Value| (Impact on Churn Log-Odds)",
                range=[0, max_sv * 1.24],
            )
            fig_sg.update_yaxes(title="", automargin=True)
            render_plotly(fig_sg)

    with c_tc:
        render_section_header(
            title="Tenure-Cohort Stability Audit (Holdout Test)",
            provenance_codes=["PREDICTION_CHURN_MODEL"],
            subtitle="Verifies ranking discrimination & calibration stability across subscriber lifecycle stages.",
        )
        tc_rows = benchmarks.get("tenure_cohort_stability", [])
        if tc_rows:
            tc_df = pd.DataFrame(tc_rows)
            fig_tc = go.Figure()
            fig_tc.add_bar(
                x=tc_df["cohort"],
                y=tc_df["roc_auc"],
                name="ROC-AUC",
                marker_color=CRM_COLORS["indigo"],
                text=[f"{v:.3f}" if pd.notna(v) else "—" for v in tc_df["roc_auc"]],
                textposition="outside",
                textfont={"color": "#0F172A", "size": 10.5},
                cliponaxis=False,
            )
            fig_tc.add_trace(
                go.Scatter(
                    x=tc_df["cohort"],
                    y=tc_df["churn_rate_test"],
                    name="Observed Churn Rate",
                    mode="lines+markers",
                    line={"color": CRM_COLORS["rose"], "width": 2.4},
                )
            )
            fig_tc.add_trace(
                go.Scatter(
                    x=tc_df["cohort"],
                    y=tc_df["mean_pred_prob"],
                    name="Mean Predicted Prob",
                    mode="lines+markers",
                    line={"color": CRM_COLORS["teal"], "width": 2.2, "dash": "dot"},
                )
            )
            style_plotly_fig(
                fig_tc,
                height=310,
                legend_horizontal=True,
                margin={"l": 55, "r": 25, "t": 30, "b": 85},
            )
            fig_tc.update_yaxes(range=[0, 1.12], title="Score / Rate")
            render_plotly(fig_tc)

            st.dataframe(
                tc_df[["cohort", "n_test", "churn_rate_test", "mean_pred_prob", "roc_auc", "brier_score"]],
                width="stretch",
                hide_index=True,
            )

    # ------------------------------------------------------------------
    # 4. FP / FN Error Analysis Drill-Down
    # ------------------------------------------------------------------
    st.markdown("---")
    render_section_header(
        title="False Positive / False Negative Error Analysis Drill-Down",
        provenance_codes=["PREDICTION_CHURN_MODEL", "OBSERVED_IBM_PUBLIC"],
        subtitle="Inspects where the champion model over-predicts (FP: wasted offer budget) vs. under-predicts (FN: missed churners).",
    )
    err = benchmarks.get("error_analysis", {})
    if err:
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("True Positives (Caught)", f"{err.get('overall_tp_count', 0):,}")
        e2.metric("False Positives (Over-Flagged)", f"{err.get('overall_fp_count', 0):,}", f"FPR: {err.get('overall_fpr', 0)*100:.1f}%")
        e3.metric("False Negatives (Missed Churners)", f"{err.get('overall_fn_count', 0):,}", f"FNR: {err.get('overall_fnr', 0)*100:.1f}%")
        e4.metric("Threshold Evaluated", f"{err.get('threshold_used', 0):.3f}", "Val-derived K=500 cutoff")

        by_dim = err.get("by_dimension", {})
        if by_dim:
            dim_choice = st.selectbox(
                "Drill Down Error Rates (FPR vs. FNR) By Dimension",
                options=list(by_dim.keys()),
                index=0,
            )
            dim_df = pd.DataFrame(by_dim[dim_choice])
            c_ed1, c_ed2 = st.columns([1.2, 0.95])
            with c_ed1:
                fig_err = go.Figure()
                fig_err.add_bar(
                    x=dim_df["slice_value"],
                    y=dim_df["fpr"] * 100.0,
                    name="False Positive Rate (%)",
                    marker_color=CRM_COLORS["amber"],
                )
                fig_err.add_bar(
                    x=dim_df["slice_value"],
                    y=dim_df["fnr"] * 100.0,
                    name="False Negative Rate (%)",
                    marker_color=CRM_COLORS["rose"],
                )
                style_plotly_fig(
                    fig_err,
                    height=350,
                    title=f"FPR vs. FNR Across {dim_choice}",
                    legend_horizontal=True,
                    margin={"l": 60, "r": 25, "t": 55, "b": 90},
                )
                fig_err.update_layout(barmode="group", yaxis={"title": "Error Rate (%)", "ticksuffix": "%", "range": [0, 108]})
                fig_err.update_xaxes(automargin=True)
                render_plotly(fig_err)

            with c_ed2:
                fp_prof = err.get("fp_profile_summary", {})
                fn_prof = err.get("fn_profile_summary", {})

                def _fmt_val(v: Any, kind: str = "raw") -> str:
                    if v is None:
                        return "—"
                    if kind == "int":
                        return f"{int(v):,}"
                    if kind == "usd":
                        return f"${float(v):,.2f}"
                    if kind == "months":
                        return f"{float(v):.1f} m"
                    if kind == "pct":
                        return f"{float(v) * 100:.1f}%"
                    return str(v)

                prof_cmp = pd.DataFrame(
                    [
                        {
                            "Metric": "Account Count",
                            "False Positives (FP)": _fmt_val(fp_prof.get("count"), "int"),
                            "False Negatives (FN)": _fmt_val(fn_prof.get("count"), "int"),
                        },
                        {
                            "Metric": "Mean Tenure (months)",
                            "False Positives (FP)": _fmt_val(fp_prof.get("mean_tenure"), "months"),
                            "False Negatives (FN)": _fmt_val(fn_prof.get("mean_tenure"), "months"),
                        },
                        {
                            "Metric": "Mean Monthly Charges ($)",
                            "False Positives (FP)": _fmt_val(fp_prof.get("mean_monthly_charges"), "usd"),
                            "False Negatives (FN)": _fmt_val(fn_prof.get("mean_monthly_charges"), "usd"),
                        },
                        {
                            "Metric": "% Month-to-Month",
                            "False Positives (FP)": _fmt_val(fp_prof.get("pct_month_to_month"), "pct"),
                            "False Negatives (FN)": _fmt_val(fn_prof.get("pct_month_to_month"), "pct"),
                        },
                        {
                            "Metric": "% Fiber Optic",
                            "False Positives (FP)": _fmt_val(fp_prof.get("pct_fiber_optic"), "pct"),
                            "False Negatives (FN)": _fmt_val(fn_prof.get("pct_fiber_optic"), "pct"),
                        },
                    ]
                )
                st.markdown("**FP vs. FN Profile Comparison (Holdout Test):**")
                st.dataframe(prof_cmp, width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # 5. Subgroup Fairness Disparity Audit (gender, SeniorCitizen, Partner, Dependents)
    # ------------------------------------------------------------------
    st.markdown("---")
    render_section_header(
        title="Responsible AI: Subgroup Fairness Disparity Audit",
        provenance_codes=["PREDICTION_CHURN_MODEL", "OBSERVED_IBM_PUBLIC"],
        subtitle="Audits True Positive Rate (TPR), False Positive Rate (FPR), and Selection Rate across protected/demographic attributes.",
    )
    fair = benchmarks.get("subgroup_fairness", {})
    if fair:
        flat_f = fair.get("flat_table", [])
        res_by_attr = fair.get("results_by_attribute", {})

        f_m1, f_m2, f_m3 = st.columns(3)
        f_m1.metric("Overall Max TPR Gap", f"{fair.get('overall_max_tpr_gap', 0)*100:.1f} pp")
        f_m2.metric("Overall Max FPR Gap", f"{fair.get('overall_max_fpr_gap', 0)*100:.1f} pp")
        f_m3.metric("K=500 Selection Cutoff", f"{fair.get('threshold_k500_used', 0):.3f}")

        if flat_f:
            f_df = pd.DataFrame(flat_f)
            f_df["Subgroup"] = f_df["attribute"] + ": " + f_df["group"]

            fig_fair = go.Figure()
            fig_fair.add_bar(
                x=f_df["Subgroup"],
                y=f_df["tpr"] * 100.0,
                name="True Positive Rate (TPR %)",
                marker_color=CRM_COLORS["teal"],
            )
            fig_fair.add_bar(
                x=f_df["Subgroup"],
                y=f_df["fpr"] * 100.0,
                name="False Positive Rate (FPR %)",
                marker_color=CRM_COLORS["rose"],
            )
            fig_fair.add_bar(
                x=f_df["Subgroup"],
                y=f_df["selection_rate"] * 100.0,
                name="Top-K Selection Rate (%)",
                marker_color=CRM_COLORS["indigo"],
            )
            style_plotly_fig(
                fig_fair,
                height=400,
                title="Subgroup Fairness Audit: TPR, FPR & Selection Rate",
                legend_horizontal=True,
                margin={"l": 60, "r": 25, "t": 55, "b": 120},
            )
            fig_fair.update_xaxes(tickangle=-20, automargin=True)
            fig_fair.update_layout(barmode="group", yaxis={"title": "Rate (%)", "ticksuffix": "%"})
            render_plotly(fig_fair)

            gap_rows = []
            for attr, details in res_by_attr.items():
                gap_rows.append(
                    {
                        "Attribute": attr,
                        "Max TPR Gap (pp)": round(float(details.get("max_tpr_gap", 0)) * 100, 2),
                        "Max FPR Gap (pp)": round(float(details.get("max_fpr_gap", 0)) * 100, 2),
                        "Selection Rate Gap (pp)": round(float(details.get("max_selection_rate_gap", 0)) * 100, 2),
                        "Demographic Parity Ratio": details.get("demographic_parity_ratio"),
                        "Governance Flag (>5 pp)": "Review Required" if details.get("disparity_alert_5pp") else "Within 5 pp Band",
                    }
                )
            st.dataframe(pd.DataFrame(gap_rows), width="stretch", hide_index=True)
            if fair.get("governance_note"):
                st.info(fair["governance_note"])

    # ------------------------------------------------------------------
    # 6. Explicit System Limitations, Leakage Guard & Non-Causality Disclosures
    # ------------------------------------------------------------------
    st.markdown("---")
    render_section_header(
        title="System Limitations, Point-in-Time Leakage Guard & Governance Disclosures",
        provenance_codes=["OBSERVED_IBM_PUBLIC", "SYNTHETIC_DOCUMENTED", "SIMULATED_SCENARIO_NON_CAUSAL"],
    )

    leak_audit = status_summary.get("leakage_guard_audit") or {}
    leak_totals = leak_audit.get("totals", {})
    leak_verif = leak_audit.get("post_filter_verification", {})
    ml_leak = benchmarks.get("leakage_guard_assertion", {})

    render_html(
        f"""
<div class="crm-card" style="font-size:0.88rem;line-height:1.68;color:#0F172A;">
<ol style="margin:0;padding-left:1.25rem;">
<li><strong>Point-in-Time Leakage Guard Audit (Verified):</strong> PySpark Silver ETL blocked <b>{leak_totals.get('total_leakage_dropped', '—')}</b> leakage-test rows (post-cutoff <code>event_date &gt; {html.escape(str(leak_audit.get('as_of_date', '2025-12-31')))}</code> and <code>Cancellation</code> tickets) with <b>{leak_verif.get('remaining_post_cutoff_rows', 0)}</b> post-cutoff and <b>{leak_verif.get('remaining_cancellation_rows', 0)}</b> cancellation rows remaining. ML feature matrix assertion verified <b>{ml_leak.get('feature_count_verified', '—')}</b> features with <b>0</b> forbidden columns.</li>
<li><strong>Snapshot &amp; Synthetic Telemetry Boundary:</strong> The observed IBM Telco base is a single cross-sectional snapshot (7,043 accounts, California fictional sample, no real PII). Multi-month usage, billing, support, and campaign tables are deterministically seeded (<code>seed=42</code>) synthetic augmentations derived strictly from non-target covariates.</li>
<li><strong>CLTV Estimate Proxy Limitation:</strong> <code>cltv_estimate_24m = MonthlyCharges x 24 x 0.70</code> is a transparent gross-margin proxy, not audited subscriber net-present-value.</li>
<li><strong>Human-in-the-Loop &amp; Fatigue Guardrails:</strong> No outreach message or billing credit executes autonomously. DNC opt-outs and accounts contacted within 30 days are deterministically excluded before ranking.</li>
<li><strong>Non-Causality Disclosure:</strong> Calibrated churn scores measure observational association, not causal treatment effect (CATE). Validate retention ROI with a randomized A/B holdout experiment (Tab 6).</li>
</ol>
</div>
"""
    )
    render_non_causal_banner()

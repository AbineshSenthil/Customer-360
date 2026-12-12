"""Tab 3: Capacity Planning, Guardrail-Filtered NBA Queue & Scenario Sensitivity.

Project 7 — Customer 360: Churn Prediction, Segmentation & Next-Best-Action (Group 7)
"""

from __future__ import annotations

import html
from typing import Any, Dict, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.data_access import (
    compute_capacity_curve,
    compute_capacity_queue,
    compute_scenario_sensitivity,
)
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
    filtered_df: pd.DataFrame,
    filters: Dict[str, Any],
    avail: Dict[str, Any],
    benchmarks: Optional[Dict[str, Any]],
) -> None:
    """Render Tab 3: Capacity Planning & Next-Best-Action Queue."""
    if render_missing_stage_notice(avail, require_stage2=True):
        return

    active_df = filtered_df if not filtered_df.empty else master_df
    if active_df.empty:
        st.info("No customers match the active sidebar filter selection.")
        return

    render_section_header(
        title="Capacity-Constrained Next-Best-Action (NBA) Operations Queue",
        provenance_codes=[
            "SYNTHETIC_DOCUMENTED",
            "ESTIMATE_CLTV_PROXY",
            "PREDICTION_CHURN_MODEL",
        ],
        subtitle="Dynamically rank contact-eligible subscribers within weekly outreach capacity K while enforcing DNC and 30-day cooldown guardrails.",
    )

    # ------------------------------------------------------------------
    # Interactive Capacity K & Ranking Strategy Controls
    # ------------------------------------------------------------------
    ctrl1, ctrl2, ctrl3 = st.columns([1.3, 1.3, 1.0])
    with ctrl1:
        local_k = st.slider(
            "Outreach Contact Capacity (K)",
            min_value=100,
            max_value=2000,
            value=int(filters.get("capacity_k", 500)),
            step=50,
            key="nba_tab_capacity_k",
        )
    with ctrl2:
        strategy_label = st.radio(
            "Prioritization Objective",
            options=["Expected 12m Value at Risk", "Highest Churn Risk"],
            horizontal=True,
            key="nba_strategy_radio",
        )
        strategy_key = (
            "expected_value" if strategy_label == "Expected 12m Value at Risk" else "churn_risk"
        )
    with ctrl3:
        exclude_monitor = st.checkbox(
            "Exclude 'Monitor Only' Accounts",
            value=True,
            help="Prevents spending agent capacity on low-risk Loyal Champions.",
        )

    queue_res = compute_capacity_queue(
        active_df,
        capacity=local_k,
        strategy=strategy_key,
        exclude_monitor_only=exclude_monitor,
    )
    q_df = queue_res["queue_df"]
    q_m = queue_res["queue_metrics"]

    # Headline Queue KPIs
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Queued Contacts", f"{queue_res['returned_count']:,}", f"Cap K = {local_k:,}")
    k2.metric(
        "Exp 12m Value at Risk",
        f"${q_m.get('total_expected_12m_value_at_risk', 0):,.0f}",
        f"Avg Risk: {(q_m.get('avg_churn_prob_calibrated') or 0)*100:.1f}%",
    )
    k3.metric(
        "Est. Action Cost",
        f"${q_m.get('total_estimated_action_cost', 0):,.0f}",
        f"${(q_m.get('total_estimated_action_cost', 0) / max(1, queue_res['returned_count'])):.1f}/acct",
    )
    k4.metric(
        f"Precision@{local_k} / Lift@{local_k}",
        f"{(q_m.get('precision_at_k') or 0)*100:.1f}% / {(q_m.get('lift_at_k') or 0):.2f}x"
        if q_m.get("precision_at_k") is not None
        else "—",
        f"Recall@K: {(q_m.get('recall_at_k') or 0)*100:.1f}%"
        if q_m.get("recall_at_k") is not None
        else None,
    )
    k5.metric(
        "Guardrail Violations",
        f"{queue_res['guardrail_violations']}",
        f"Suppressed: {queue_res['total_suppressed_count']:,} (DNC+CD)",
    )

    # ------------------------------------------------------------------
    # Precision@K / Recall@K / Lift@K Curve + Eligibility Suppression Funnel
    # ------------------------------------------------------------------
    col_curve, col_funnel = st.columns([1.15, 1.0])

    with col_curve:
        render_section_header(
            title="Operational Targeting Curve: Precision@K, Recall@K & Lift@K",
            provenance_codes=["PREDICTION_CHURN_MODEL", "OBSERVED_IBM_PUBLIC"],
            subtitle=f"Evaluated across K = 100..2,000 under `{strategy_label}` ranking (eligible actionable pool).",
        )
        curve_df = compute_capacity_curve(
            active_df,
            k_values=(100, 200, 300, 400, 500, 750, 1000, 1250, 1500, 2000),
            strategy=strategy_key,
            exclude_monitor_only=exclude_monitor,
        )
        if not curve_df.empty:
            fig_cap = go.Figure()
            fig_cap.add_trace(
                go.Scatter(
                    x=curve_df["K"],
                    y=curve_df["precision_at_k"] * 100.0,
                    name="Precision@K (%)",
                    mode="lines+markers",
                    line={"color": CRM_COLORS["indigo"], "width": 2.6},
                )
            )
            fig_cap.add_trace(
                go.Scatter(
                    x=curve_df["K"],
                    y=curve_df["recall_at_k"] * 100.0,
                    name="Recall@K (%)",
                    mode="lines+markers",
                    line={"color": CRM_COLORS["teal"], "width": 2.6},
                )
            )
            fig_cap.add_trace(
                go.Scatter(
                    x=curve_df["K"],
                    y=curve_df["lift_at_k"],
                    name="Lift@K (x)",
                    yaxis="y2",
                    mode="lines+markers",
                    line={"color": CRM_COLORS["rose"], "width": 2.2, "dash": "dot"},
                )
            )
            fig_cap.add_vline(
                x=local_k,
                line_width=1.8,
                line_dash="dash",
                line_color=CRM_COLORS["navy"],
                annotation_text=f"K={local_k}",
                annotation_position="top right",
                annotation_font={"color": "#0F172A", "size": 11},
            )
            style_plotly_fig(
                fig_cap,
                height=390,
                legend_horizontal=True,
                margin={"l": 60, "r": 65, "t": 38, "b": 85},
            )
            fig_cap.update_layout(
                xaxis={"title": "Contact Capacity (K)"},
                yaxis={"title": "Precision / Recall (%)", "ticksuffix": "%", "range": [0, 105]},
                yaxis2={
                    "title": {"text": "Lift over Random (x)", "font": {"color": "#0F172A", "size": 12}},
                    "tickfont": {"color": "#334155", "size": 11},
                    "overlaying": "y",
                    "side": "right",
                    "ticksuffix": "x",
                    "showgrid": False,
                },
            )
            render_plotly(fig_cap)

    with col_funnel:
        render_section_header(
            title="Eligibility & Fatigue Guardrail Funnel",
            provenance_codes=["SYNTHETIC_DOCUMENTED"],
            subtitle="Hard policy gates exclude DNC opt-outs and 30-day cooldown accounts before ranking.",
        )
        tot = queue_res["total_population"]
        after_dnc = tot - queue_res["dnc_suppressed_count"]
        after_cd = after_dnc - queue_res["cooldown_suppressed_count"]
        actionable_pool = queue_res["eligible_pool_count"]
        selected_k = queue_res["returned_count"]

        fig_fun = go.Figure(
            go.Funnel(
                y=[
                    "1. Portfolio Scope",
                    "2. Pass DNC Gate",
                    "3. Pass 30d Cooldown",
                    "4. Actionable Pool",
                    f"5. Top-{local_k} Queue",
                ],
                x=[tot, after_dnc, after_cd, actionable_pool, selected_k],
                textinfo="value+percent initial",
                textfont={"size": 11.5, "color": "#FFFFFF"},
                outsidetextfont={"size": 11, "color": "#0F172A"},
                connector={"line": {"color": "#CBD5E1", "width": 1.2}},
                marker={
                    "color": [
                        CRM_COLORS["slate"],
                        CRM_COLORS["blue"],
                        CRM_COLORS["teal"],
                        CRM_COLORS["amber"],
                        CRM_COLORS["rose"],
                    ]
                },
            )
        )
        style_plotly_fig(
            fig_fun,
            height=390,
            legend_horizontal=False,
            margin={"l": 155, "r": 45, "t": 35, "b": 40},
        )
        fig_fun.update_yaxes(automargin=True)
        render_plotly(fig_fun)

    # ------------------------------------------------------------------
    # Ranked Eligible Worklist Table + 1-Click CSV Export
    # ------------------------------------------------------------------
    render_section_header(
        title=f"Prioritized Outreach Worklist (Top {queue_res['returned_count']:,} Eligible Accounts)",
        provenance_codes=["PREDICTION_CHURN_MODEL", "ESTIMATE_CLTV_PROXY"],
        subtitle="Zero DNC or 30-day cooldown accounts included. Export directly to CRM dialer / email orchestration.",
    )

    if not q_df.empty:
        display_cols = [
            c
            for c in (
                "queue_rank",
                "customer_id_display",
                "customer_id",
                "segment_name",
                "value_tier",
                "risk_band",
                "Contract",
                "MonthlyCharges",
                "churn_prob_calibrated",
                "expected_12m_value_at_risk",
                "recommended_action",
                "action_channel",
                "estimated_action_cost",
                "top_risk_driver",
            )
            if c in q_df.columns
        ]
        view_df = q_df[display_cols].copy()
        csv_bytes = view_df.to_csv(index=False).encode("utf-8")

        exp_c1, exp_c2 = st.columns([3.0, 1.0])
        with exp_c1:
            if "recommended_action" in q_df.columns:
                action_mix = (
                    q_df.groupby("recommended_action", as_index=False)
                    .agg(accounts=("customer_id", "count"), est_cost=("estimated_action_cost", "sum"))
                    .sort_values("accounts", ascending=False)
                )
                mix_str = " &nbsp;|&nbsp; ".join(
                    f"<b>{html.escape(str(r['recommended_action']))}</b>: {int(r['accounts']):,}"
                    for _, r in action_mix.head(4).iterrows()
                )
                render_html(
                    f"<div style='font-size:0.83rem;color:#0F172A;padding-top:0.35rem;'>{mix_str}</div>"
                )
        with exp_c2:
            st.download_button(
                label=f"Export Top-{queue_res['returned_count']} CSV",
                data=csv_bytes,
                file_name=f"customer360_nba_worklist_K{local_k}_{strategy_key}.csv",
                mime="text/csv",
                type="primary",
                width="stretch",
            )

        st.dataframe(
            view_df,
            width="stretch",
            hide_index=True,
            height=340,
            column_config={
                "queue_rank": st.column_config.NumberColumn("Rank", format="%d"),
                "MonthlyCharges": st.column_config.NumberColumn("MRR ($)", format="$%.2f"),
                "churn_prob_calibrated": st.column_config.ProgressColumn(
                    "Churn Risk", min_value=0.0, max_value=1.0, format="%.1%"
                ),
                "expected_12m_value_at_risk": st.column_config.NumberColumn(
                    "Exp 12m VaR ($)", format="$%,.0f"
                ),
                "estimated_action_cost": st.column_config.NumberColumn(
                    "Est. Cost ($)", format="$%.0f"
                ),
            },
        )
    else:
        st.info("No eligible actionable accounts remain under the current filters.")

    # ------------------------------------------------------------------
    # Simulated Retained-Value Scenario Sensitivity Tool (Non-Causal)
    # ------------------------------------------------------------------
    st.markdown("---")
    render_section_header(
        title="Simulated Retained-Value Scenario Sensitivity Tool",
        provenance_codes=["SIMULATED_SCENARIO_NON_CAUSAL", "ESTIMATE_CLTV_PROXY"],
        subtitle="Stress-test financial upside across hypothetical save rates (5%–35%) and campaign unit costs.",
    )
    render_non_causal_banner()

    sc1, sc2, sc3 = st.columns([1.2, 1.2, 0.9])
    with sc1:
        custom_save_pct = st.slider(
            "Custom Assumed Save Rate (%)",
            min_value=5,
            max_value=35,
            value=20,
            step=1,
            help="Hypothetical % of predicted churners retained if contacted.",
        )
    with sc2:
        use_custom_cost = st.checkbox("Override Policy Offer Unit Cost?", value=False)
        unit_cost_override = (
            st.slider(
                "Custom Unit Offer & Contact Cost ($ / account)",
                min_value=5,
                max_value=120,
                value=30,
                step=5,
            )
            if use_custom_cost
            else None
        )
    with sc3:
        st.metric(
            "Queue Expected 12m VaR",
            f"${q_m.get('total_expected_12m_value_at_risk', 0):,.0f}",
            f"{queue_res['returned_count']:,} contacts",
        )

    rates_to_eval = sorted(set([0.10, 0.20, 0.30, custom_save_pct / 100.0]))
    sens = compute_scenario_sensitivity(
        q_df,
        save_rates=rates_to_eval,
        offer_cost_override=float(unit_cost_override) if unit_cost_override is not None else None,
    )
    scen_df = pd.DataFrame(sens["scenarios"])

    if not scen_df.empty:
        col_sc_chart, col_sc_tbl = st.columns([1.15, 1.05])
        with col_sc_chart:
            max_gross = float(scen_df["gross_retained_12m_revenue"].max())
            fig_sc = go.Figure()
            fig_sc.add_bar(
                x=scen_df["assumed_save_rate_pct"],
                y=scen_df["gross_retained_12m_revenue"],
                name="Gross Retained 12m Rev ($)",
                marker_color=CRM_COLORS["teal"],
            )
            fig_sc.add_bar(
                x=scen_df["assumed_save_rate_pct"],
                y=scen_df["total_campaign_cost"],
                name="Total Campaign Cost ($)",
                marker_color=CRM_COLORS["slate"],
            )
            fig_sc.add_bar(
                x=scen_df["assumed_save_rate_pct"],
                y=scen_df["net_retained_12m_revenue"],
                name="Net Retained 12m Rev ($)",
                marker_color=CRM_COLORS["orange"],
            )
            style_plotly_fig(
                fig_sc,
                height=360,
                title="Non-Causal Retained-Value Sensitivity Across Save Rates",
                legend_horizontal=True,
                margin={"l": 70, "r": 30, "t": 58, "b": 85},
            )
            fig_sc.update_layout(
                barmode="group",
                xaxis={"title": "Assumed Save Rate (Hypothetical — Non-Causal)"},
                yaxis={"title": "USD ($)", "tickprefix": "$", "range": [min(0, float(scen_df["net_retained_12m_revenue"].min()) * 1.15), max_gross * 1.18]},
            )
            render_plotly(fig_sc)

        with col_sc_tbl:
            tbl = scen_df[
                [
                    "assumed_save_rate_pct",
                    "expected_customers_saved",
                    "total_campaign_cost",
                    "gross_retained_12m_revenue",
                    "net_retained_12m_revenue",
                    "net_retained_24m_cltv",
                    "implied_roi_12m",
                ]
            ].copy()
            tbl.columns = [
                "Save Rate",
                "Est. Saved",
                "Cost ($)",
                "Gross 12m ($)",
                "Net 12m ($)",
                "Net 24m CLTV ($)",
                "Implied ROI (x)",
            ]
            st.dataframe(tbl, width="stretch", hide_index=True, height=260)
            st.caption(f"Cost Basis: {sens.get('cost_basis', 'Policy-assigned')} | Provenance: `SIMULATED_SCENARIO_NON_CAUSAL`")

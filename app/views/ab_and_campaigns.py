"""Tab 6: A/B Experiment Designer (Stretch Goal) & Live CRM Campaign Outcome Tracker.

Project 7 — Customer 360: Churn Prediction, Segmentation & Next-Best-Action (Group 7)
"""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.data_access import (
    ALLOWED_OUTCOME_STATUSES,
    get_campaign_outcomes_summary,
    list_campaign_outcomes,
)
from app.views.shared import (
    CRM_COLORS,
    SEGMENT_ORDER,
    render_html,
    render_missing_stage_notice,
    render_plotly,
    render_section_header,
    style_plotly_fig,
)
from src.nba.ab_experiment_designer import (
    assign_stratified_ab_groups,
    build_power_curve,
    build_power_vs_sample_curve,
    compute_achieved_power,
    minimum_detectable_effect,
    required_sample_size_per_arm,
)


def render(
    master_df: pd.DataFrame,
    filtered_df: pd.DataFrame,
    filters: Dict[str, Any],
    avail: Dict[str, Any],
) -> None:
    """Render Tab 6: A/B Experiment Designer & Live CRM Campaign Tracker."""
    # ==================================================================
    # PART A: A/B RETENTION EXPERIMENT DESIGNER (STRETCH GOAL)
    # ==================================================================
    render_section_header(
        title="A/B Retention Experiment Power, MDE & Stratified Randomization Designer",
        provenance_codes=["PREDICTION_CHURN_MODEL", "OBSERVED_IBM_PUBLIC"],
        subtitle=(
            "Powered by `statsmodels.stats.power.NormalIndPower` (two-proportion z-test). "
            "Size a statistically valid Treatment vs. Control holdout test before claiming causal uplift."
        ),
    )

    active_df = filtered_df if not filtered_df.empty else master_df
    eligible_actionable = pd.DataFrame()
    if not active_df.empty:
        mask = pd.Series(True, index=active_df.index)
        if "is_contact_eligible" in active_df.columns:
            mask &= active_df["is_contact_eligible"].astype(bool)
        if "dnc_flag" in active_df.columns:
            mask &= pd.to_numeric(active_df["dnc_flag"], errors="coerce").fillna(0).astype(int) == 0
        if "days_since_last_contact" in active_df.columns:
            mask &= pd.to_numeric(active_df["days_since_last_contact"], errors="coerce").fillna(999) > 30
        if "recommended_action" in active_df.columns:
            mask &= ~active_df["recommended_action"].astype(str).str.contains("Monitor Only", case=False, na=False)
        eligible_actionable = active_df.loc[mask].copy()

    seg_options = ["All Eligible Actionable Accounts"]
    if not eligible_actionable.empty and "segment_name" in eligible_actionable.columns:
        present_segs = [
            s for s in SEGMENT_ORDER if s in eligible_actionable["segment_name"].astype(str).unique()
        ]
        seg_options.extend(present_segs)

    c_ab1, c_ab2, c_ab3, c_ab4 = st.columns([1.3, 1.0, 1.0, 1.0])
    with c_ab1:
        exp_scope = st.selectbox("Experiment Target Population", options=seg_options, index=0)
    if exp_scope != "All Eligible Actionable Accounts" and not eligible_actionable.empty:
        exp_pool = eligible_actionable.loc[eligible_actionable["segment_name"] == exp_scope].copy()
    else:
        exp_pool = eligible_actionable.copy()

    pool_n = len(exp_pool)
    default_base_churn = (
        float(exp_pool["churn_prob_calibrated"].mean())
        if (pool_n > 0 and "churn_prob_calibrated" in exp_pool.columns)
        else (
            float(exp_pool["churn_label"].mean())
            if (pool_n > 0 and "churn_label" in exp_pool.columns)
            else 0.265
        )
    )
    default_base_churn = max(0.05, min(0.85, round(default_base_churn, 3)))

    with c_ab2:
        baseline_churn_pct = st.slider(
            "Baseline Control Churn Rate (%)",
            min_value=5.0,
            max_value=80.0,
            value=round(default_base_churn * 100.0, 1),
            step=0.5,
        )
    with c_ab3:
        max_mde_pp = max(2.0, min(20.0, round(baseline_churn_pct - 1.0, 1)))
        mde_pp = st.slider(
            "Target Absolute MDE (pp reduction)",
            min_value=1.0,
            max_value=float(max_mde_pp),
            value=min(5.0, float(max_mde_pp)),
            step=0.5,
            help="Smallest absolute churn-rate reduction (in percentage points) you want to detect reliably.",
        )
    with c_ab4:
        alpha = st.selectbox("Significance Level (alpha)", options=[0.01, 0.05, 0.10], index=1)

    c_ab5, c_ab6, c_ab7 = st.columns([1.0, 1.0, 1.0])
    with c_ab5:
        target_power = st.slider("Target Power (1 - beta)", min_value=0.70, max_value=0.95, value=0.80, step=0.05)
    with c_ab6:
        treat_share = st.slider("Treatment Arm Allocation", min_value=0.30, max_value=0.70, value=0.50, step=0.05)
    with c_ab7:
        ab_seed = st.number_input("Randomization Seed", min_value=1, max_value=99999, value=42, step=1)

    p0 = baseline_churn_pct / 100.0
    mde_abs = mde_pp / 100.0
    ratio = treat_share / (1.0 - treat_share)

    try:
        n_ctrl_req = required_sample_size_per_arm(
            baseline_churn_rate=p0,
            mde_abs=mde_abs,
            alpha=float(alpha),
            power=float(target_power),
            ratio=ratio,
        )
        n_treat_req = int(round(n_ctrl_req * ratio))
        total_req = n_ctrl_req + n_treat_req

        pool_ctrl = max(2, int(pool_n * (1.0 - treat_share)))
        mde_at_pool = (
            minimum_detectable_effect(
                baseline_churn_rate=p0,
                n_per_arm=pool_ctrl,
                alpha=float(alpha),
                power=float(target_power),
                ratio=ratio,
            )
            if pool_n >= 10
            else None
        )
        pwr_at_pool = (
            compute_achieved_power(
                baseline_churn_rate=p0,
                mde_abs=mde_abs,
                n_per_arm=pool_ctrl,
                alpha=float(alpha),
                ratio=ratio,
            )
            if pool_n >= 10
            else None
        )

        # Headline Power Metrics
        pm1, pm2, pm3, pm4, pm5 = st.columns(5)
        pm1.metric("Required Control Arm (n0)", f"{n_ctrl_req:,}")
        pm2.metric("Required Treatment Arm (n1)", f"{n_treat_req:,}")
        pm3.metric("Total Required Sample", f"{total_req:,}", f"Target p1 = {(p0 - mde_abs)*100:.1f}%")
        pm4.metric("Available Eligible Pool", f"{pool_n:,}", f"{'FEASIBLE' if pool_n >= total_req else 'UNDERPOWERED'}")
        pm5.metric(
            f"Achievable MDE @ {int(target_power*100)}% Power",
            f"{mde_at_pool*100:.2f} pp" if mde_at_pool is not None else "—",
            f"Power @ {mde_pp:.1f}pp: {pwr_at_pool*100:.1f}%" if pwr_at_pool is not None else None,
        )

        if pool_n > 0 and pool_n < total_req:
            st.warning(
                f"Feasibility Alert: Detecting a **{mde_pp:.1f} pp** churn reduction at {int(target_power*100)}% power "
                f"requires **{total_req:,}** eligible accounts, but `{exp_scope}` has **{pool_n:,}**. "
                f"With the current pool, you can detect an MDE of **{mde_at_pool*100:.2f} pp** "
                f"(achieved power for {mde_pp:.1f} pp is **{(pwr_at_pool or 0)*100:.1f}%**)."
            )
        elif pool_n >= total_req and pool_n > 0:
            st.success(
                f"Feasibility Check PASSED: `{exp_scope}` has **{pool_n:,}** eligible accounts, "
                f"exceeding the **{total_req:,}** total required for {int(target_power*100)}% power at **{mde_pp:.1f} pp** MDE."
            )

        # Power & Sample Size Charts
        ch1, ch2 = st.columns(2)
        with ch1:
            mde_curve = build_power_curve(
                baseline_churn_rate=p0,
                alpha=float(alpha),
                power=float(target_power),
                ratio=ratio,
                available_eligible_pool=pool_n if pool_n > 0 else None,
            )
            if not mde_curve.empty:
                fig_mde = go.Figure()
                fig_mde.add_trace(
                    go.Scatter(
                        x=mde_curve["mde_pct_points"],
                        y=mde_curve["required_total_n"],
                        name="Required Total Sample (T + C)",
                        mode="lines+markers",
                        line={"color": CRM_COLORS["indigo"], "width": 2.6},
                        marker={"size": 7},
                    )
                )
                if pool_n > 0:
                    fig_mde.add_hline(
                        y=pool_n,
                        line_dash="dash",
                        line_color=CRM_COLORS["teal"],
                        annotation_text=f"Eligible Pool ({pool_n:,})",
                        annotation_position="top right",
                        annotation_font={"color": "#0F766E", "size": 11},
                    )
                style_plotly_fig(
                    fig_mde,
                    height=355,
                    title="Required Total Sample Size vs. Target MDE",
                    legend_horizontal=True,
                    margin={"l": 72, "r": 32, "t": 56, "b": 85},
                )
                fig_mde.update_xaxes(title="Minimum Detectable Effect (pp churn reduction)")
                fig_mde.update_yaxes(title="Required Total Accounts")
                render_plotly(fig_mde)

        with ch2:
            n_grid = sorted(
                set([100, 200, 300, 500, 750, 1000, 1500, 2000, 3000, max(50, pool_ctrl)])
            )
            pwr_curve = build_power_vs_sample_curve(
                baseline_churn_rate=p0,
                mde_abs=mde_abs,
                n_per_arm_values=n_grid,
                alpha=float(alpha),
                ratio=ratio,
            )
            fig_pwr = go.Figure()
            fig_pwr.add_trace(
                go.Scatter(
                    x=pwr_curve["n_per_arm"],
                    y=pwr_curve["achieved_power"] * 100.0,
                    name=f"Achieved Power (MDE={mde_pp:.1f} pp)",
                    mode="lines+markers",
                    line={"color": CRM_COLORS["rose"], "width": 2.6},
                )
            )
            fig_pwr.add_hline(
                y=target_power * 100.0,
                line_dash="dash",
                line_color=CRM_COLORS["navy"],
                annotation_text=f"Target Power ({int(target_power*100)}%)",
                annotation_position="bottom right",
                annotation_font={"color": "#0F172A", "size": 11},
            )
            if pool_n >= 10:
                fig_pwr.add_vline(
                    x=pool_ctrl,
                    line_dash="dot",
                    line_color=CRM_COLORS["teal"],
                    annotation_text=f"Pool Ctrl ({pool_ctrl:,})",
                    annotation_position="top right",
                    annotation_font={"color": "#0F766E", "size": 11},
                )
            style_plotly_fig(
                fig_pwr,
                height=355,
                title="Statistical Power Curve vs. Control Arm Size",
                legend_horizontal=True,
                margin={"l": 62, "r": 32, "t": 56, "b": 85},
            )
            fig_pwr.update_xaxes(title="Control Arm Sample Size (n0)")
            fig_pwr.update_yaxes(title="Statistical Power (%)", ticksuffix="%", range=[0, 108])
            render_plotly(fig_pwr)

    except Exception as exc:
        st.error(f"Could not compute statistical power parameters: {exc}")

    # ------------------------------------------------------------------
    # Stratified Treatment / Control Randomization + 1-Click CSV Download
    # ------------------------------------------------------------------
    if not exp_pool.empty:
        st.markdown("#### Stratified Treatment / Control Randomization & Balance Check")
        assigned_df, balance = assign_stratified_ab_groups(
            eligible_df=exp_pool,
            segment_col="segment_name" if "segment_name" in exp_pool.columns else "Contract",
            treatment_ratio=float(treat_share),
            seed=int(ab_seed),
        )

        export_cols = [
            c
            for c in (
                "customer_id",
                "customer_id_display",
                "segment_name",
                "value_tier",
                "risk_band",
                "Contract",
                "MonthlyCharges",
                "churn_prob_calibrated",
                "recommended_action",
                "action_channel",
                "ab_group",
                "treatment_flag",
                "randomization_seed",
            )
            if c in assigned_df.columns
        ]
        ab_csv = assigned_df[export_cols].to_csv(index=False).encode("utf-8")

        rb1, rb2, rb3 = st.columns([1.2, 1.2, 1.0])
        with rb1:
            bal_ok = balance.get("overall_balance_passed", False)
            st.metric(
                "Stratified Balance Verification",
                "PASSED (SMD < 0.10)" if bal_ok else "CHECK SMD",
                f"Max |SMD| = {balance.get('max_abs_smd', 0):.4f} | Min Chi2 p = {balance.get('min_chi2_p_value', 1):.3f}",
            )
        with rb2:
            st.metric(
                "Randomized Split",
                f"{balance.get('n_treatment', 0):,} Treat / {balance.get('n_control', 0):,} Ctrl",
                f"Actual Treatment Share: {balance.get('actual_treatment_ratio', 0)*100:.1f}% (0 DNC/CD)",
            )
        with rb3:
            render_html("<div style='height:0.65rem;'></div>")
            st.download_button(
                label="Download Stratified A/B Assignment CSV",
                data=ab_csv,
                file_name=f"customer360_ab_randomization_seed{int(ab_seed)}.csv",
                mime="text/csv",
                type="primary",
                width="stretch",
            )

        with st.expander("View Covariate Balance Audit (Numeric SMD & Stratum Allocation)"):
            b_c1, b_c2 = st.columns(2)
            with b_c1:
                st.markdown("**Numeric Covariate Balance (SMD < 0.10 target):**")
                if balance.get("numeric_balance"):
                    st.dataframe(pd.DataFrame(balance["numeric_balance"]), width="stretch", hide_index=True)
            with b_c2:
                st.markdown("**Stratum Allocation (Treatment vs. Control):**")
                if balance.get("strata_allocation"):
                    st.dataframe(pd.DataFrame(balance["strata_allocation"]), width="stretch", hide_index=True)
    else:
        render_missing_stage_notice(avail, require_stage2=True)

    # ==================================================================
    # PART B: LIVE CRM CAMPAIGN OUTCOME TRACKER (SQLITE OBSERVED LOG)
    # ==================================================================
    st.markdown("---")
    render_section_header(
        title="Live CRM Campaign Outcome Tracker (SQLite `campaign_outcomes`)",
        provenance_codes=["OBSERVED_CRM_LOG"],
        subtitle=(
            "Tracks live retention agent outreach dispositions logged via Tab 2 or FastAPI `POST /campaigns/outcomes`. "
            "Strictly separated from historical synthetic campaign touches (`SYNTHETIC_DOCUMENTED`)."
        ),
    )

    summary = get_campaign_outcomes_summary()
    o1, o2, o3, o4, o5 = st.columns(5)
    o1.metric("Total Live Outcomes Logged", f"{summary['total_logged']:,}")
    o2.metric("Unique Customers Contacted", f"{summary['unique_customers_contacted']:,}")
    o3.metric("Contacted - Retained", f"{summary['retained_count']:,}")
    o4.metric("Contacted - Declined", f"{summary['declined_count']:,}")
    o5.metric(
        "Observed Save Rate (Decided)",
        f"{summary['observed_retention_rate_decided']*100:.1f}%"
        if summary["observed_retention_rate_decided"] is not None
        else "—",
        "Live CRM Log (Not Synthetic)",
    )

    f_col1, f_col2 = st.columns([1.2, 1.2])
    with f_col1:
        status_filter = st.selectbox(
            "Filter Logged Outcomes by Status",
            options=["All Statuses", *ALLOWED_OUTCOME_STATUSES],
            index=0,
        )
    with f_col2:
        agent_filter = st.text_input("Filter by Agent Name", placeholder="Optional substring match")

    outcomes = list_campaign_outcomes(
        outcome_status=None if status_filter == "All Statuses" else status_filter,
        agent_name=agent_filter.strip() or None,
        limit=500,
    )

    if outcomes:
        out_df = pd.DataFrame(outcomes)
        ch_o1, ch_o2 = st.columns([1.0, 1.35])

        with ch_o1:
            st_counts = (
                out_df.groupby("outcome_status", as_index=False)
                .size()
                .rename(columns={"size": "count"})
                .sort_values("count", ascending=False)
            )
            max_cnt = int(st_counts["count"].max()) if not st_counts.empty else 5
            fig_o = go.Figure(
                go.Bar(
                    x=st_counts["outcome_status"],
                    y=st_counts["count"],
                    marker_color=CRM_COLORS["blue"],
                    text=st_counts["count"],
                    textposition="outside",
                    textfont={"color": "#0F172A", "size": 11},
                    cliponaxis=False,
                )
            )
            style_plotly_fig(
                fig_o,
                height=340,
                title="Live Disposition Breakdown (OBSERVED_CRM_LOG)",
                legend_horizontal=False,
                margin={"l": 60, "r": 25, "t": 55, "b": 85},
            )
            fig_o.update_xaxes(tickangle=-18, automargin=True)
            fig_o.update_yaxes(title="Logged Outcomes", range=[0, max(2, max_cnt * 1.25)])
            render_plotly(fig_o)

        with ch_o2:
            disp_cols = [
                "outcome_id",
                "logged_at",
                "customer_id",
                "agent_name",
                "action_taken",
                "channel",
                "outcome_status",
                "churn_prob_at_contact",
                "segment_at_contact",
                "notes",
                "data_provenance",
            ]
            disp_out = out_df[[c for c in disp_cols if c in out_df.columns]].copy()
            st.dataframe(disp_out, width="stretch", hide_index=True, height=300)

            st.download_button(
                label="Export Live CRM Outcomes CSV",
                data=disp_out.to_csv(index=False).encode("utf-8"),
                file_name="customer360_live_campaign_outcomes.csv",
                mime="text/csv",
            )
    else:
        st.info(
            "No live CRM outcomes logged yet in SQLite `campaign_outcomes`. "
            "Open **Tab 2 (Customer 360 & Agent Console)** or POST to `/campaigns/outcomes` to log your first retention disposition — "
            "it will appear here immediately."
        )

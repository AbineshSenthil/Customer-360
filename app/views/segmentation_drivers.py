"""Tab 4: Customer Segmentation & Churn Drivers (Business Questions Q1–Q4).

Project 7 — Customer 360: Churn Prediction, Segmentation & Next-Best-Action (Group 7)
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.views.shared import (
    CRM_COLORS,
    SEGMENT_COLORS,
    SEGMENT_ORDER,
    TENURE_ORDER,
    render_missing_stage_notice,
    render_plotly,
    render_section_header,
    style_plotly_fig,
)


def _driver_bar_fig(
    df: pd.DataFrame,
    col: str,
    title: str,
    order: list[str] | None = None,
    tick_angle: int = 0,
) -> go.Figure:
    agg = (
        df.groupby(col, as_index=False)
        .agg(
            customers=("customer_id", "count"),
            churn_rate=("churn_label", "mean"),
            avg_mrr=("MonthlyCharges", "mean"),
        )
    )
    agg[col] = agg[col].astype(str)
    if order:
        agg["_ord"] = agg[col].map({v: i for i, v in enumerate(order)}).fillna(99)
        agg = agg.sort_values("_ord")
    else:
        agg = agg.sort_values("churn_rate", ascending=False)

    max_pct = float(agg["churn_rate"].max()) * 100.0 if not agg.empty else 50.0

    fig = go.Figure()
    fig.add_bar(
        x=agg[col],
        y=agg["churn_rate"] * 100.0,
        marker_color=[
            CRM_COLORS["rose"] if r >= 0.35 else CRM_COLORS["amber"] if r >= 0.20 else CRM_COLORS["teal"]
            for r in agg["churn_rate"]
        ],
        text=[f"{r*100:.1f}%<br>(n={n:,})" for r, n in zip(agg["churn_rate"], agg["customers"])],
        textposition="outside",
        textfont={"color": "#0F172A", "size": 10.5},
        cliponaxis=False,
        hovertemplate="<b>%{x}</b><br>Observed Churn Rate: %{y:.1f}%<extra></extra>",
    )
    style_plotly_fig(
        fig,
        height=335,
        title=title,
        legend_horizontal=False,
        margin={"l": 60, "r": 28, "t": 58, "b": 72 if tick_angle else 52},
    )
    fig.update_yaxes(
        title="Observed Churn Rate (%)",
        ticksuffix="%",
        range=[0, min(108, max(58, max_pct * 1.38))],
    )
    fig.update_xaxes(title="", tickangle=tick_angle, automargin=True)
    return fig


def render(
    master_df: pd.DataFrame,
    filtered_df: pd.DataFrame,
    filters: Dict[str, Any],
    avail: Dict[str, Any],
    kmeans_diag: Optional[Dict[str, Any]],
) -> None:
    """Render Tab 4: Segmentation & Churn Drivers (Q1–Q4)."""
    if render_missing_stage_notice(avail, require_stage2=False):
        return

    active_df = filtered_df if not filtered_df.empty else master_df
    if active_df.empty:
        st.info("No customers match the active sidebar filter selection.")
        return

    # ------------------------------------------------------------------
    # 1. Transparent Value x Risk 6-Segment Comparison
    # ------------------------------------------------------------------
    render_section_header(
        title="Transparent Value x Risk Policy Segments (6 Operational Tiers)",
        provenance_codes=["ESTIMATE_CLTV_PROXY", "PREDICTION_CHURN_MODEL", "OBSERVED_IBM_PUBLIC"],
        subtitle="Policy segments govern all retention budgeting and Next-Best-Action queues (30/40/30 Value Tiers x Calibrated Risk Bands).",
    )

    if "segment_name" in active_df.columns:
        seg_df = (
            active_df.groupby("segment_name", as_index=False)
            .agg(
                customers=("customer_id", "count"),
                obs_churn_rate=("churn_label", "mean"),
                mean_pred_risk=("churn_prob_calibrated", "mean"),
                avg_mrr=("MonthlyCharges", "mean"),
                avg_cltv_24m=("cltv_estimate_24m", "mean"),
                exp_12m_var=("expected_12m_value_at_risk", "sum"),
                eligible_rate=("is_contact_eligible", "mean"),
            )
        )
        seg_df["_ord"] = seg_df["segment_name"].map({s: i for i, s in enumerate(SEGMENT_ORDER)}).fillna(99)
        seg_df = seg_df.sort_values("_ord").drop(columns=["_ord"])

        c_seg1, c_seg2 = st.columns([1.15, 1.05])
        with c_seg1:
            max_var = float(seg_df["exp_12m_var"].max()) if not seg_df.empty else 500000.0
            fig_seg = go.Figure()
            fig_seg.add_bar(
                x=seg_df["segment_name"],
                y=seg_df["exp_12m_var"],
                name="Expected 12m Value at Risk ($)",
                marker_color=[SEGMENT_COLORS.get(s, CRM_COLORS["blue"]) for s in seg_df["segment_name"]],
                text=[f"${v/1000:,.0f}k" for v in seg_df["exp_12m_var"]],
                textposition="outside",
                textfont={"color": "#0F172A", "size": 10.5},
                cliponaxis=False,
            )
            fig_seg.add_trace(
                go.Scatter(
                    x=seg_df["segment_name"],
                    y=seg_df["obs_churn_rate"] * 100.0,
                    name="Observed Churn Rate (%)",
                    yaxis="y2",
                    mode="lines+markers",
                    line={"color": CRM_COLORS["navy"], "width": 2.4},
                    marker={"size": 8},
                )
            )
            style_plotly_fig(
                fig_seg,
                height=390,
                title="Expected 12m Revenue at Risk & Observed Churn by Segment",
                legend_horizontal=True,
                margin={"l": 72, "r": 65, "t": 58, "b": 105},
            )
            fig_seg.update_xaxes(tickangle=-18, automargin=True)
            fig_seg.update_layout(
                yaxis={"title": "Expected 12m VaR ($)", "tickprefix": "$", "range": [0, max_var * 1.24]},
                yaxis2={
                    "title": {"text": "Observed Churn (%)", "font": {"color": "#0F172A", "size": 12}},
                    "tickfont": {"color": "#334155", "size": 11},
                    "overlaying": "y",
                    "side": "right",
                    "ticksuffix": "%",
                    "range": [0, 92],
                    "showgrid": False,
                },
            )
            render_plotly(fig_seg)

        with c_seg2:
            disp = seg_df.copy()
            disp["obs_churn_rate"] = (disp["obs_churn_rate"] * 100).round(1)
            disp["mean_pred_risk"] = (disp["mean_pred_risk"] * 100).round(1)
            disp["eligible_rate"] = (disp["eligible_rate"] * 100).round(1)
            disp.columns = [
                "Segment",
                "Customers",
                "Obs Churn (%)",
                "Pred Risk (%)",
                "Avg MRR ($)",
                "Avg 24m CLTV ($)",
                "Exp 12m VaR ($)",
                "Eligible (%)",
            ]
            st.dataframe(
                disp,
                width="stretch",
                hide_index=True,
                height=300,
                column_config={
                    "Customers": st.column_config.NumberColumn(format="%d"),
                    "Avg MRR ($)": st.column_config.NumberColumn(format="$%.2f"),
                    "Avg 24m CLTV ($)": st.column_config.NumberColumn(format="$%,.0f"),
                    "Exp 12m VaR ($)": st.column_config.NumberColumn(format="$%,.0f"),
                },
            )
    else:
        st.info("Run Stage 2 (`src.nba.segmentation_and_policy`) to populate the 6 Value x Risk segments.")

    # ------------------------------------------------------------------
    # 2. Tenure Hazard Curve (Observed Lifecycle Risk)
    # ------------------------------------------------------------------
    st.markdown("---")
    render_section_header(
        title="Customer Lifecycle & Tenure Hazard Analysis",
        provenance_codes=["OBSERVED_IBM_PUBLIC"],
        subtitle="Churn risk is front-loaded in the first 12 months and drops steeply once subscribers cross 24+ months of tenure.",
    )

    c_ten1, c_ten2 = st.columns([1.0, 1.2])
    with c_ten1:
        if "tenure_band" in active_df.columns:
            render_plotly(
                _driver_bar_fig(active_df, "tenure_band", "Observed Churn Rate by Tenure Cohort", order=TENURE_ORDER)
            )

    with c_ten2:
        if "tenure" in active_df.columns:
            t_df = active_df.copy()
            t_df["tenure_bin_6m"] = (pd.to_numeric(t_df["tenure"], errors="coerce").fillna(0) // 6 * 6).astype(int)
            haz = (
                t_df.groupby("tenure_bin_6m", as_index=False)
                .agg(
                    customers=("customer_id", "count"),
                    obs_churn=("churn_label", "mean"),
                    pred_churn=("churn_prob_calibrated", "mean")
                    if "churn_prob_calibrated" in t_df.columns
                    else ("churn_label", "mean"),
                )
                .sort_values("tenure_bin_6m")
            )
            fig_haz = go.Figure()
            fig_haz.add_bar(
                x=haz["tenure_bin_6m"],
                y=haz["customers"],
                name="Customer Volume",
                marker_color="#CBD5E1",
                opacity=0.6,
                yaxis="y2",
            )
            fig_haz.add_trace(
                go.Scatter(
                    x=haz["tenure_bin_6m"],
                    y=haz["obs_churn"] * 100.0,
                    name="Observed Churn Rate (%)",
                    mode="lines+markers",
                    line={"color": CRM_COLORS["rose"], "width": 2.8},
                )
            )
            if "churn_prob_calibrated" in t_df.columns:
                fig_haz.add_trace(
                    go.Scatter(
                        x=haz["tenure_bin_6m"],
                        y=haz["pred_churn"] * 100.0,
                        name="Mean Calibrated Pred (%)",
                        mode="lines",
                        line={"color": CRM_COLORS["indigo"], "width": 2.2, "dash": "dash"},
                    )
                )
            style_plotly_fig(
                fig_haz,
                height=350,
                title="6-Month Tenure Hazard Curve (Observed vs. Calibrated)",
                legend_horizontal=True,
                margin={"l": 60, "r": 65, "t": 58, "b": 85},
            )
            fig_haz.update_layout(
                xaxis={"title": "Tenure Bucket Start (Months)"},
                yaxis={"title": "Churn Probability (%)", "ticksuffix": "%", "range": [0, 72]},
                yaxis2={
                    "title": {"text": "Customer Count", "font": {"color": "#0F172A", "size": 12}},
                    "tickfont": {"color": "#334155", "size": 11},
                    "overlaying": "y",
                    "side": "right",
                    "showgrid": False,
                },
            )
            render_plotly(fig_haz)

    # ------------------------------------------------------------------
    # 3. Structural Observed Churn Drivers (Contract, Internet, TechSupport, Payment)
    # ------------------------------------------------------------------
    render_section_header(
        title="Structural Observed Churn Drivers (Contract, Internet, Support Add-Ons & Payment)",
        provenance_codes=["OBSERVED_IBM_PUBLIC"],
        subtitle="Observed churn concentration across core telecom contract and service dimensions.",
    )

    d_row1_c1, d_row1_c2 = st.columns(2)
    with d_row1_c1:
        if "Contract" in active_df.columns:
            render_plotly(
                _driver_bar_fig(active_df, "Contract", "Churn by Contract Term", ["Month-to-month", "One year", "Two year"])
            )
    with d_row1_c2:
        if "InternetService" in active_df.columns:
            render_plotly(
                _driver_bar_fig(active_df, "InternetService", "Churn by Internet Service Tier", ["Fiber optic", "DSL", "No"])
            )

    d_row2_c1, d_row2_c2 = st.columns(2)
    with d_row2_c1:
        if "TechSupport" in active_df.columns:
            render_plotly(_driver_bar_fig(active_df, "TechSupport", "Churn by Tech Support Add-On"))
    with d_row2_c2:
        if "PaymentMethod" in active_df.columns:
            render_plotly(
                _driver_bar_fig(active_df, "PaymentMethod", "Churn by Payment Method", tick_angle=-12)
            )

    # ------------------------------------------------------------------
    # 4. Synthetic Behavioral Diagnostics (Zero-Leakage Telemetry)
    # ------------------------------------------------------------------
    st.markdown("---")
    render_section_header(
        title="Behavioral Telemetry Diagnostics (Usage Velocity, Support Friction & Bill Shock)",
        provenance_codes=["SYNTHETIC_DOCUMENTED"],
        subtitle=(
            "Generated deterministically (seed=42) strictly from observable non-target covariates — "
            "demonstrates operational C360 joins without leaking the Churn target."
        ),
    )

    syn_cols_avail = [
        c
        for c in ("usage_trend_ratio_1m_vs_3m", "tickets_last_90d", "bill_shock_pct", "late_payment_count_6m")
        if c in active_df.columns
    ]
    if syn_cols_avail:
        s_c1, s_c2, s_c3 = st.columns(3)
        tmp_syn = active_df.copy()
        tmp_syn["Churn Status"] = tmp_syn["churn_label"].map({1: "Churned", 0: "Retained"})

        with s_c1:
            if "usage_trend_ratio_1m_vs_3m" in tmp_syn.columns:
                fig_u = px.box(
                    tmp_syn,
                    x="Churn Status",
                    y="usage_trend_ratio_1m_vs_3m",
                    color="Churn Status",
                    color_discrete_map={"Retained": CRM_COLORS["teal"], "Churned": CRM_COLORS["rose"]},
                    points=False,
                    labels={"usage_trend_ratio_1m_vs_3m": "Usage Velocity (1m / 3m Avg)"},
                )
                style_plotly_fig(
                    fig_u,
                    height=330,
                    title="Usage Velocity (1m vs. 3m)",
                    legend_horizontal=False,
                    margin={"l": 60, "r": 25, "t": 56, "b": 48},
                )
                fig_u.update_layout(showlegend=False)
                render_plotly(fig_u)

        with s_c2:
            if "tickets_last_90d" in tmp_syn.columns:
                t_agg = (
                    tmp_syn.assign(ticket_bucket=tmp_syn["tickets_last_90d"].clip(upper=4).astype(int).astype(str).replace({"4": "4+"}))
                    .groupby("ticket_bucket", as_index=False)
                    .agg(customers=("customer_id", "count"), churn_rate=("churn_label", "mean"))
                )
                fig_tk = go.Figure(
                    go.Bar(
                        x=t_agg["ticket_bucket"],
                        y=t_agg["churn_rate"] * 100.0,
                        marker_color=CRM_COLORS["violet"],
                        text=[f"{r*100:.1f}%" for r in t_agg["churn_rate"]],
                        textposition="outside",
                        textfont={"color": "#0F172A", "size": 11},
                        cliponaxis=False,
                    )
                )
                style_plotly_fig(
                    fig_tk,
                    height=330,
                    title="Observed Churn by 90d Support Tickets",
                    legend_horizontal=False,
                    margin={"l": 60, "r": 25, "t": 56, "b": 52},
                )
                fig_tk.update_xaxes(title="Pre-Cutoff Support Tickets (90d)")
                fig_tk.update_yaxes(title="Observed Churn (%)", ticksuffix="%", range=[0, 62])
                render_plotly(fig_tk)

        with s_c3:
            if "bill_shock_pct" in tmp_syn.columns:
                fig_bs = px.histogram(
                    tmp_syn,
                    x="bill_shock_pct",
                    color="Churn Status",
                    barmode="overlay",
                    nbins=30,
                    opacity=0.65,
                    color_discrete_map={"Retained": CRM_COLORS["teal"], "Churned": CRM_COLORS["rose"]},
                    labels={"bill_shock_pct": "Bill Shock % (Latest vs 3m Avg)"},
                )
                style_plotly_fig(
                    fig_bs,
                    height=330,
                    title="Bill Shock Distribution",
                    legend_horizontal=True,
                    margin={"l": 60, "r": 25, "t": 56, "b": 82},
                )
                fig_bs.update_xaxes(tickformat=".0%")
                render_plotly(fig_bs)

    # ------------------------------------------------------------------
    # 5. Exploratory K-Means Cluster Cross-Tab (Strictly Diagnostic)
    # ------------------------------------------------------------------
    st.markdown("---")
    render_section_header(
        title="Exploratory K-Means Behavioral Personas (Diagnostic Only — Non-Policy)",
        provenance_codes=["PREDICTION_CHURN_MODEL", "SYNTHETIC_DOCUMENTED"],
        subtitle=(
            "Unsupervised K-Means (k=4) validates behavioral patterns but NEVER replaces "
            "the 6 transparent Value x Risk policy segments."
        ),
    )

    if kmeans_diag:
        st.caption(
            f"**Diagnostic Fit:** k = {kmeans_diag.get('k', 4)} | "
            f"Silhouette Score = **{kmeans_diag.get('silhouette_score', '—')}** | "
            f"Note: _{kmeans_diag.get('status_note', 'Exploratory diagnostic only.')}_"
        )
        km_c1, km_c2 = st.columns([1.0, 1.2])
        with km_c1:
            clusters = kmeans_diag.get("clusters", [])
            if clusters:
                km_df = pd.DataFrame(clusters)[
                    [
                        "persona_label",
                        "customer_count",
                        "observed_churn_rate",
                        "mean_monthly_charges",
                        "mean_tenure_months",
                        "mean_tickets_90d",
                    ]
                ].copy()
                km_df["observed_churn_rate"] = (km_df["observed_churn_rate"] * 100).round(1)
                km_df.columns = [
                    "Exploratory Persona",
                    "Customers",
                    "Obs Churn (%)",
                    "Avg MRR ($)",
                    "Avg Tenure (m)",
                    "Avg Tickets (90d)",
                ]
                st.dataframe(km_df, width="stretch", hide_index=True)

        with km_c2:
            ct_recs = kmeans_diag.get("crosstab_vs_business_segments", [])
            if ct_recs:
                ct_df = pd.DataFrame(ct_recs).set_index("kmeans_persona_label")
                seg_cols = [s for s in SEGMENT_ORDER if s in ct_df.columns]
                if seg_cols:
                    fig_ct = go.Figure(
                        go.Heatmap(
                            z=ct_df[seg_cols].values,
                            x=seg_cols,
                            y=ct_df.index.tolist(),
                            text=ct_df[seg_cols].values,
                            texttemplate="%{text:,}",
                            textfont={"size": 11},
                            colorscale="Blues",
                            colorbar={
                                "title": {"text": "Customers", "font": {"color": "#0F172A", "size": 11}},
                                "tickfont": {"color": "#334155", "size": 10},
                                "thickness": 12,
                            },
                        )
                    )
                    style_plotly_fig(
                        fig_ct,
                        height=340,
                        title="Cross-Tab: Exploratory K-Means Personas vs. Policy Segments",
                        legend_horizontal=False,
                        margin={"l": 205, "r": 60, "t": 55, "b": 90},
                    )
                    fig_ct.update_xaxes(tickangle=-20, automargin=True)
                    fig_ct.update_yaxes(automargin=True)
                    render_plotly(fig_ct)
    else:
        st.info("K-Means diagnostic JSON will populate after running `src.nba.segmentation_and_policy`.")

"""Tab 1: Executive Overview & 10 Business KPIs.

Project 7 — Customer 360: Churn Prediction, Segmentation & Next-Best-Action (Group 7)
"""

from __future__ import annotations

import html
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.data_access import build_ten_kpis_payload, compute_capacity_queue
from app.views.shared import (
    CRM_COLORS,
    RISK_ORDER,
    SEGMENT_COLORS,
    SEGMENT_ORDER,
    VALUE_ORDER,
    provenance_pill_html,
    render_html,
    render_missing_stage_notice,
    render_non_causal_banner,
    render_plotly,
    render_section_header,
    style_plotly_fig,
)


def _split_kpi_value(formatted: str) -> Tuple[str, str]:
    """Split compound KPI display strings cleanly into (headline, sub_pill) so numbers never wrap mid-token."""
    s = str(formatted).strip()
    if " | " in s:
        left, right = s.split(" | ", 1)
        return left.strip(), right.strip()
    if " (" in s and s.endswith(")"):
        idx = s.index(" (")
        return s[:idx].strip(), s[idx + 2 : -1].strip()
    return s, ""


def _build_kpi_card_html(kpi: Dict[str, Any]) -> str:
    pill = provenance_pill_html(kpi["provenance"], kpi.get("provenance_label"))
    baseline_txt = html.escape(str(kpi.get("baseline") or "—"))
    delta_txt = f" &bull; {html.escape(str(kpi['delta']))}" if kpi.get("delta") else ""
    formula_txt = html.escape(str(kpi.get("formula") or ""))
    main_val, sub_val = _split_kpi_value(kpi.get("formatted_value", "—"))
    sub_html = (
        f'<div><span class="kpi-value-sub">{html.escape(sub_val)}</span></div>' if sub_val else ""
    )

    return (
        f'<div class="kpi-card" title="{formula_txt}">'
        f"<div>"
        f'<div class="kpi-top"><span class="kpi-id">{html.escape(str(kpi["kpi_id"]))}</span>{pill}</div>'
        f'<div class="kpi-name">{html.escape(str(kpi["name"]))}</div>'
        f'<div class="kpi-value-wrap"><div class="kpi-value-main">{html.escape(main_val)}</div>{sub_html}</div>'
        f"</div>"
        f'<div class="kpi-meta">{baseline_txt}{delta_txt}</div>'
        f"</div>"
    )


def render(
    master_df: pd.DataFrame,
    filtered_df: pd.DataFrame,
    filters: Dict[str, Any],
    avail: Dict[str, Any],
    status_summary: Dict[str, Any],
    benchmarks: Optional[Dict[str, Any]],
) -> None:
    """Render Tab 1: Executive Overview & 10 KPIs."""
    capacity_k = int(filters.get("capacity_k", 500))

    render_section_header(
        title="Executive Scorecard — 10 Business & Technical KPIs",
        provenance_codes=[
            "OBSERVED_IBM_PUBLIC",
            "SYNTHETIC_DOCUMENTED",
            "ESTIMATE_CLTV_PROXY",
            "PREDICTION_CHURN_MODEL",
            "SIMULATED_SCENARIO_NON_CAUSAL",
        ],
        subtitle=(
            f"All 10 Project 7 KPIs evaluated at outreach capacity K = {capacity_k:,} "
            "with explicit baseline comparisons and provenance badges."
        ),
    )

    kpi_payload = build_ten_kpis_payload(capacity_k=capacity_k)
    kpis: List[Dict[str, Any]] = kpi_payload.get("kpis", [])[:10]

    # Single responsive CSS grid ensures equal-height cards and zero mid-word/mid-number wrapping
    cards_html = "".join(_build_kpi_card_html(item) for item in kpis)
    render_html(f'<div class="kpi-grid">{cards_html}</div>')

    if render_missing_stage_notice(avail, require_stage2=False):
        return

    active_df = filtered_df if not filtered_df.empty else master_df
    if active_df.empty:
        st.info("No customers match the active sidebar filter selection.")
        return

    # ------------------------------------------------------------------
    # Value x Risk Segment Matrix (Heatmap + Executive Bubble Chart)
    # ------------------------------------------------------------------
    render_section_header(
        title="Value Tier x Churn Risk Matrix & Segment Exposure",
        provenance_codes=["ESTIMATE_CLTV_PROXY", "PREDICTION_CHURN_MODEL"],
        subtitle="Portfolio distribution and expected 12-month revenue at risk across the 6 transparent policy segments.",
    )

    has_segments = (
        "value_tier" in active_df.columns
        and "risk_band" in active_df.columns
        and "segment_name" in active_df.columns
    )

    if has_segments:
        col_left, col_right = st.columns([1.0, 1.15])

        with col_left:
            pivot_cnt = (
                active_df.pivot_table(
                    index="value_tier",
                    columns="risk_band",
                    values="customer_id",
                    aggfunc="count",
                    fill_value=0,
                )
                .reindex(index=VALUE_ORDER, columns=RISK_ORDER, fill_value=0)
            )
            pivot_var = (
                active_df.pivot_table(
                    index="value_tier",
                    columns="risk_band",
                    values="expected_12m_value_at_risk",
                    aggfunc="sum",
                    fill_value=0.0,
                )
                .reindex(index=VALUE_ORDER, columns=RISK_ORDER, fill_value=0.0)
            )

            text_grid = [
                [
                    f"<b>{int(pivot_cnt.loc[v, r]):,}</b> cust<br>${pivot_var.loc[v, r]/1000:,.0f}k VaR"
                    for r in RISK_ORDER
                ]
                for v in VALUE_ORDER
            ]
            fig_heat = go.Figure(
                data=go.Heatmap(
                    z=pivot_var.values,
                    x=RISK_ORDER,
                    y=VALUE_ORDER,
                    text=text_grid,
                    texttemplate="%{text}",
                    textfont={"size": 12, "color": "#0F172A"},
                    colorscale=[
                        [0.0, "#F1F5F9"],
                        [0.35, "#FEF3C7"],
                        [0.7, "#FDA4AF"],
                        [1.0, "#FB7185"],
                    ],
                    colorbar={
                        "title": {"text": "Exp 12m VaR ($)", "font": {"color": "#0F172A", "size": 11}},
                        "tickfont": {"color": "#334155", "size": 10},
                        "thickness": 14,
                    },
                    hovertemplate=(
                        "<b>%{y} × %{x}</b><br>"
                        "Expected 12m Value at Risk: $%{z:,.0f}<extra></extra>"
                    ),
                )
            )
            style_plotly_fig(
                fig_heat,
                height=390,
                title="Value Tier × Risk Band Exposure Heatmap",
                legend_horizontal=False,
                margin={"l": 90, "r": 70, "t": 58, "b": 50},
            )
            fig_heat.update_yaxes(autorange="reversed")
            render_plotly(fig_heat)

        with col_right:
            seg_agg = (
                active_df.groupby("segment_name", as_index=False)
                .agg(
                    customers=("customer_id", "count"),
                    avg_churn_prob=("churn_prob_calibrated", "mean"),
                    obs_churn_rate=("churn_label", "mean"),
                    avg_cltv_24m=("cltv_estimate_24m", "mean"),
                    exp_12m_var=("expected_12m_value_at_risk", "sum"),
                    eligible_rate=("is_contact_eligible", "mean"),
                )
            )
            seg_agg["order"] = seg_agg["segment_name"].map(
                {s: i for i, s in enumerate(SEGMENT_ORDER)}
            ).fillna(99)
            seg_agg = seg_agg.sort_values("order")

            max_x = float(seg_agg["avg_churn_prob"].max()) if not seg_agg.empty else 0.8
            min_y = float(seg_agg["avg_cltv_24m"].min()) if not seg_agg.empty else 200.0
            max_y = float(seg_agg["avg_cltv_24m"].max()) if not seg_agg.empty else 1800.0

            fig_bub = px.scatter(
                seg_agg,
                x="avg_churn_prob",
                y="avg_cltv_24m",
                size="exp_12m_var",
                color="segment_name",
                color_discrete_map=SEGMENT_COLORS,
                size_max=48,
                text="segment_name",
                hover_data={
                    "customers": ":,",
                    "avg_churn_prob": ":.1%",
                    "obs_churn_rate": ":.1%",
                    "avg_cltv_24m": ":$,.0f",
                    "exp_12m_var": ":$,.0f",
                    "eligible_rate": ":.1%",
                    "order": False,
                },
                labels={
                    "avg_churn_prob": "Mean Calibrated Churn Risk",
                    "avg_cltv_24m": "Mean 24m CLTV Estimate ($)",
                    "segment_name": "Policy Segment",
                },
            )
            fig_bub.update_traces(
                textposition="top center",
                textfont={"size": 10.5, "color": "#0F172A"},
                cliponaxis=False,
            )
            style_plotly_fig(
                fig_bub,
                height=390,
                title="Segment Risk vs. CLTV Bubble (Size = Exp 12m VaR)",
                legend_horizontal=False,
                margin={"l": 72, "r": 45, "t": 58, "b": 55},
            )
            fig_bub.update_xaxes(tickformat=".0%", range=[0.0, min(1.0, max_x * 1.24)])
            fig_bub.update_yaxes(tickprefix="$", range=[max(0.0, min_y * 0.65), max_y * 1.22])
            fig_bub.update_layout(showlegend=False)
            render_plotly(fig_bub)
    else:
        render_missing_stage_notice(avail, require_stage2=True)

    # ------------------------------------------------------------------
    # Portfolio Health Summary & Executive Recommendations
    # ------------------------------------------------------------------
    col_p1, col_p2 = st.columns([1.15, 1.0])

    with col_p1:
        render_section_header(
            title="Portfolio Health by Contract Term",
            provenance_codes=["OBSERVED_IBM_PUBLIC"],
            subtitle="Observed churn concentration and recurring monthly revenue by contract length.",
        )
        if "Contract" in active_df.columns and "MonthlyCharges" in active_df.columns:
            c_agg = (
                active_df.groupby("Contract", as_index=False)
                .agg(
                    customers=("customer_id", "count"),
                    churn_rate=("churn_label", "mean"),
                    total_mrr=("MonthlyCharges", "sum"),
                    churned_mrr=(
                        "MonthlyCharges",
                        lambda s: s[active_df.loc[s.index, "churn_label"] == 1].sum(),
                    ),
                )
            )
            c_order = ["Month-to-month", "One year", "Two year"]
            c_agg["order"] = c_agg["Contract"].map({c: i for i, c in enumerate(c_order)}).fillna(9)
            c_agg = c_agg.sort_values("order")

            max_mrr = float(c_agg["total_mrr"].max()) if not c_agg.empty else 300000.0
            max_cr = float(c_agg["churn_rate"].max()) * 100.0 if not c_agg.empty else 45.0

            fig_c = go.Figure()
            fig_c.add_bar(
                x=c_agg["Contract"],
                y=c_agg["total_mrr"],
                name="Total Monthly Revenue ($)",
                marker_color=CRM_COLORS["blue"],
                opacity=0.88,
            )
            fig_c.add_bar(
                x=c_agg["Contract"],
                y=c_agg["churned_mrr"],
                name="Observed Churned MRR ($)",
                marker_color=CRM_COLORS["rose"],
            )
            fig_c.add_trace(
                go.Scatter(
                    x=c_agg["Contract"],
                    y=c_agg["churn_rate"] * 100.0,
                    name="Observed Churn Rate (%)",
                    yaxis="y2",
                    mode="lines+markers+text",
                    text=[f"{r*100:.1f}%" for r in c_agg["churn_rate"]],
                    textposition="top center",
                    textfont={"color": "#0F172A", "size": 11},
                    line={"color": CRM_COLORS["navy"], "width": 2.5},
                    marker={"size": 8},
                )
            )
            style_plotly_fig(
                fig_c,
                height=360,
                title="MRR Exposure & Churn Rate by Contract",
                legend_horizontal=True,
                margin={"l": 70, "r": 65, "t": 58, "b": 85},
            )
            fig_c.update_layout(
                barmode="group",
                yaxis={
                    "title": "Monthly Revenue ($)",
                    "tickprefix": "$",
                    "range": [0, max_mrr * 1.18],
                },
                yaxis2={
                    "title": {"text": "Churn Rate (%)", "font": {"color": "#0F172A", "size": 12}},
                    "tickfont": {"color": "#334155", "size": 11},
                    "overlaying": "y",
                    "side": "right",
                    "range": [0, max(58.0, max_cr * 1.35)],
                    "ticksuffix": "%",
                    "showgrid": False,
                },
            )
            render_plotly(fig_c)

    with col_p2:
        render_section_header(
            title="Executive Retention Action Plan",
            provenance_codes=["PREDICTION_CHURN_MODEL", "SIMULATED_SCENARIO_NON_CAUSAL"],
            subtitle="Decision-ready recommendations grounded in calibrated risk, guardrails, and experimental discipline.",
        )

        q_res = compute_capacity_queue(active_df, capacity=capacity_k, strategy="expected_value")
        q_m = q_res["queue_metrics"]
        vip_count = (
            int((active_df["segment_name"] == "VIP At-Risk").sum())
            if "segment_name" in active_df.columns
            else 0
        )
        m2m_rate = (
            float(active_df.loc[active_df["Contract"] == "Month-to-month", "churn_label"].mean())
            if ("Contract" in active_df.columns and (active_df["Contract"] == "Month-to-month").any())
            else 0.0
        )

        render_html(
            f"""
<div class="crm-card">
<ul style="margin:0;padding-left:1.15rem;line-height:1.68;font-size:0.89rem;color:#0F172A;">
<li><strong>Concentrate Capacity on High-Value Risk:</strong> Prioritize the <b>{vip_count:,}</b> <em>VIP At-Risk</em> accounts first. Ranking by <code>Expected 12m Value at Risk</code> puts <b>${q_m.get('total_expected_12m_value_at_risk', 0):,.0f}</b> of expected annual exposure inside the Top-{q_res['returned_count']:,} queue.</li>
<li><strong>Convert Month-to-Month Subscribers Early:</strong> Month-to-month contracts exhibit <b>{m2m_rate*100:.1f}%</b> observed churn. Pair proactive annual-contract upgrade incentives with complimentary Tech Support / Online Security add-ons for Fiber optic subscribers.</li>
<li><strong>Respect Fatigue Guardrails Strictly:</strong> Automated NBA policy suppresses <b>{q_res['dnc_suppressed_count']:,}</b> DNC opt-outs and <b>{q_res['cooldown_suppressed_count']:,}</b> accounts in 30-day cooldown (<b>0 guardrail violations</b>).</li>
<li><strong>Close the Causal Loop via A/B Testing:</strong> Before scaling retention budgets, route eligible Top-K accounts through a stratified Treatment/Control holdout experiment (Tab 6) to measure true incremental retention lift.</li>
</ul>
</div>
"""
        )
        render_non_causal_banner()

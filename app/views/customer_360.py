"""Tab 2: Customer 360 Search, SHAP Explainability & CRM Agent Outcome Console.

Project 7 — Customer 360: Churn Prediction, Segmentation & Next-Best-Action (Group 7)
"""

from __future__ import annotations

import html
from typing import Any, Dict, List

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from app.data_access import (
    ALLOWED_CHANNELS,
    ALLOWED_OUTCOME_STATUSES,
    get_customer_360_profile,
    insert_campaign_outcome,
    normalize_customer_id,
)
from app.views.shared import (
    CRM_COLORS,
    provenance_pill_html,
    render_html,
    render_missing_stage_notice,
    render_plotly,
    render_section_header,
    style_plotly_fig,
)


def _fmt_money(v: Any) -> str:
    return f"${float(v):,.2f}" if v is not None else "—"


def _fmt_pct(v: Any) -> str:
    return f"{float(v) * 100:.1f}%" if v is not None else "—"


def _build_selector_options(df: pd.DataFrame) -> pd.DataFrame:
    """Sort customers by operational priority (Queue Rank / Value at Risk) for fast agent lookup."""
    work = df.copy()
    if "priority_rank_expected_value" in work.columns:
        work["_sort_rank"] = pd.to_numeric(
            work["priority_rank_expected_value"], errors="coerce"
        ).fillna(999999)
        work = work.sort_values(by=["_sort_rank", "customer_id"], ascending=[True, True])
    elif "expected_12m_value_at_risk" in work.columns:
        work = work.sort_values(by="expected_12m_value_at_risk", ascending=False)
    return work


def render(
    master_df: pd.DataFrame,
    filtered_df: pd.DataFrame,
    filters: Dict[str, Any],
    avail: Dict[str, Any],
) -> None:
    """Render Tab 2: Customer 360 Search & CRM Agent Console."""
    if render_missing_stage_notice(avail, require_stage2=False):
        return

    active_df = filtered_df if not filtered_df.empty else master_df
    if active_df.empty:
        st.info("No customers match the active sidebar filter selection.")
        return

    render_section_header(
        title="Customer 360 Lookup & Retention Agent Workbench",
        provenance_codes=[
            "OBSERVED_IBM_PUBLIC",
            "SYNTHETIC_DOCUMENTED",
            "ESTIMATE_CLTV_PROXY",
            "PREDICTION_CHURN_MODEL",
            "OBSERVED_CRM_LOG",
        ],
        subtitle="Search any account by Customer ID or pick from priority-ranked queues, inspect SHAP risk reasons & 6-month telemetry, and log live dispositions to SQLite.",
    )

    # ------------------------------------------------------------------
    # Search / Queue Selection Bar
    # ------------------------------------------------------------------
    ranked_df = _build_selector_options(active_df)
    col_s1, col_s2, col_s3 = st.columns([1.15, 2.1, 0.75])

    with col_s1:
        direct_search = st.text_input(
            "Direct Customer ID Lookup",
            placeholder="e.g. 7590-VHVEG or 7590VHVEG",
            help="Accepts either IBM hyphenated display ID or canonical normalized ID.",
        )

    with col_s2:
        top_slice = ranked_df.head(300)
        labels: List[str] = []
        id_by_label: Dict[str, str] = {}
        for _, r in top_slice.iterrows():
            disp = str(r.get("customer_id_display") or r["customer_id"])
            seg = str(r.get("segment_name") or "Unscored")
            prob = r.get("churn_prob_calibrated")
            prob_s = f"{float(prob)*100:.1f}%" if pd.notna(prob) else "N/A"
            prank = r.get("priority_rank_expected_value")
            rank_s = f"Rank #{int(prank)}" if pd.notna(prank) else "Suppressed/Monitor"
            lbl = f"{disp}  |  {rank_s}  |  {seg}  |  Risk {prob_s}"
            labels.append(lbl)
            id_by_label[lbl] = str(r["customer_id"])

        selected_label = st.selectbox(
            f"Or Select from Priority Scope (Top {len(labels)} of {len(ranked_df):,} filtered)",
            options=labels,
            index=0,
        )

    with col_s3:
        render_html("<div style='height:1.75rem;'></div>")
        lookup_clicked = st.button("Load Account", type="primary", width="stretch")

    target_cid = id_by_label[selected_label]
    if direct_search and direct_search.strip():
        norm_query = normalize_customer_id(direct_search)
        hit = master_df.loc[master_df["customer_id_norm"] == norm_query]
        if not hit.empty:
            target_cid = str(hit.iloc[0]["customer_id"])
        else:
            st.error(
                f"Customer ID `{direct_search.strip()}` was not found in the 7,043 Gold Customer 360 accounts."
            )
            return
    elif lookup_clicked:
        target_cid = id_by_label[selected_label]

    profile = get_customer_360_profile(target_cid)
    if profile is None:
        st.error("Unable to load Customer 360 profile.")
        return

    obs = profile["observed_profile"]
    syn = profile["synthetic_behavioral"]
    pred = profile["estimates_and_predictions"]
    nba = profile["nba_recommendation"]
    shap_reasons = profile["shap_reasons"]
    history = profile["monthly_history"]
    outcomes = profile["recent_outcomes"]

    # ------------------------------------------------------------------
    # Top Account Banner: Risk, Segment, Eligibility & NBA Offer
    # ------------------------------------------------------------------
    elig_ok = bool(nba.get("is_contact_eligible"))
    elig_html = (
        '<span class="elig-badge-ok">ELIGIBLE FOR OUTREACH</span>'
        if elig_ok
        else f'<span class="elig-badge-block">SUPPRESSED: {html.escape(str(nba.get("suppression_reason") or "Guardrail"))}</span>'
    )
    prob_val = pred.get("churn_prob_calibrated")
    prob_disp = f"{float(prob_val)*100:.1f}%" if prob_val is not None else "Pending ML"
    risk_band = str(pred.get("risk_band") or "Pending")
    seg_name = str(pred.get("segment_name") or "Pending")
    val_tier = str(pred.get("value_tier") or "Pending")
    exp_var = pred.get("expected_12m_value_at_risk")
    cltv_24 = pred.get("cltv_estimate_24m")
    border_col = "#BE123C" if risk_band == "High Risk" else "#D97706" if risk_band == "Medium Risk" else "#0D9488"

    render_html(
        f"""
<div class="crm-card" style="border-left:5px solid {border_col};">
<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.75rem;">
<div>
<div style="font-size:0.74rem;color:#64748B;font-weight:700;text-transform:uppercase;">Customer 360 Account Header</div>
<div style="font-size:1.32rem;font-weight:800;color:#0F172A;">
{html.escape(str(profile['customer_id_display']))}
<span style="font-size:0.84rem;font-weight:500;color:#64748B;">(Canonical: {html.escape(str(profile['customer_id']))})</span>
</div>
</div>
<div style="display:flex;gap:0.45rem;align-items:center;flex-wrap:wrap;">
{elig_html}
{provenance_pill_html("PREDICTION_CHURN_MODEL", f"Segment: {seg_name}")}
{provenance_pill_html("ESTIMATE_CLTV_PROXY", f"Value: {val_tier}")}
</div>
</div>
</div>
"""
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Calibrated Churn Risk", prob_disp, f"{risk_band}")
    m2.metric("Monthly Charges (Obs)", _fmt_money(obs.get("MonthlyCharges")), f"Tenure: {obs.get('tenure', '—')}m")
    m3.metric("24m CLTV Proxy (Est)", _fmt_money(cltv_24), f"Annual Rev: {_fmt_money(obs.get('annualized_revenue'))}")
    m4.metric(
        "Exp 12m Value at Risk",
        _fmt_money(exp_var),
        f"EV Rank: #{nba['priority_rank_expected_value']}" if nba.get("priority_rank_expected_value") else "Not Queued",
    )
    m5.metric("Observed Snapshot", "Churned" if obs.get("churn_label") == 1 else "Retained", f"Split: {pred.get('split', '—')}")

    # ------------------------------------------------------------------
    # Provenance-Separated Profile Cards (Observed vs Synthetic vs NBA)
    # ------------------------------------------------------------------
    c_obs, c_syn, c_nba = st.columns([1.05, 1.05, 1.15])

    with c_obs:
        render_section_header("Observed Profile & Services", ["OBSERVED_IBM_PUBLIC"])
        render_html(
            f"""
<div class="crm-card" style="font-size:0.86rem;line-height:1.68;color:#0F172A;">
<b>Contract:</b> {html.escape(str(obs.get('Contract', '—')))}<br>
<b>Tenure:</b> {obs.get('tenure', '—')} months ({html.escape(str(obs.get('tenure_band', '—')))})<br>
<b>Internet Service:</b> {html.escape(str(obs.get('InternetService', '—')))}<br>
<b>Tech Support / Security:</b> {html.escape(str(obs.get('TechSupport', '—')))} / {html.escape(str(obs.get('OnlineSecurity', '—')))}<br>
<b>Streaming (TV / Movies):</b> {html.escape(str(obs.get('StreamingTV', '—')))} / {html.escape(str(obs.get('StreamingMovies', '—')))}<br>
<b>Payment Method:</b> {html.escape(str(obs.get('PaymentMethod', '—')))}<br>
<b>Paperless Billing:</b> {html.escape(str(obs.get('PaperlessBilling', '—')))}<br>
<b>Service Bundle Count:</b> {obs.get('service_bundle_count', '—')} services ({_fmt_money(obs.get('charge_per_service'))}/svc)<br>
<b>Demographics:</b> {html.escape(str(obs.get('gender', '—')))} | Senior: {'Yes' if obs.get('SeniorCitizen')==1 else 'No'} | Partner: {html.escape(str(obs.get('Partner', '—')))} | Dep: {html.escape(str(obs.get('Dependents', '—')))}
</div>
"""
        )

    with c_syn:
        render_section_header("Behavioral Telemetry", ["SYNTHETIC_DOCUMENTED"])
        bill_shock = syn.get("bill_shock_pct")
        bill_shock_s = f"{float(bill_shock)*100:+.1f}%" if bill_shock is not None else "—"
        trend_v = syn.get("usage_trend_ratio_1m_vs_3m")
        trend_s = f"{float(trend_v):.2f}x" if trend_v is not None else "—"
        render_html(
            f"""
<div class="crm-card" style="font-size:0.86rem;line-height:1.68;color:#0F172A;">
<b>Avg Data (3m):</b> {syn.get('avg_data_gb_3m', '—')} GB &nbsp;|&nbsp; <b>Usage Velocity:</b> {trend_s}<br>
<b>Active Days (30d):</b> {syn.get('active_days_last_30d', '—')} days &nbsp;|&nbsp; <b>Silent Months (6m):</b> {syn.get('zero_usage_months_6m', '—')}<br>
<b>Late Payments (6m):</b> {syn.get('late_payment_count_6m', '—')} (Max {syn.get('max_days_late_6m', '—')}d late)<br>
<b>Bill Shock (Latest vs 3m):</b> {bill_shock_s} &nbsp;|&nbsp; <b>Auto-Pay:</b> {'Yes' if syn.get('autopay_flag')==1 else 'No'}<br>
<b>Support Tickets (30d / 90d):</b> {syn.get('tickets_last_30d', '—')} / {syn.get('tickets_last_90d', '—')}<br>
<b>Escalations (90d):</b> {syn.get('escalated_tickets_90d', '—')} &nbsp;|&nbsp; <b>Unresolved Ticket:</b> {'Yes' if syn.get('unresolved_ticket_flag')==1 else 'No'}<br>
<b>Campaign Touches (30d / 90d):</b> {syn.get('touches_last_30d', '—')} / {syn.get('touches_last_90d', '—')}<br>
<b>Days Since Last Contact:</b> {syn.get('days_since_last_contact', '—')} days &nbsp;|&nbsp; <b>DNC Flag:</b> {'YES (Opt-Out)' if syn.get('dnc_flag')==1 else 'No'}
</div>
"""
        )

    with c_nba:
        render_section_header("Next-Best-Action Policy", ["PREDICTION_CHURN_MODEL"])
        rec_action = str(nba.get("recommended_action") or "Pending Stage 2 NBA Policy")
        rec_channel = str(nba.get("action_channel") or "—")
        rec_cost = _fmt_money(nba.get("estimated_action_cost")) if nba.get("estimated_action_cost") is not None else "—"
        rec_rationale = str(nba.get("action_rationale") or "Run `src.nba.segmentation_and_policy` to populate tailored offer rationale.")
        kmeans_lbl = pred.get("kmeans_persona_label") or "Diagnostic Pending"
        card_bg = "#F8FAFC" if elig_ok else "#FEF2F2"

        render_html(
            f"""
<div class="crm-card" style="font-size:0.86rem;line-height:1.68;background:{card_bg};color:#0F172A;">
<div style="margin-bottom:0.4rem;">{elig_html}</div>
<b>Recommended Action:</b><br>
<span style="font-size:0.98rem;font-weight:700;color:#0F172A;">{html.escape(rec_action)}</span><br>
<b>Channel:</b> {html.escape(rec_channel)} &nbsp;|&nbsp; <b>Est. Unit Cost:</b> {rec_cost}<br>
<b>Policy Rationale:</b> {html.escape(rec_rationale)}<br>
<hr style="margin:0.45rem 0;border-color:#CBD5E1;">
<b>Multi-Model Scores:</b> Baseline {_fmt_pct(pred.get('churn_prob_baseline'))} &bull; LogReg {_fmt_pct(pred.get('churn_prob_logreg'))} &bull; LGBM {_fmt_pct(pred.get('churn_prob_lgbm'))} &bull; XGB {_fmt_pct(pred.get('churn_prob_xgb'))}<br>
<b>Exploratory K-Means Persona:</b> <em>{html.escape(str(kmeans_lbl))}</em> (diagnostic only)
</div>
"""
        )

    # ------------------------------------------------------------------
    # Interactive SHAP Risk Drivers + 6-Month Behavioral Timeline
    # ------------------------------------------------------------------
    col_shap, col_hist = st.columns([1.0, 1.2])

    with col_shap:
        render_section_header(
            title="Per-Customer SHAP Churn Drivers",
            provenance_codes=["PREDICTION_CHURN_MODEL"],
            subtitle="Local log-odds contribution of top risk increasers (rose) and protective factors (teal).",
        )
        if shap_reasons:
            shap_df = pd.DataFrame(shap_reasons)
            shap_df["bar_label"] = shap_df.apply(
                lambda r: f"{r.get('short_label', r['feature'])} ({r['feature_value']})"
                if r.get("feature_value") is not None
                else str(r.get("short_label", r["feature"])),
                axis=1,
            )
            shap_df = shap_df.iloc[::-1]
            vals = shap_df["shap_value"].astype(float)
            v_min, v_max = float(vals.min()), float(vals.max())
            span = max(0.35, v_max - v_min)
            pad_l = span * 0.28 if v_min < 0 else 0.08
            pad_r = span * 0.28 if v_max > 0 else 0.08

            colors = [
                CRM_COLORS["rose"] if float(v) >= 0 else CRM_COLORS["teal"]
                for v in vals
            ]
            fig_shap = go.Figure(
                go.Bar(
                    x=vals,
                    y=shap_df["bar_label"],
                    orientation="h",
                    marker_color=colors,
                    text=[f"{float(v):+.3f}" for v in vals],
                    textposition="outside",
                    textfont={"color": "#0F172A", "size": 11},
                    cliponaxis=False,
                    hovertemplate="<b>%{y}</b><br>SHAP Contribution: %{x:+.4f}<extra></extra>",
                )
            )
            fig_shap.add_vline(x=0, line_width=1.2, line_color="#64748B")
            style_plotly_fig(
                fig_shap,
                height=300,
                legend_horizontal=False,
                margin={"l": 165, "r": 55, "t": 25, "b": 48},
            )
            fig_shap.update_xaxes(
                title="SHAP Value (Log-Odds Impact on Churn)",
                range=[min(0.0, v_min) - pad_l, max(0.0, v_max) + pad_r],
            )
            fig_shap.update_yaxes(title="", automargin=True)
            render_plotly(fig_shap)

            reason_items = []
            for r in shap_reasons:
                badge_color = "#BE123C" if float(r["shap_value"]) >= 0 else "#0F766E"
                reason_items.append(
                    f"<li><span style='color:{badge_color};font-weight:700;'>#{r['rank']}</span> "
                    f"{html.escape(str(r['label']))}</li>"
                )
            render_html(
                f"<div class='crm-card' style='font-size:0.85rem;padding:0.75rem 1rem;'>"
                f"<strong>Plain-English Agent Reason Codes:</strong>"
                f"<ul style='margin:0.35rem 0 0 0;padding-left:1.15rem;line-height:1.55;color:#0F172A;'>"
                f"{''.join(reason_items)}</ul></div>"
            )
        else:
            st.info("Per-customer SHAP reasons will appear once Stage 2 ML training completes.")

    with col_hist:
        render_section_header(
            title="6-Month Behavioral History (2025-07 to 2025-12)",
            provenance_codes=["SYNTHETIC_DOCUMENTED"],
            subtitle="Monthly data usage, invoice billing, and support ticket / campaign activity prior to cutoff.",
        )
        if history:
            h_df = pd.DataFrame(history).sort_values("month")
            fig_h = make_subplots(
                rows=2,
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.14,
                row_heights=[0.58, 0.42],
                specs=[[{"secondary_y": True}], [{"secondary_y": False}]],
            )
            fig_h.add_trace(
                go.Scatter(
                    x=h_df["month"],
                    y=h_df["data_gb_used"],
                    name="Data Used (GB)",
                    mode="lines+markers",
                    line={"color": CRM_COLORS["teal"], "width": 2.5},
                ),
                row=1,
                col=1,
                secondary_y=False,
            )
            fig_h.add_trace(
                go.Scatter(
                    x=h_df["month"],
                    y=h_df["invoice_amount"],
                    name="Invoice Amount ($)",
                    mode="lines+markers",
                    line={"color": CRM_COLORS["indigo"], "width": 2.2, "dash": "dot"},
                ),
                row=1,
                col=1,
                secondary_y=True,
            )
            fig_h.add_trace(
                go.Bar(
                    x=h_df["month"],
                    y=h_df["monthly_tickets"],
                    name="Support Tickets",
                    marker_color=CRM_COLORS["rose"],
                ),
                row=2,
                col=1,
            )
            fig_h.add_trace(
                go.Bar(
                    x=h_df["month"],
                    y=h_df["monthly_touches"],
                    name="Campaign Touches",
                    marker_color=CRM_COLORS["amber"],
                ),
                row=2,
                col=1,
            )
            style_plotly_fig(
                fig_h,
                height=410,
                legend_horizontal=True,
                margin={"l": 62, "r": 68, "t": 32, "b": 85},
            )
            fig_h.update_yaxes(title_text="Data (GB)", row=1, col=1, secondary_y=False)
            fig_h.update_yaxes(
                title_text="Invoice ($)",
                tickprefix="$",
                row=1,
                col=1,
                secondary_y=True,
                showgrid=False,
                tickfont={"color": "#334155", "size": 11},
                title_font={"color": "#0F172A", "size": 12},
            )
            fig_h.update_yaxes(title_text="Events", row=2, col=1)
            fig_h.update_layout(barmode="group")
            render_plotly(fig_h)
        else:
            st.info("No 6-month behavioral history found for this customer.")

    # ------------------------------------------------------------------
    # Interactive Log Campaign Outreach & Outcome Form (SQLite Write-Back)
    # ------------------------------------------------------------------
    st.markdown("---")
    col_form, col_log = st.columns([1.05, 1.15])

    with col_form:
        render_section_header(
            title="Log Campaign Outreach & Disposition (Human-in-the-Loop)",
            provenance_codes=["OBSERVED_CRM_LOG"],
            subtitle="Persists live agent outcomes atomically to SQLite `campaign_outcomes`.",
        )
        if not elig_ok:
            st.warning(
                f"Guardrail Alert: Account is currently marked **{nba.get('suppression_reason') or 'Suppressed'}**. "
                "Do not initiate outbound contact unless the customer contacted inbound or provided fresh consent."
            )

        default_action = str(nba.get("recommended_action") or "Proactive Retention Outreach")
        rec_ch = str(nba.get("action_channel") or "")
        channel_options = list(ALLOWED_CHANNELS)
        if rec_ch and rec_ch not in channel_options:
            channel_options = [rec_ch] + channel_options

        with st.form(key=f"outcome_form_{profile['customer_id']}", clear_on_submit=True):
            f_col1, f_col2 = st.columns(2)
            with f_col1:
                agent_name = st.text_input("Retention Agent Name", value="Karlin Francis (Group 7)")
                channel = st.selectbox("Outreach Channel", options=channel_options, index=0)
            with f_col2:
                outcome_status = st.selectbox(
                    "Disposition / Outcome Status",
                    options=list(ALLOWED_OUTCOME_STATUSES),
                    index=0,
                )
                override_flag = st.checkbox("Override Recommended NBA Action?", value=False)

            action_taken = st.text_input("Action / Offer Executed", value=default_action)
            override_reason = st.text_input(
                "Override Reason (optional)",
                placeholder="Required only if overriding recommended NBA policy",
            )
            notes = st.text_area(
                "Agent Conversation Notes",
                placeholder="Summarize customer feedback, retention offer acceptance, or follow-up details...",
                height=85,
            )

            submitted = st.form_submit_button(
                "Save Outcome to SQLite CRM Log", type="primary", width="stretch"
            )

            if submitted:
                try:
                    saved = insert_campaign_outcome(
                        {
                            "customer_id": profile["customer_id"],
                            "agent_name": agent_name,
                            "action_taken": action_taken,
                            "channel": channel,
                            "outcome_status": outcome_status,
                            "notes": notes,
                            "churn_prob_at_contact": pred.get("churn_prob_calibrated"),
                            "segment_at_contact": pred.get("segment_name"),
                            "override_flag": override_flag,
                            "override_reason": override_reason.strip() or None,
                        }
                    )
                    st.success(
                        f"Logged Outcome #{saved['outcome_id']} (`{saved['outcome_status']}`) "
                        f"for {profile['customer_id_display']} into SQLite `campaign_outcomes`."
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Failed to save outcome: {exc}")

    with col_log:
        render_section_header(
            title=f"Live Outcome History for {profile['customer_id_display']}",
            provenance_codes=["OBSERVED_CRM_LOG"],
            subtitle="Immediately refreshed from SQLite `campaign_outcomes` (strictly distinct from synthetic historical touches).",
        )
        if outcomes:
            out_df = pd.DataFrame(outcomes)[
                [
                    "outcome_id",
                    "logged_at",
                    "agent_name",
                    "action_taken",
                    "channel",
                    "outcome_status",
                    "notes",
                    "data_provenance",
                ]
            ]
            out_df.columns = [
                "ID",
                "Logged At (UTC)",
                "Agent",
                "Action Taken",
                "Channel",
                "Status",
                "Notes",
                "Provenance",
            ]
            st.dataframe(out_df, width="stretch", hide_index=True, height=340)
        else:
            st.info(
                "No live CRM outcomes logged yet for this account. Submit the form on the left to record the first outreach disposition."
            )

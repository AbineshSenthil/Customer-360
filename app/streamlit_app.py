"""Project 7 — Customer 360 CRM Console (Group 7) Streamlit Application.

Target User: CRM & Customer Retention Operations Team

Launch locally:
    .venv\\Scripts\\streamlit.exe run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

# Ensure repository root is importable regardless of working directory
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app.data_access import (
    clear_data_cache,
    extract_pipeline_status_summary,
    get_data_availability,
    load_customer_360_master,
    load_kmeans_diagnostics,
    load_model_benchmarks,
)
from app.views import (
    ab_and_campaigns,
    customer_360,
    model_governance,
    nba_capacity,
    overview,
    segmentation_drivers,
)
from app.views.shared import (
    RISK_ORDER,
    SEGMENT_ORDER,
    VALUE_ORDER,
    apply_global_filters,
    inject_crm_css,
    render_brand_header,
    render_data_status_strip,
    render_provenance_legend,
)
from src.data.config_loader import load_config


def _ordered_unique(df: pd.DataFrame, col: str, preferred_order: List[str] | None = None) -> List[str]:
    if df.empty or col not in df.columns:
        return []
    vals = [str(x) for x in df[col].dropna().unique().tolist()]
    if preferred_order:
        ordered = [v for v in preferred_order if v in vals]
        extras = sorted(v for v in vals if v not in ordered)
        return ordered + extras
    return sorted(vals)


def _render_sidebar(master_df: pd.DataFrame, default_capacity_k: int) -> Dict[str, Any]:
    """Render global CRM sidebar filters and Capacity K control."""
    with st.sidebar:
        st.markdown("### CRM Operations Controls")
        st.caption("Project 7 — Customer 360 | Group 7")

        capacity_k = st.slider(
            "Outreach Capacity (K)",
            min_value=100,
            max_value=2000,
            value=int(default_capacity_k),
            step=50,
            help="Weekly/monthly maximum contact volume allocated to eligible customers.",
        )

        st.divider()
        st.markdown("#### Portfolio Scope Filters")

        contract_opts = _ordered_unique(
            master_df, "Contract", ["Month-to-month", "One year", "Two year"]
        )
        contracts = st.multiselect("Contract Type", options=contract_opts, default=[])

        segment_opts = _ordered_unique(master_df, "segment_name", SEGMENT_ORDER)
        segments = st.multiselect("Value x Risk Segment", options=segment_opts, default=[])

        risk_opts = _ordered_unique(master_df, "risk_band", RISK_ORDER)
        risk_bands = st.multiselect("Churn Risk Band", options=risk_opts, default=[])

        value_opts = _ordered_unique(master_df, "value_tier", VALUE_ORDER)
        value_tiers = st.multiselect("Value Tier", options=value_opts, default=[])

        inet_opts = _ordered_unique(master_df, "InternetService", ["Fiber optic", "DSL", "No"])
        internet_services = st.multiselect("Internet Service", options=inet_opts, default=[])

        eligibility = st.radio(
            "Contact Eligibility",
            options=["All", "Eligible Only", "Suppressed (DNC / Cooldown)"],
            index=0,
            help="Hard fatigue guardrails exclude DNC opt-outs and accounts contacted within 30 days.",
        )

        st.divider()
        col_r1, col_r2 = st.columns(2)
        with col_r1:
            if st.button("Refresh Data", width="stretch"):
                clear_data_cache()
                st.rerun()
        with col_r2:
            if st.button("Reset Filters", width="stretch"):
                st.session_state.clear()
                st.rerun()

        st.markdown("---")
        st.caption(
            "**Group 7 Ownership:** Abinesh S (2548302), Tejaswini K. Fulpagare (2548338), "
            "T Monika Shree (2548329), Shamatmika R (2548333), Karlin Francis (2548316), "
            "Sowmya N (2548337)."
        )

    return {
        "capacity_k": capacity_k,
        "contracts": contracts,
        "segments": segments,
        "risk_bands": risk_bands,
        "value_tiers": value_tiers,
        "internet_services": internet_services,
        "eligibility": eligibility,
    }


def main() -> None:
    st.set_page_config(
        page_title="Project 7 — Customer 360 CRM Console | Group 7",
        page_icon=":bar_chart:",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_crm_css()

    cfg = load_config()
    avail = get_data_availability()
    status_summary = extract_pipeline_status_summary()
    master_df = load_customer_360_master() if avail["stage1_ready"] else pd.DataFrame()
    benchmarks = load_model_benchmarks()
    kmeans_diag = load_kmeans_diagnostics()

    filters = _render_sidebar(
        master_df=master_df,
        default_capacity_k=int(cfg.get("default_capacity_k", 500)),
    )
    filtered_df = apply_global_filters(master_df, filters)

    # Persistent CRM Brand Header, Data Status Strip & Provenance Legend
    render_brand_header(as_of_date=str(status_summary.get("as_of_date", cfg.get("as_of_date", "2025-12-31"))))
    render_data_status_strip(status_summary)
    render_provenance_legend()

    if not master_df.empty and len(filtered_df) != len(master_df):
        st.caption(
            f"Active Sidebar Filter Scope: **{len(filtered_df):,}** of **{len(master_df):,}** "
            f"customers ({len(filtered_df) / len(master_df) * 100:.1f}%) | "
            f"Contact Capacity K = **{filters['capacity_k']:,}**"
        )

    tabs = st.tabs(
        [
            "1. Executive Overview & 10 KPIs",
            "2. Customer 360 & Agent Console",
            "3. Capacity Planning & NBA Queue",
            "4. Segmentation & Churn Drivers",
            "5. Model Governance & Fairness",
            "6. A/B Experiment & Campaign Tracker",
        ]
    )

    with tabs[0]:
        overview.render(
            master_df=master_df,
            filtered_df=filtered_df,
            filters=filters,
            avail=avail,
            status_summary=status_summary,
            benchmarks=benchmarks,
        )

    with tabs[1]:
        customer_360.render(
            master_df=master_df,
            filtered_df=filtered_df,
            filters=filters,
            avail=avail,
        )

    with tabs[2]:
        nba_capacity.render(
            master_df=master_df,
            filtered_df=filtered_df,
            filters=filters,
            avail=avail,
            benchmarks=benchmarks,
        )

    with tabs[3]:
        segmentation_drivers.render(
            master_df=master_df,
            filtered_df=filtered_df,
            filters=filters,
            avail=avail,
            kmeans_diag=kmeans_diag,
        )

    with tabs[4]:
        model_governance.render(
            master_df=master_df,
            avail=avail,
            status_summary=status_summary,
            benchmarks=benchmarks,
        )

    with tabs[5]:
        ab_and_campaigns.render(
            master_df=master_df,
            filtered_df=filtered_df,
            filters=filters,
            avail=avail,
        )


if __name__ == "__main__":
    main()

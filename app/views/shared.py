"""Shared Executive CRM Styling, Provenance Badges, Data Status Strip & Filter Helpers.

Project 7 — Customer 360: Churn Prediction, Segmentation & Next-Best-Action (Group 7)
"""

from __future__ import annotations

import html
import re
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.data_access import NON_CAUSAL_DISCLAIMER, PROVENANCE_BADGES

# Unified Plotly color palette (clean executive slate / teal / indigo / rose / amber)
CRM_COLORS: Dict[str, str] = {
    "navy": "#0F172A",
    "slate": "#334155",
    "muted": "#64748B",
    "teal": "#0D9488",
    "indigo": "#4F46E5",
    "blue": "#2563EB",
    "amber": "#D97706",
    "orange": "#EA580C",
    "rose": "#E11D48",
    "emerald": "#059669",
    "violet": "#7C3AED",
    "border": "#E2E8F0",
    "bg_card": "#FFFFFF",
    "bg_subtle": "#F8FAFC",
}

SEGMENT_ORDER: List[str] = [
    "VIP At-Risk",
    "Core At-Risk",
    "Low-Value At-Risk",
    "High-Value Watchlist",
    "Growth Nurture",
    "Loyal Champions",
]

SEGMENT_COLORS: Dict[str, str] = {
    "VIP At-Risk": "#BE123C",
    "Core At-Risk": "#E11D48",
    "Low-Value At-Risk": "#F97316",
    "High-Value Watchlist": "#D97706",
    "Growth Nurture": "#2563EB",
    "Loyal Champions": "#0D9488",
}

RISK_ORDER: List[str] = ["High Risk", "Medium Risk", "Low Risk"]
VALUE_ORDER: List[str] = ["High Value", "Mid Value", "Low Value"]
TENURE_ORDER: List[str] = ["0-6m", "7-12m", "13-24m", "25-48m", "49m+"]


def render_html(markup: str) -> None:
    """Render raw HTML safely without CommonMark 4-space indentation code-block glitches."""
    cleaned = "\n".join(line.lstrip() for line in markup.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def _inline_md_to_html(text: str) -> str:
    """Escape raw HTML and render inline **bold** and `code` spans cleanly inside HTML containers."""
    escaped = html.escape(str(text))
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(
        r"`([^`]+)`",
        r'<code style="background:#F1F5F9;color:#0F172A;padding:0.08rem 0.34rem;'
        r'border-radius:4px;font-size:0.86em;border:1px solid #E2E8F0;">\1</code>',
        escaped,
    )
    return escaped


def inject_crm_css() -> None:
    """Inject polished light-theme executive CRM styling with explicit high-contrast dark ink."""
    render_html(
        """
<style>
/* Force light executive surface & dark ink everywhere */
.stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
    background-color: #F8FAFC !important;
    color: #0F172A !important;
}
.block-container,
[data-testid="stMainBlockContainer"] {
    padding-top: 3.85rem !important;
    padding-bottom: 2.5rem;
    padding-left: 1.65rem;
    padding-right: 1.65rem;
    max-width: 100% !important;
}

/* Clean Light Executive Sidebar (compact width when open to maximize chart/metric room) */
[data-testid="stSidebar"] {
    background-color: #FFFFFF !important;
    border-right: 1px solid #E2E8F0 !important;
    color: #0F172A !important;
}
[data-testid="stSidebar"][aria-expanded="true"] {
    min-width: 245px !important;
    max-width: 265px !important;
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] h4,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label {
    color: #0F172A !important;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    color: #475569 !important;
}

/* Explicit dark ink for all widget labels & body markdown */
.stMarkdown, .stMarkdown p, .stMarkdown li,
label[data-testid="stWidgetLabel"] p,
.stSelectbox label, .stMultiSelect label, .stSlider label,
.stTextInput label, .stTextArea label, .stRadio label,
.stCheckbox label, .stNumberInput label {
    color: #0F172A !important;
}
[data-testid="stCaptionContainer"] p {
    color: #475569 !important;
}

/* Crisp White Metric Cards with Dark Ink (no ellipsis clipping on Streamlit Cloud) */
[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 0.68rem 0.8rem;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
}
[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] > div,
[data-testid="stMetricLabel"] p {
    color: #475569 !important;
    font-size: 0.76rem !important;
    font-weight: 600 !important;
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
    line-height: 1.25 !important;
}
[data-testid="stMetricValue"],
[data-testid="stMetricValue"] > div {
    color: #0F172A !important;
    font-weight: 800 !important;
    font-size: 1.24rem !important;
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
    line-height: 1.2 !important;
}
[data-testid="stMetricDelta"],
[data-testid="stMetricDelta"] > div {
    font-size: 0.72rem !important;
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
}
[data-testid="stDownloadButton"] button,
[data-testid="stDownloadButton"] button p {
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
    line-height: 1.25 !important;
}

/* Brand Header Banner */
.crm-hero {
    background: linear-gradient(120deg, #0F172A 0%, #1E293B 55%, #0F4C5C 100%);
    color: #F8FAFC !important;
    border-radius: 14px;
    padding: 0.92rem 1.35rem;
    margin-top: 0.25rem;
    margin-bottom: 0.6rem;
    box-shadow: 0 6px 18px rgba(15, 23, 42, 0.12);
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.65rem;
}
.crm-hero-title {
    font-size: 1.42rem;
    font-weight: 700;
    letter-spacing: -0.015em;
    margin: 0;
    color: #FFFFFF !important;
}
.crm-hero-sub {
    font-size: 0.86rem;
    color: #E2E8F0 !important;
    margin: 0.22rem 0 0 0;
}
.crm-hero-badge {
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.25);
    border-radius: 999px;
    padding: 0.32rem 0.85rem;
    font-size: 0.78rem;
    font-weight: 600;
    color: #FFFFFF !important;
    white-space: nowrap;
}

/* Persistent Data Status Strip */
.status-strip {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-left: 4px solid #0D9488;
    border-radius: 10px;
    padding: 0.52rem 0.9rem;
    margin-bottom: 0.55rem;
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(134px, 1fr));
    gap: 0.5rem;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
}
.status-strip.warn {
    border-left-color: #D97706;
}
.status-item {
    display: flex;
    flex-direction: column;
    min-width: 0;
}
.status-label {
    font-size: 0.65rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    color: #64748B !important;
}
.status-val {
    font-size: 0.81rem;
    font-weight: 700;
    color: #0F172A !important;
    margin-top: 0.1rem;
    word-break: normal;
}

/* Persistent Data Provenance Legend Bar */
.prov-legend {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 0.42rem 0.8rem;
    margin-bottom: 0.65rem;
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.34rem;
}
.prov-legend-title {
    font-size: 0.69rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    color: #334155 !important;
    margin-right: 0.2rem;
}

/* Inline Provenance Pills */
.prov-pill {
    display: inline-flex;
    align-items: center;
    padding: 0.13rem 0.46rem;
    border-radius: 999px;
    font-size: 0.66rem;
    font-weight: 700;
    line-height: 1.3;
    border: 1px solid transparent;
    white-space: nowrap;
}

/* Responsive Equal-Height Executive KPI Grid */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(235px, 1fr));
    gap: 0.78rem;
    margin: 0.45rem 0 1.05rem 0;
}
.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 0.9rem 1rem;
    box-shadow: 0 1px 5px rgba(15, 23, 42, 0.05);
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-width: 0;
    word-break: normal;
    overflow-wrap: break-word;
}
.kpi-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.35rem;
    margin-bottom: 0.45rem;
}
.kpi-id {
    font-size: 0.71rem;
    font-weight: 800;
    color: #475569 !important;
    letter-spacing: 0.04em;
    white-space: nowrap;
}
.kpi-name {
    font-size: 0.83rem;
    font-weight: 600;
    color: #334155 !important;
    margin-bottom: 0.4rem;
    line-height: 1.3;
}
.kpi-value-wrap {
    margin-bottom: 0.45rem;
}
.kpi-value-main {
    font-size: 1.28rem;
    font-weight: 800;
    color: #0F172A !important;
    letter-spacing: -0.02em;
    line-height: 1.2;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
}
.kpi-value-sub {
    display: inline-block;
    font-size: 0.78rem;
    font-weight: 700;
    color: #334155 !important;
    background: #F1F5F9;
    border-radius: 6px;
    padding: 0.1rem 0.42rem;
    margin-top: 0.25rem;
    white-space: nowrap;
}
.kpi-meta {
    font-size: 0.74rem;
    color: #475569 !important;
    border-top: 1px solid #F1F5F9;
    padding-top: 0.38rem;
    line-height: 1.35;
}

/* Section Cards & Non-Causal Banner */
.crm-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 1rem 1.15rem;
    margin-bottom: 0.85rem;
    box-shadow: 0 1px 5px rgba(15, 23, 42, 0.04);
    color: #0F172A !important;
}
.crm-card-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin: 0.45rem 0 0.65rem 0;
    border-bottom: 1px solid #E2E8F0;
    padding-bottom: 0.45rem;
}
.crm-card-title {
    font-size: 1.03rem;
    font-weight: 700;
    color: #0F172A !important;
    margin: 0;
}
.crm-card-sub {
    font-size: 0.83rem;
    color: #475569 !important;
    margin-top: 0.2rem;
    line-height: 1.4;
}
.non-causal-banner {
    background: #FFF7ED;
    border: 1px solid #FDBA74;
    border-left: 5px solid #C2410C;
    border-radius: 10px;
    padding: 0.75rem 1rem;
    color: #7C2D12 !important;
    font-size: 0.84rem;
    line-height: 1.45;
    margin: 0.65rem 0 0.9rem 0;
}
.elig-badge-ok {
    display: inline-block;
    background: #DCFCE7;
    color: #166534 !important;
    border: 1px solid #86EFAC;
    border-radius: 999px;
    padding: 0.2rem 0.65rem;
    font-size: 0.76rem;
    font-weight: 700;
    white-space: nowrap;
}
.elig-badge-block {
    display: inline-block;
    background: #FEE2E2;
    color: #991B1B !important;
    border: 1px solid #FCA5A5;
    border-radius: 999px;
    padding: 0.2rem 0.65rem;
    font-size: 0.76rem;
    font-weight: 700;
    white-space: nowrap;
}

/* Clean High-Contrast Tab Bar */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.35rem;
    background: #FFFFFF;
    padding: 0.38rem;
    border-radius: 12px;
    border: 1px solid #E2E8F0;
    flex-wrap: wrap;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    padding: 0.48rem 0.92rem;
    font-weight: 600;
    font-size: 0.84rem;
    color: #334155 !important;
    background-color: transparent !important;
}
.stTabs [data-baseweb="tab"] p {
    color: inherit !important;
}
.stTabs [aria-selected="true"] {
    background-color: #0F172A !important;
    color: #FFFFFF !important;
}
.stTabs [aria-selected="true"] p {
    color: #FFFFFF !important;
}
</style>
"""
    )


def provenance_pill_html(prov_code: str, custom_text: Optional[str] = None) -> str:
    """Return an HTML badge pill styled according to the 5-tier provenance taxonomy."""
    meta = PROVENANCE_BADGES.get(prov_code, PROVENANCE_BADGES["OBSERVED_IBM_PUBLIC"])
    label = html.escape(custom_text or meta["short"])
    return (
        f'<span class="prov-pill" style="color:{meta["color"]};'
        f'background:{meta["bg"]};border-color:{meta["border"]};">{label}</span>'
    )


def render_brand_header(as_of_date: str = "2025-12-31") -> None:
    """Render top CRM Console branding banner."""
    render_html(
        f"""
<div class="crm-hero">
<div>
<div class="crm-hero-title">Project 7 — Customer 360 CRM Console &nbsp;|&nbsp; Group 7</div>
<div class="crm-hero-sub">Retention Operations Workbench: Calibrated Churn Risk, SHAP Explainability, Guardrail-Enforced Next-Best-Action &amp; A/B Experiment Design</div>
</div>
<div style="display:flex;gap:0.5rem;flex-wrap:wrap;">
<span class="crm-hero-badge">Target User: CRM &amp; Retention Ops</span>
<span class="crm-hero-badge">As-Of Cutoff: {html.escape(str(as_of_date))}</span>
</div>
</div>
"""
    )


def render_data_status_strip(status_summary: Dict[str, Any]) -> None:
    """Render the mandatory persistent Data Status Strip."""
    ts_raw = status_summary.get("last_run_utc")
    ts_display = str(ts_raw)[:19].replace("T", " ") + " UTC" if ts_raw else "Not Run Yet"

    bronze_rows = status_summary.get("bronze_total_rows")
    silver_crm = status_summary.get("silver_crm_rows")
    gold_rows = status_summary.get("gold_customer_rows")
    quar_rows = status_summary.get("quarantined_malformed_rows")
    leak_dropped = status_summary.get("leakage_guard_dropped")
    leak_passed = status_summary.get("leakage_guard_passed")
    active_model = status_summary.get("active_model") or "Pending ML"
    roc_auc = status_summary.get("holdout_roc_auc")

    def _fmt_int(v: Any) -> str:
        return f"{int(v):,}" if v is not None else "—"

    leak_text = (
        f"{int(leak_dropped):,} Blocked (PASS)"
        if (leak_dropped is not None and leak_passed)
        else (f"{int(leak_dropped):,} Blocked" if leak_dropped is not None else "Pending")
    )
    auc_text = f"{float(roc_auc):.4f}" if roc_auc is not None else "Pending"
    strip_cls = "status-strip" if status_summary.get("fully_ready") else "status-strip warn"

    render_html(
        f"""
<div class="{strip_cls}">
<div class="status-item">
<span class="status-label">Last Pipeline Run</span>
<span class="status-val">{html.escape(ts_display)}</span>
</div>
<div class="status-item">
<span class="status-label">Bronze Total Rows</span>
<span class="status-val">{_fmt_int(bronze_rows)}</span>
</div>
<div class="status-item">
<span class="status-label">Silver / Gold Customers</span>
<span class="status-val">{_fmt_int(silver_crm)} / {_fmt_int(gold_rows)}</span>
</div>
<div class="status-item">
<span class="status-label">Malformed Quarantined</span>
<span class="status-val">{_fmt_int(quar_rows)}</span>
</div>
<div class="status-item">
<span class="status-label">Leakage Guard Dropped</span>
<span class="status-val">{html.escape(leak_text)}</span>
</div>
<div class="status-item">
<span class="status-label">Active Model &amp; Holdout AUC</span>
<span class="status-val">{html.escape(str(active_model))} ({auc_text})</span>
</div>
</div>
"""
    )


def render_provenance_legend() -> None:
    """Render persistent 5-tier Data Provenance Legend across the entire CRM console."""
    pills = " ".join(
        [
            provenance_pill_html("OBSERVED_IBM_PUBLIC", "Observed (IBM Public)"),
            provenance_pill_html("OBSERVED_CRM_LOG", "Observed (CRM Log)"),
            provenance_pill_html("SYNTHETIC_DOCUMENTED", "Synthetic (Documented)"),
            provenance_pill_html("ESTIMATE_CLTV_PROXY", "Estimate (CLTV Proxy)"),
            provenance_pill_html("PREDICTION_CHURN_MODEL", "Prediction (Calibrated Model)"),
            provenance_pill_html("SIMULATED_SCENARIO_NON_CAUSAL", "Simulated Scenario (Non-Causal)"),
        ]
    )
    render_html(
        f"""
<div class="prov-legend">
<span class="prov-legend-title">Data Provenance Legend:</span>
{pills}
</div>
"""
    )


def render_section_header(title: str, provenance_codes: Iterable[str] = (), subtitle: str = "") -> None:
    """Render a consistent section header with inline provenance pills and parsed inline markdown."""
    pills = " ".join(provenance_pill_html(code) for code in provenance_codes)
    title_html = _inline_md_to_html(title)
    sub_html = f'<div class="crm-card-sub">{_inline_md_to_html(subtitle)}</div>' if subtitle else ""
    render_html(
        f"""
<div class="crm-card-header">
<div>
<div class="crm-card-title">{title_html}</div>
{sub_html}
</div>
<div style="display:flex;gap:0.35rem;flex-wrap:wrap;">{pills}</div>
</div>
"""
    )


def render_non_causal_banner(custom_text: Optional[str] = None) -> None:
    """Render an unmissable warning banner for non-causal simulated scenario outputs."""
    body = _inline_md_to_html(custom_text or NON_CAUSAL_DISCLAIMER)
    render_html(
        f"""
<div class="non-causal-banner">
<strong>Non-Causality &amp; Governance Notice:</strong> {body}
</div>
"""
    )


def render_missing_stage_notice(avail: Dict[str, Any], require_stage2: bool = True) -> bool:
    """Show a clean, actionable setup guide when required pipeline/ML artifacts are absent."""
    if not avail.get("stage1_ready"):
        st.warning(
            "**Stage 1 (PySpark Lakehouse Gold Mart) has not been generated yet.**\n\n"
            "Run the Bronze -> Silver -> Gold pipeline to populate `data/curated/customer_360_gold/` "
            "and `data/curated/crm_app.db`:\n"
            "```powershell\n"
            ".\\.venv\\Scripts\\python.exe -m src.pipeline.run_pipeline\n"
            "```"
        )
        return True
    if require_stage2 and not avail.get("stage2_ready"):
        st.info(
            "**Stage 1 Gold data is ready, but Stage 2 (ML Training, SHAP & NBA Policy) has not run yet.**\n\n"
            "Execute the ML and NBA modules to populate calibrated predictions, SHAP explanations, "
            "and prioritized Next-Best-Action queues:\n"
            "```powershell\n"
            ".\\.venv\\Scripts\\python.exe -m src.models.train_evaluate\n"
            ".\\.venv\\Scripts\\python.exe -m src.nba.segmentation_and_policy\n"
            "```"
        )
        return True
    return False


def style_plotly_fig(
    fig: go.Figure,
    height: int = 380,
    title: Optional[str] = None,
    legend_horizontal: bool = True,
    margin: Optional[Dict[str, int]] = None,
) -> go.Figure:
    """Apply crisp plotly_white dark-ink CRM styling with generous non-clipping margins."""
    default_margin = {"l": 60, "r": 45, "t": 68 if title else 42, "b": 58}
    if margin:
        default_margin.update(margin)

    layout_kwargs: Dict[str, Any] = {
        "template": "plotly_white",
        "height": height,
        "paper_bgcolor": "#FFFFFF",
        "plot_bgcolor": "#FFFFFF",
        "font": {"family": "Inter, Segoe UI, Arial, sans-serif", "size": 12, "color": "#0F172A"},
        "margin": default_margin,
        "hoverlabel": {"bgcolor": "#0F172A", "font_color": "#FFFFFF", "font_size": 12},
    }
    if title:
        layout_kwargs["title"] = {
            "text": title,
            "font": {"size": 14, "color": "#0F172A"},
            "x": 0.01,
            "xanchor": "left",
            "y": 0.96,
            "yanchor": "top",
        }
    if legend_horizontal:
        layout_kwargs["legend"] = {
            "orientation": "h",
            "yanchor": "top",
            "y": -0.18,
            "xanchor": "center",
            "x": 0.5,
            "bgcolor": "rgba(255,255,255,0.95)",
            "font": {"size": 11, "color": "#0F172A"},
        }
        default_margin["b"] = max(default_margin["b"], 82)
        layout_kwargs["margin"] = default_margin

    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(
        showgrid=True,
        gridcolor="#E2E8F0",
        zerolinecolor="#CBD5E1",
        linecolor="#CBD5E1",
        tickfont={"color": "#334155", "size": 11},
        title_font={"color": "#0F172A", "size": 12},
        automargin=True,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="#E2E8F0",
        zerolinecolor="#CBD5E1",
        linecolor="#CBD5E1",
        tickfont={"color": "#334155", "size": 11},
        title_font={"color": "#0F172A", "size": 12},
        automargin=True,
    )
    return fig


def render_plotly(fig: go.Figure, key: Optional[str] = None) -> None:
    """Render a Plotly chart with Streamlit's theme override disabled (`theme=None`)."""
    st.plotly_chart(
        fig,
        width="stretch",
        theme=None,
        config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]},
        key=key,
    )


def apply_global_filters(df: pd.DataFrame, filters: Dict[str, Any]) -> pd.DataFrame:
    """Apply sidebar filters cleanly to the master Customer 360 DataFrame."""
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()

    def _isin_filter(col: str, selected: List[str]) -> None:
        nonlocal out
        if selected and col in out.columns:
            out = out.loc[out[col].astype(str).isin(selected)]

    _isin_filter("Contract", filters.get("contracts", []))
    _isin_filter("segment_name", filters.get("segments", []))
    _isin_filter("risk_band", filters.get("risk_bands", []))
    _isin_filter("value_tier", filters.get("value_tiers", []))
    _isin_filter("InternetService", filters.get("internet_services", []))

    elig_mode = filters.get("eligibility", "All")
    if elig_mode == "Eligible Only" and "is_contact_eligible" in out.columns:
        out = out.loc[out["is_contact_eligible"].astype(bool)]
    elif elig_mode == "Suppressed (DNC / Cooldown)" and "is_contact_eligible" in out.columns:
        out = out.loc[~out["is_contact_eligible"].astype(bool)]

    return out

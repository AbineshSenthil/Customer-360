# Customer 360: Churn Prediction, Segmentation & Next-Best-Action

**ESE 1 — Big Data Analytics | Project 7 | Group 7**  
**CHRIST (Deemed to be University) — Bangalore | Delhi NCR | Pune**

[![Streamlit App](https://img.shields.io/badge/Streamlit-Live%20CRM%20Workbench-FF4B4B?logo=streamlit&logoColor=white)](https://customer-360.streamlit.app)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PySpark](https://img.shields.io/badge/PySpark-4.3.0%20Medallion%20ETL-E25A1C?logo=apachespark&logoColor=white)](https://spark.apache.org/)
[![Champion ROC-AUC](https://img.shields.io/badge/Holdout%20ROC--AUC-0.8461-0F766E)](#6-analytics-and-machine-learning)
[![Lift@500](https://img.shields.io/badge/Lift%40500-3.01x%20(80.0%25%20Prec)-1D4ED8)](#6-analytics-and-machine-learning)
[![QA Suite](https://img.shields.io/badge/pytest-29%2F29%20Passed-16A34A)](#8-testing-and-governance)

> **Live Application:** https://customer-360.streamlit.app  
> **Deployment Note:** This GitHub repository intentionally deploys **only the curated application runtime artifacts** (`app/`, `configs/`, `.streamlit/`, runtime `src/` helpers, and `data/curated/` Parquet/JSON marts — `36` files, `~4.3 MB`) required for fast, reproducible Streamlit Community Cloud hosting. Academic PDF reports and local pipeline/video assets are maintained separately outside this deployment branch.

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Business Requirements](#2-business-requirements)
3. [Data Understanding & 5-Tier Provenance](#3-data-understanding--5-tier-provenance)
4. [System Architecture](#4-system-architecture)
5. [Data Engineering (PySpark Medallion Pipeline)](#5-data-engineering-pyspark-medallion-pipeline)
6. [Analytics and Machine Learning](#6-analytics-and-machine-learning)
7. [Application & Operational CRM Workflow](#7-application--operational-crm-workflow)
8. [Testing and Governance](#8-testing-and-governance)
9. [Business Evaluation, NBA Policy & A/B Experiment Design](#9-business-evaluation-nba-policy--ab-experiment-design)
10. [Conclusion, Roadmap & Group 7 Contributions](#10-conclusion-roadmap--group-7-contributions)

---

## 1. Executive Summary

Mid-market telecommunications retention teams face chronic recurring revenue erosion under strict outbound contact capacity (default **K = 500** contacts per cycle). Across the canonical **IBM Telco Customer Churn** portfolio of **7,043 subscribers**, **1,869 accounts churned (26.54%)**, exposing **$139,130.85/month** ($1,669,570 annualized) out of **$456,116.60/month** in recurring revenue.

**Project 7 (Group 7)** delivers an end-to-end **Customer 360: Churn Prediction, Segmentation & Next-Best-Action (NBA)** decision-support platform designed for a telecom **CRM & Retention Operations Manager** and front-line **Retention Care Specialists**:

- Unifies **5 heterogeneous operational feeds** (`123,818` raw operational rows + `7,043` isolated labels) into a leakage-free **PySpark 4.3.0 Medallion Lakehouse** (`Bronze → Silver → Gold`).
- Benchmarks **6 calibrated churn models** with additive **TreeExplainer SHAP** reason codes and an explicit **Observed-Only vs. Full-C360 zero-leakage ablation** (`ΔROC-AUC = -0.0009`).
- Enforces **6 transparent Value × Risk business segments** and hard **Do-Not-Contact (DNC)** + **30-day contact cooldown** guardrails (`0` violations across `2,225` suppressed accounts).
- Serves a **6-view Streamlit CRM Workbench** with live SQLite disposition logging and a **`statsmodels` A/B Experiment Power & MDE Designer** so commercial spend is validated causally before scaling.

### Verified Results Across All 10 Project KPIs

| KPI | Metric Name | Verified Result | Baseline / Operational Context | Provenance |
| :--- | :--- | :--- | :--- | :--- |
| **KPI-1** | Observed Portfolio Churn Rate | **26.54%** | `1,869` churned of `7,043` subscribers | Observed (IBM Public) |
| **KPI-2** | Expected Annualized Revenue at Risk | **$1,621,571** | High-Risk MRR: `$122,106/mo` \| Total ARR: `$5,473,399` | Prediction (Model) |
| **KPI-3** | Average 24-Month CLTV Proxy | **$1,088.00** | Avg ARPU `$64.76/mo` (`70%` gross margin proxy) | Estimate (CLTV Proxy) |
| **KPI-4** | Entity Resolution & Data Quality Yield | **100.0% (7,043 Gold IDs)** | `106` CRM dups removed \| `25` malformed quarantined | Observed (IBM Public) |
| **KPI-5** | Point-in-Time Leakage Guard Block Rate | **100.0% (50/50)** | `30` post-cutoff + `20` Cancellation tickets blocked | Synthetic (Documented) |
| **KPI-6** | Champion Holdout ROC-AUC & PR-AUC | **ROC 0.8461 \| PR 0.6584** | vs. Rule Baseline ROC `0.8319` / PR `0.6252` (`LightGBM`) | Prediction (Model) |
| **KPI-7** | Top-500 Targeting Lift & Precision@500 | **3.01× Lift (80.0% Prec)** | Recall@500 `21.4%` \| vs. Rule Lift `2.94×` | Prediction (Model) |
| **KPI-8** | Probability Calibration Quality | **ECE 0.0226 \| Brier 0.1373** | Improved from raw ECE `0.1360` (`-83.4%`) / Brier `0.1610` | Prediction (Model) |
| **KPI-9** | Guardrail Suppression & Policy Compliance | **2,225 Suppressed (0 Violations)** | DNC: `631` \| Cooldown `<= 30d`: `1,594` \| Eligible: `4,818` | Synthetic (Documented) |
| **KPI-10** | Simulated Top-500 Net Retained 12m Value | **$50,159 (Non-Causal, 20% Base)** | `10%` Cons: `$15,484` \| `30%` Opt: `$84,833` (`$19,190` cost) | Simulated (Non-Causal) |

---

## 2. Business Requirements

### Target Stakeholders & Workflow Shift
Moving from fragmented manual CSV pulls, undifferentiated month-to-month discounting, and spreadsheet opt-out tracking (**As-Is**) to a closed-loop Customer 360 decision workbench (**To-Be**):

| Stakeholder Persona | Core Operational Objective | Primary System Interaction |
| :--- | :--- | :--- |
| **CRM & Retention Operations Manager** *(Primary)* | Maximize retained recurring revenue within bounded contact capacity (`K=500`) without causing contact fatigue. | Sizes outreach queue & strategy in Tab 3; tracks 10 KPIs, non-causal sensitivity bands, and A/B MDE feasibility. |
| **Retention Care Specialist (Agent)** | Conduct personalized retention outreach in `< 2 minutes` without switching across 5 legacy systems. | Searches Customer 360 profile in Tab 2, reviews calibrated risk + top-3 SHAP drivers, logs outcome to SQLite. |
| **Marketing & Revenue Analytics Lead** | Diagnose churn cohorts, verify calibration/leakage safety, and size causal A/B holdouts. | Audits cohort drivers (Tab 4), ablation & calibration (Tab 5), and exports balanced 50/50 A/B CSV splits (Tab 6). |
| **Data Engineering & MLOps Lead** | Guarantee deterministic, fault-isolated, zero-leakage Medallion execution. | Operates PySpark ETL & simulated replay; monitors quarantine sinks and JSON leakage audits. |
| **Data Privacy & Governance Officer** | Enforce zero-PII minimization, provenance transparency, demographic fairness, and HITL oversight. | Audits 5-tier provenance badges, 4-attribute fairness parity table, and DNC/cooldown suppression logs. |

### Functional & Non-Functional Requirements Summary
- **FR-1 – FR-8:** Immutable SHA-256 Bronze archival & zero-leakage feeds (`FR-1`), PySpark Medallion ETL & `<= 2025-12-31` leakage guard (`FR-2`), 6-model stratified benchmark & Platt calibration (`FR-3`), SHAP + ablation + 4-attribute fairness (`FR-4`), 6 transparent Value × Risk segments (`FR-5`), capacity-K NBA queue with hard DNC/30d guardrails (`FR-6`), FastAPI REST service + 6-view Streamlit CRM console (`FR-7`), and non-causal scenario simulator + `statsmodels` A/B Designer (`FR-8`).
- **NFR-1 – NFR-6:** Deterministic `seed=42` reproducibility (`NFR-1`), local batch SLA `<= 5 min` (`67.89 s` actual) & API latency `<= 500 ms` (`75–95 ms` p95 actual, `NFR-2`), `100%` fault quarantine & leakage isolation (`NFR-3`), zero real PII & parameterized SQLite queries (`NFR-4`), mandatory SHAP + Human-in-the-Loop confirmation (`NFR-5`), and `100%` automated `pytest` coverage (`NFR-6`).
- **Explicit Non-Goals:** No causal ROI claims without live A/B experimentation; no real customer PII; no unreviewed autonomous outbound messaging; no live Kafka cluster required locally.

---

## 3. Data Understanding & 5-Tier Provenance

Every column, KPI, table, and chart enforces an explicit **5-Tier Data Provenance Contract**:
1. **`OBSERVED_IBM_PUBLIC`** — Official IBM Telco Customer Churn benchmark (`7,043 × 21`, `970,457 bytes`, Apache-2.0 / IBM Cognos Sample Data, SHA-256 `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`, zero real PII).
2. **`SYNTHETIC_DOCUMENTED`** — Four deterministically seeded (`seed=42`) operational companion feeds over six pre-cutoff months (`2025-07` to `2025-12`, cutoff `2025-12-31`), generated **strictly from observable non-target covariates** (`assert 'Churn' not in features_df.columns`).
3. **`ESTIMATE_CLTV_PROXY`** — Formulaic 24-month value proxy (`MonthlyCharges × 24 × 0.70` margin).
4. **`PREDICTION_CHURN_MODEL`** — Out-of-sample Validation-calibrated LightGBM probabilities and local SHAP attributions.
5. **`SIMULATED_SCENARIO_NON_CAUSAL`** — Hypothetical retained-value bounds at assumed `10% / 20% / 30%` save rates (never claimed as causal proof).

### Observed IBM Telco Churn Concentration

| Observed Cohort Slice | Accounts | Churned | Churn Rate | Avg ARPU | Churned MRR |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Portfolio Overall** | **7,043** | **1,869** | **26.54%** | **$64.76** | **$139,131** |
| Contract: Month-to-month | 3,875 | 1,655 | 42.71% | $66.40 | $120,847 |
| Contract: One year | 1,473 | 166 | 11.27% | $65.05 | $14,118 |
| Contract: Two year | 1,695 | 48 | 2.83% | $60.77 | $4,165 |
| InternetService: Fiber optic | 3,096 | 1,297 | 41.89% | $91.50 | $114,300 |
| Tenure Band: `0–6m` | 1,481 | 784 | 52.94% | $54.74 | $49,896 |
| Tenure Band: `49m+` | 2,239 | 213 | 9.51% | $73.95 | $19,632 |

- **Authentic IBM Quality Quirk Handled:** Exactly `11` rows carry blank whitespace in `TotalCharges` exclusively at `tenure == 0`; Silver deterministically imputes `0.0` with audit flag `total_charges_was_blank = 1`.

---

## 4. System Architecture

```mermaid
flowchart LR
    subgraph Bronze["1. Bronze Layer (Immutable Raw)"]
        IBM["IBM Telco CSV<br/>7,043 x 21 | SHA-256"]
        SYN["4 Zero-Leakage Feeds<br/>Usage, Billing, Support, Campaigns"]
        LBL["Isolated Labels<br/>churn_labels_snapshot.csv"]
    end

    subgraph Silver["2. Silver Layer (PySpark 4.3.0)"]
        VAL["Explicit StructType<br/>& Quarantine Sink (25 bad)"]
        ER["Spark SQL Entity Resolution<br/>44,267 Crosswalk (100% Match)<br/>ROW_NUMBER() Dedup (106)"]
        PIT["Point-in-Time Leakage Guard<br/>event_date <= 2025-12-31<br/>50/50 Probes Blocked"]
    end

    subgraph Gold["3. Gold Lakehouse (Curated)"]
        PQ["Contract-Partitioned Parquet<br/>7,043 x 53 (0 nulls) + 6m History"]
        JSON["Audit & Benchmark JSONs<br/>Provenance, Leakage, KPIs"]
        SQL["SQLite crm_app.db<br/>Auto-Init campaign_outcomes"]
    end

    subgraph ML["4. ML, SHAP & NBA Policy"]
        MOD["6-Model Benchmark<br/>Calibrated LightGBM (0.8461 AUC)<br/>TreeExplainer SHAP"]
        NBA["6 Value x Risk Segments<br/>Hard DNC & <=30d Guardrails<br/>statsmodels A/B Designer"]
    end

    subgraph App["5. Operational CRM App"]
        UI["6-View Streamlit CRM Console<br/>app/streamlit_app.py"]
    end

    IBM --> VAL
    SYN --> VAL
    VAL --> ER --> PIT --> PQ
    LBL -.->|Late Join at Gold| PQ
    PQ --> MOD --> NBA --> UI
    JSON --> UI
    SQL <-->|Live HITL Disposition Write-Back| UI
```

---

## 5. Data Engineering (PySpark Medallion Pipeline)

Executed locally in **35.63 seconds** on Python `3.11.9` + PySpark `4.3.0` + Java `25.0.1 LTS` (`run_id = run_20261212T064938Z_e70d92`):

| Pipeline Stage | PySpark / Spark SQL Transformation Logic | Verified Run Output |
| :--- | :--- | :--- |
| **1. Schema & Quarantine** | Explicit `StructType` + domain assertions route malformed rows to `data/quarantine/<table>/` with `quarantine_reason`. | `25` malformed rows isolated (`0` crashes) |
| **2. Entity Resolution** | `UPPER(TRIM(REGEXP_REPLACE(raw_id, '[^A-Za-z0-9]', '')))` unifies `customerID`, `acct_ref` (`7590_vhveg`), and `crm_account_id` (`7590vhveg`). | `44,267` crosswalk mappings (`100.0%` match) |
| **3. Window Dedup & Repair** | `ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY extract_ts DESC) = 1`; repairs blank IBM `TotalCharges`. | `106` dups dropped, `270` keys fixed, `11` repaired |
| **4. Point-in-Time Guard** | Drops `event_date > 2025-12-31`, `category == 'Cancellation'`, and non-null `cancellation_date`. | **`50/50` blocked** (`0` remaining, `passed = True`) |
| **5. Gold Mart & Replay** | Rolling 3m `LAG` usage deltas, 6m bill shock, 30d/90d support escalations, Contract Hive partitioning (`3,875 / 1,695 / 1,473`), plus simulated replay (`39.17 s`). | `7,043 × 53` Gold (`0` nulls, `53/53` provenance) |

---

## 6. Analytics and Machine Learning

Deterministic **Stratified 60/20/20 Split** (`Train = 4,225`, `Val = 1,409`, `Test = 1,409`, `seed = 42`) over **44 verified features** (`24` observed + `20` synthetic; `0` forbidden columns), with Validation-only **Platt/Sigmoid calibration**:

| Model Candidate (`*` Champion) | Val AUC | Test AUC | PR-AUC | Brier (Raw → Cal) | ECE (Raw → Cal) | P@500 | R@500 | Lift@500 |
| :--- | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: |
| Dummy Baseline (Prior) | 0.5000 | 0.5000 | 0.2654 | `0.1950 → 0.1950` | `0.0001 → 0.0001` | 31.0% | 8.3% | 1.17× |
| Rule Heuristic Baseline | 0.8221 | 0.8319 | 0.6252 | `0.1683 → 0.1428` | `0.1257 → 0.0257` | 78.0% | 20.9% | 2.94× |
| Logistic Regression (Balanced) | 0.8250 | 0.8437 | 0.6473 | `0.1626 → 0.1371` | `0.1394 → 0.0341` | 75.0% | 20.1% | 2.83× |
| **LightGBM (Balanced) `*`** | **0.8286** | **0.8461** | **0.6584** | **`0.1610 → 0.1373`** | **`0.1360 → 0.0226`** | **80.0%** | **21.4%** | **3.01×** |
| XGBoost (Balanced) | 0.8300 | 0.8455 | 0.6589 | `0.1608 → 0.1374` | `0.1349 → 0.0216` | 81.0% | 21.7% | 3.05× |
| LightGBM + In-Fold SMOTE *(Honest Exp.)* | 0.8226 | 0.8402 | 0.6436 | `0.1431 → 0.1400` | `0.0536 → 0.0265` | 78.0% | 20.9% | 2.94× |

- **Zero-Leakage Ablation Proof:** Observed-IBM-Only (`24` features, Holdout ROC-AUC `0.8470`, Lift@500 `3.01×`) vs. Full-C360 (`44` features, ROC-AUC `0.8461`, Lift@500 `3.01×`) yields **`ΔROC-AUC = -0.0009`** (`|Δ| < 0.05` → **PASS**).
- **SHAP Explainability:** All **top-9 global SHAP drivers** are authentic `OBSERVED_IBM_PUBLIC` features (`Contract` `0.776`, `tenure` `0.377`, `PaymentMethod` `0.185`, `InternetService` `0.174`, `TechSupport` `0.172`, `OnlineSecurity` `0.140`), with plain-English top-3 reason codes stored per customer.
- **Tenure-Cohort Robustness (Holdout):** `0–12m` AUC `0.7863`, `13–24m` AUC `0.8377`, `25–48m` AUC `0.7777`, `49m+` AUC `0.8313`.

---

## 7. Application & Operational CRM Workflow

The live **Streamlit CRM Workbench** (`app/streamlit_app.py`) renders a forced light-theme executive layout with a persistent **Data Status Strip**, **5-Tier Provenance Legend**, global sidebar scope filters, and **6 operational views**:

| Tab | View Module | Operational Capability |
| :--- | :--- | :--- |
| **1. Executive Overview & 10 KPIs** | `app/views/overview.py` | 10 provenance-badged KPI cards, Value × Risk exposure heatmap/bubble chart, and contract portfolio health. |
| **2. Customer 360 & Agent Console** | `app/views/customer_360.py` | Account lookup (`7590-VHVEG` or `7590VHVEG`), provenance-separated cards, local SHAP drivers, 6m telemetry timeline, NBA card, and live SQLite outcome form. |
| **3. Capacity Planning & NBA Queue** | `app/views/nba_capacity.py` | Dynamic Capacity `K` (`100–2,000`), Precision/Recall/Lift targeting curve, DNC/Cooldown guardrail funnel, CSV worklist export, and non-causal scenario sensitivity tool. |
| **4. Segmentation & Churn Drivers** | `app/views/segmentation_drivers.py` | 6 transparent Value × Risk segments, exploratory K-Means (`k=4`, silhouette `0.2732`) diagnostic crosstab, and lifecycle cohort churn drivers. |
| **5. Model Governance & Fairness** | `app/views/model_governance.py` | 6-model benchmark leaderboard, ablation proof, calibration reliability plot, FP/FN error analysis, 4-attribute fairness audit, and explicit limitations panel. |
| **6. A/B Experiment & Campaign Tracker** | `app/views/ab_and_campaigns.py` | Interactive `statsmodels` Power/MDE calculator, 50/50 stratified randomization balance check (`935 / 935`, CSV download), and live SQLite `campaign_outcomes` log. |

---

## 8. Testing and Governance

- **Automated Verification (`29 / 29 pytest PASSED` in `49.09 s`, `10 / 10 UATs PASS`):** Covers PySpark unit transforms (`6/6`), raw immutability + data quality + leakage/replay (`8/8`), ML splits + calibration + exact `7,043/7,043` Gold-vs-NBA eligibility parity + A/B balance (`7/7`), and isolated FastAPI `TestClient` (`75–95 ms` p95) + headless Streamlit `AppTest` (`8/8`).
- **Subgroup Fairness Audit (Holdout Test, K=500 cutoff `p >= 0.6598`):**

| Attribute | Subgroups (`n_test`) | Obs. Churn | ΔTPR | ΔFPR | DPR | Governance Status |
| :--- | :--- | :---: | ---: | ---: | ---: | :--- |
| **`gender`** | Female (`716`) / Male (`693`) | `25.7% / 27.4%` | `0.62 pp` | `0.31 pp` | `0.985` | **PASS** |
| **`SeniorCitizen`** | Non-Senior (`1,175`) / Senior (`234`) | `23.7% / 40.6%` | `1.82 pp` | `0.93 pp` | `0.657` | Monitored (`4.62 pp` calib gap queued for Phase 1) |
| **`Partner`** | No (`705`) / Yes (`704`) | `32.9% / 20.2%` | `14.01 pp` | `1.01 pp` | `0.303` | **FLAGGED** (`>5 pp` TPR; base-rate driven) |
| **`Dependents`** | No (`1,009`) / Yes (`400`) | `31.8% / 13.2%` | `15.84 pp` | `1.16 pp` | `0.156` | **FLAGGED** (`>5 pp` TPR; base-rate driven) |

- **Privacy, Security & Responsible AI:** Zero real PII, parameterized SQLite `?` bindings, non-causal scenario disclaimers, hard DNC/cooldown fatigue prevention, Human-in-the-Loop disposition confirmation, and transparent AI-assisted engineering disclosure.

---

## 9. Business Evaluation, NBA Policy & A/B Experiment Design

### Transparent 6-Segment Value × Risk Policy (`7,043` Subscribers)

| Business Segment | Customers (%) | Eligible / Suppressed | Obs. Churn | Mean p | Total ARR | Exp. 12m Value at Risk |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: |
| **VIP At-Risk** | `588` (`8.3%`) | `363 / 225` | `69.7%` | `61.7%` | `$674,931` | `$415,549` |
| **Core At-Risk** | `814` (`11.6%`) | `504 / 310` | `67.6%` | `62.1%` | `$711,188` | `$442,982` |
| **Low-Value At-Risk** | `180` (`2.6%`) | `124 / 56` | `62.8%` | `60.1%` | `$79,150` | `$47,408` |
| **High-Value Watchlist** | `530` (`7.5%`) | `342 / 188` | `35.9%` | `37.6%` | `$624,919` | `$234,482` |
| **Growth Nurture** | `836` (`11.9%`) | `537 / 299` | `35.8%` | `36.6%` | `$544,114` | `$202,091` |
| **Loyal Champions** | `4,095` (`58.1%`) | `2,948 / 1,147` | `7.5%` | `9.2%` | `$2,839,097` | `$279,057` |

- **Non-Causal Top-500 Sensitivity (`$19,190` Action Cost, `$346,743` Exp. 12m Exposure):**
  - Conservative (`10%` save): **`$15,484`** net 12m ARR (`0.81×` ROI) | Base (`20%` save): **`$50,159`** (`2.61×` ROI) | Optimistic (`30%` save): **`$84,833`** (`4.42×` ROI).
- **Causal A/B Holdout Experiment (`statsmodels.stats.power.NormalIndPower`, `α = 0.05`, 80% power):** Balanced 50/50 stratified split over all `1,870` actionable eligible accounts (`935` Treatment / `935` Control, `max |SMD| = 0.0248`, `min χ² p = 0.0992`) delivers **`6.46 pp` MDE** in 1 cycle (`1,565`/arm for `5 pp` MDE across 2 cycles).
- **Cloud Cost Scaling:** `$0/month` locally; scaling to a 250k-subscriber mid-market carrier costs **~$150/month on AWS** or **~$142/month on GCP** (`~$95–$105/month` with spot/business-hours scaling).

---

## 10. Conclusion, Roadmap & Group 7 Contributions

### Limitations & 3-Phase Production Roadmap
- **Key Limitations:** Cross-sectional base snapshot, zero-target synthetic companion telemetry, omitted competitor/outage/CSAT signals, uniform `70%` CLTV proxy margin, and single-cycle capacity budgeting.
- **Phase 1 (Weeks 1–4):** Shadow-mode nightly telecom scoring, `SeniorCitizen` recalibration, and pilot agent onboarding.
- **Phase 2 (Weeks 5–12):** Managed PostgreSQL + Airflow/MLflow orchestration and live 50/50 randomized A/B causal holdout.
- **Phase 3 (Months 4–6):** Kafka/Spark Structured Streaming triggers and causal uplift models (T-Learner / Causal Forest) targeting true Persuadables.

### Group 7 Individual Contributions

| # | Student Name | Roll No. | Primary Project 7 Ownership Scope |
| :-: | :--- | :---: | :--- |
| 1 | **ABINESH S** | `2548302` | System Architecture, PySpark Big Data Pipeline & Lakehouse Engineering (Bronze→Silver→Gold, ER, Leakage Guard, Hive Parquet/SQLite) |
| 2 | **TEJASWINI KAILAS FULPAGARE** | `2548338` | Business Requirements, Stakeholder Analysis, Dataset Card, Data Profiling, Quality Audits & Ethical/Bias Assessment |
| 3 | **T MONIKA SHREE** | `2548329` | Churn Prediction Modeling, Imbalance Handling, Probability Calibration, Leakage Ablation & TreeExplainer SHAP |
| 4 | **SHAMATMIKA R** | `2548333` | Customer Segmentation, Next-Best-Action Policy Engine, Capacity Optimization, Non-Causal Scenarios & A/B Experiment Design |
| 5 | **KARLIN FRANCIS** | `2548316` | Streamlit CRM Workbench (`6` Views), FastAPI Scoring & Outcome Tracking Service, User Journey & Cloud Deployment |
| 6 | **SOWMYA N** | `2548337` | Automated Testing (`29/29 pytest`, `10/10 UAT`), Responsible AI & Subgroup Fairness Audit, Privacy/Security, Runbook, Cost & Roadmap |

---

## Quickstart & Deployment Layout

### Repository Contents (Minimal Streamlit Deployment Tree)
```text
Customer-360/
├── .streamlit/config.toml            # Forced light-theme executive styling
├── app/
│   ├── streamlit_app.py              # Main Streamlit Community Cloud entrypoint
│   ├── data_access.py                # mtime-cached Parquet/JSON loader + auto-init SQLite
│   └── views/                        # 6 operational CRM tabs + shared UI primitives
├── configs/config.yaml               # Central snapshot, capacity, cooldown & path config
├── data/curated/                     # Curated Gold Parquet + ML/NBA/KPI JSON artifacts (~4.1 MB)
├── src/
│   ├── data/config_loader.py         # Portable repository path resolver
│   └── nba/ab_experiment_designer.py # Live statsmodels Power/MDE & stratified randomization engine
├── requirements.txt                  # Lightweight 8-package Streamlit Cloud dependency list
└── README.md                         # Project 7 (Group 7) technical documentation
```

### Run Locally
```bash
git clone https://github.com/AbineshSenthil/Customer-360.git
cd Customer-360
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

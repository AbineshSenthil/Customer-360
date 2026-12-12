"""A/B Retention Experiment Power, MDE & Stratified Randomization Designer (Stretch Goal).

Uses statsmodels `NormalIndPower` (two-proportion z-test with Cohen's h effect size) to
size statistically valid holdout retention experiments and perform stratified
Treatment/Control randomization with formal covariate balance checks (SMD & chi-square).

Runnable via:
    python -m src.nba.ab_experiment_designer
"""

from __future__ import annotations

import json
import logging
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

from src.data.config_loader import load_config, resolve_path

logger = logging.getLogger(__name__)


def _validate_proportion(val: float, name: str) -> float:
    f = float(val)
    if not (0.0 < f < 1.0):
        raise ValueError(f"{name} must be strictly between 0 and 1, got {val}")
    return f


def required_sample_size_per_arm(
    baseline_churn_rate: float,
    mde_abs: float,
    alpha: float = 0.05,
    power: float = 0.80,
    ratio: float = 1.0,
    alternative: str = "two-sided",
) -> int:
    """Compute required sample size per arm (control arm n1) for a two-proportion z-test.

    Models a retention intervention reducing churn from `baseline_churn_rate` (p0) to
    `p1 = baseline_churn_rate - mde_abs`.

    Args:
        baseline_churn_rate: Expected control-group churn probability (0 < p0 < 1).
        mde_abs: Absolute Minimum Detectable Effect in probability units (e.g., 0.03 = 3 pp).
        alpha: Type-I significance level (default 0.05).
        power: Statistical power 1 - beta (default 0.80).
        ratio: Ratio of treatment arm size to control arm size (n_treat / n_ctrl, default 1.0).
        alternative: 'two-sided', 'larger', or 'smaller'.

    Returns:
        Integer sample size required per control arm (ceiling rounded).
    """
    p0 = _validate_proportion(baseline_churn_rate, "baseline_churn_rate")
    alpha_f = _validate_proportion(alpha, "alpha")
    power_f = _validate_proportion(power, "power")
    mde = float(mde_abs)
    if mde <= 0.0:
        raise ValueError(f"mde_abs must be > 0, got {mde_abs}")
    if ratio <= 0.0:
        raise ValueError(f"ratio must be > 0, got {ratio}")

    p1 = max(1e-4, p0 - mde)
    if p1 >= p0:
        raise ValueError(f"Invalid target rate p1={p1} relative to baseline p0={p0}")

    effect_h = abs(float(proportion_effectsize(p0, p1)))
    if effect_h <= 1e-9:
        raise ValueError("Effect size is effectively zero; increase mde_abs.")

    analysis = NormalIndPower()
    n_per_arm = analysis.solve_power(
        effect_size=effect_h,
        nobs1=None,
        alpha=alpha_f,
        power=power_f,
        ratio=float(ratio),
        alternative=alternative,
    )
    if not np.isfinite(n_per_arm) or n_per_arm <= 0:
        raise RuntimeError(f"Could not solve finite sample size for p0={p0}, mde={mde}")
    return int(math.ceil(float(n_per_arm)))


def minimum_detectable_effect(
    baseline_churn_rate: float,
    n_per_arm: int,
    alpha: float = 0.05,
    power: float = 0.80,
    ratio: float = 1.0,
    alternative: str = "two-sided",
) -> float:
    """Compute absolute Minimum Detectable Effect (MDE in churn rate reduction) for fixed n_per_arm.

    Inverts Cohen's h analytically:
        h = 2 * arcsin(sqrt(p0)) - 2 * arcsin(sqrt(p1))
        => p1 = sin(max(0, arcsin(sqrt(p0)) - h / 2))^2
        => mde_abs = p0 - p1
    """
    p0 = _validate_proportion(baseline_churn_rate, "baseline_churn_rate")
    alpha_f = _validate_proportion(alpha, "alpha")
    power_f = _validate_proportion(power, "power")
    n1 = int(n_per_arm)
    if n1 < 2:
        raise ValueError(f"n_per_arm must be >= 2, got {n_per_arm}")

    analysis = NormalIndPower()
    req_h = float(
        analysis.solve_power(
            effect_size=None,
            nobs1=float(n1),
            alpha=alpha_f,
            power=power_f,
            ratio=float(ratio),
            alternative=alternative,
        )
    )
    if not np.isfinite(req_h) or req_h <= 0:
        return round(p0, 6)

    phi0 = math.asin(math.sqrt(p0))
    phi1 = phi0 - (abs(req_h) / 2.0)
    if phi1 <= 0.0:
        # Even reducing churn to 0% cannot reach target power at this tiny sample size
        return round(p0, 6)

    p1 = math.sin(phi1) ** 2
    mde_abs = max(0.0, p0 - p1)
    return round(float(mde_abs), 6)


def compute_achieved_power(
    baseline_churn_rate: float,
    mde_abs: float,
    n_per_arm: int,
    alpha: float = 0.05,
    ratio: float = 1.0,
    alternative: str = "two-sided",
) -> float:
    """Compute achieved statistical power given baseline churn rate, MDE, and per-arm sample size."""
    p0 = _validate_proportion(baseline_churn_rate, "baseline_churn_rate")
    alpha_f = _validate_proportion(alpha, "alpha")
    p1 = max(1e-4, p0 - float(mde_abs))
    effect_h = abs(float(proportion_effectsize(p0, p1)))
    if effect_h <= 1e-9 or n_per_arm < 2:
        return 0.0
    analysis = NormalIndPower()
    pwr = float(
        analysis.power(
            effect_size=effect_h,
            nobs1=float(n_per_arm),
            alpha=alpha_f,
            ratio=float(ratio),
            alternative=alternative,
        )
    )
    return round(float(np.clip(pwr, 0.0, 1.0)), 4)


def build_power_curve(
    baseline_churn_rate: float,
    mde_values: Optional[Sequence[float]] = None,
    alpha: float = 0.05,
    power: float = 0.80,
    ratio: float = 1.0,
    available_eligible_pool: Optional[int] = None,
) -> pd.DataFrame:
    """Build an MDE-to-Sample-Size power design curve DataFrame.

    Args:
        baseline_churn_rate: Control baseline churn probability (e.g., 0.2654 or segment rate).
        mde_values: Sequence of absolute MDE reductions (defaults to 1 pp .. 12 pp).
        alpha: Significance level (default 0.05).
        power: Target statistical power (default 0.80).
        ratio: Treatment/control allocation ratio (default 1.0 for 50/50 split).
        available_eligible_pool: Optional total eligible customer count to compute feasibility & power.

    Returns:
        DataFrame with columns:
            mde_abs, mde_pct_points, mde_relative_pct, baseline_churn_rate,
            target_treatment_churn_rate, cohens_h, required_n_per_arm,
            required_n_treatment, required_total_n, power_at_available_pool, feasible
    """
    p0 = _validate_proportion(baseline_churn_rate, "baseline_churn_rate")
    if mde_values is None:
        raw_grid = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12]
        mde_list = [m for m in raw_grid if m < p0 - 0.005]
        if not mde_list:
            mde_list = [round(p0 * f, 4) for f in (0.10, 0.20, 0.30, 0.40, 0.50)]
    else:
        mde_list = [float(m) for m in mde_values if 0.0 < float(m) < p0]

    avail_n1 = (
        max(2, int(available_eligible_pool / (1.0 + ratio)))
        if available_eligible_pool is not None and available_eligible_pool >= 4
        else None
    )

    rows: List[Dict[str, Any]] = []
    for mde in mde_list:
        p1 = max(1e-4, p0 - mde)
        h = abs(float(proportion_effectsize(p0, p1)))
        n_ctrl = required_sample_size_per_arm(
            baseline_churn_rate=p0, mde_abs=mde, alpha=alpha, power=power, ratio=ratio
        )
        n_treat = int(math.ceil(n_ctrl * ratio))
        n_tot = n_ctrl + n_treat
        pwr_avail = (
            compute_achieved_power(p0, mde, avail_n1, alpha=alpha, ratio=ratio)
            if avail_n1 is not None
            else None
        )
        feasible = (
            bool(n_tot <= int(available_eligible_pool))
            if available_eligible_pool is not None
            else None
        )
        rows.append(
            {
                "mde_abs": round(mde, 4),
                "mde_pct_points": round(mde * 100.0, 2),
                "mde_relative_pct": round((mde / p0) * 100.0, 1),
                "baseline_churn_rate": round(p0, 4),
                "target_treatment_churn_rate": round(p1, 4),
                "cohens_h": round(h, 4),
                "required_n_per_arm": n_ctrl,
                "required_n_treatment": n_treat,
                "required_total_n": n_tot,
                "power_at_available_pool": pwr_avail,
                "feasible": feasible,
            }
        )
    return pd.DataFrame(rows)


def build_power_vs_sample_curve(
    baseline_churn_rate: float,
    mde_abs: float,
    n_per_arm_values: Optional[Sequence[int]] = None,
    alpha: float = 0.05,
    ratio: float = 1.0,
) -> pd.DataFrame:
    """Build achieved statistical power curve across per-arm sample sizes for a fixed MDE."""
    p0 = _validate_proportion(baseline_churn_rate, "baseline_churn_rate")
    if n_per_arm_values is None:
        n_per_arm_values = [100, 200, 300, 500, 750, 1000, 1500, 2000, 3000, 4000]

    rows = []
    for n1 in n_per_arm_values:
        n_int = max(2, int(n1))
        rows.append(
            {
                "n_per_arm": n_int,
                "total_sample_size": int(n_int + math.ceil(n_int * ratio)),
                "achieved_power": compute_achieved_power(
                    p0, mde_abs, n_int, alpha=alpha, ratio=ratio
                ),
                "mde_at_80pct_power": minimum_detectable_effect(
                    p0, n_int, alpha=alpha, power=0.80, ratio=ratio
                ),
            }
        )
    return pd.DataFrame(rows)


def assign_stratified_ab_groups(
    eligible_df: pd.DataFrame,
    segment_col: str = "segment_name",
    treatment_ratio: float = 0.5,
    seed: int = 42,
    balance_covariates: Optional[Sequence[str]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Assign eligible customers to Treatment vs Control via stratified randomization + balance checks.

    Guarantees:
    - Automatically excludes any customer marked `is_contact_eligible == False` or `dnc_flag == 1`
      if those columns are present.
    - Deterministically randomizes within each stratum (`segment_col`) using `seed`.
    - Computes Standardized Mean Differences (SMD) for numeric covariates and Chi-Square
      p-values for categorical covariates to verify randomization balance.

    Returns:
        Tuple of (assigned_df, balance_summary_dict).
    """
    if not (0.05 <= float(treatment_ratio) <= 0.95):
        raise ValueError(f"treatment_ratio must be in [0.05, 0.95], got {treatment_ratio}")

    df = eligible_df.copy().reset_index(drop=True)
    initial_n = len(df)

    # Hard guardrail defense: never randomize DNC or ineligible accounts
    if "is_contact_eligible" in df.columns:
        df = df[df["is_contact_eligible"].astype(bool)].copy()
    if "dnc_flag" in df.columns:
        df = df[pd.to_numeric(df["dnc_flag"], errors="coerce").fillna(0).astype(int) == 0].copy()
    df = df.reset_index(drop=True)

    if len(df) == 0:
        df["ab_group"] = pd.Series(dtype=str)
        df["treatment_flag"] = pd.Series(dtype=int)
        df["randomization_seed"] = pd.Series(dtype=int)
        return df, {
            "total_assigned": 0,
            "n_treatment": 0,
            "n_control": 0,
            "overall_balance_passed": True,
            "numeric_balance": [],
            "categorical_balance": [],
        }

    # Sort deterministically by customer_id if present before stratified shuffling
    if "customer_id" in df.columns:
        df = df.sort_values("customer_id").reset_index(drop=True)

    rng = np.random.default_rng(int(seed))
    groups = np.empty(len(df), dtype=object)

    if segment_col in df.columns:
        strata_iter = df.groupby(segment_col, sort=True).groups.items()
    else:
        strata_iter = [("All", df.index)]

    stratum_counts: List[Dict[str, Any]] = []
    for stratum_name, idxs in strata_iter:
        idx_arr = np.asarray(list(idxs), dtype=int)
        perm = rng.permutation(idx_arr)
        n_s = len(perm)
        n_treat = int(round(n_s * float(treatment_ratio)))
        # Keep both arms represented if stratum has >= 2 rows
        if n_s >= 2:
            n_treat = max(1, min(n_s - 1, n_treat))
        groups[perm[:n_treat]] = "Treatment"
        groups[perm[n_treat:]] = "Control"
        stratum_counts.append(
            {
                "stratum": str(stratum_name),
                "total": n_s,
                "treatment": n_treat,
                "control": n_s - n_treat,
                "treatment_share": round(float(n_treat / max(1, n_s)), 4),
            }
        )

    df["ab_group"] = groups
    df["treatment_flag"] = (df["ab_group"] == "Treatment").astype(int)
    df["randomization_seed"] = int(seed)

    # ------------------------------------------------------------------
    # FORMAL COVARIATE BALANCE CHECKS (SMD + CHI-SQUARE)
    # ------------------------------------------------------------------
    treat_df = df[df["treatment_flag"] == 1]
    ctrl_df = df[df["treatment_flag"] == 0]

    default_num_covs = [
        "churn_prob_calibrated",
        "MonthlyCharges",
        "annualized_revenue",
        "tenure",
        "tickets_last_90d",
    ]
    default_cat_covs = [segment_col, "Contract", "InternetService", "gender", "SeniorCitizen"]

    if balance_covariates is not None:
        num_covs = [c for c in balance_covariates if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
        cat_covs = [c for c in balance_covariates if c in df.columns and not pd.api.types.is_numeric_dtype(df[c])]
    else:
        num_covs = [c for c in default_num_covs if c in df.columns]
        cat_covs = list(dict.fromkeys([c for c in default_cat_covs if c in df.columns]))

    numeric_balance: List[Dict[str, Any]] = []
    max_abs_smd = 0.0
    for col in num_covs:
        t_vals = pd.to_numeric(treat_df[col], errors="coerce").dropna().to_numpy(dtype=float)
        c_vals = pd.to_numeric(ctrl_df[col], errors="coerce").dropna().to_numpy(dtype=float)
        if len(t_vals) < 2 or len(c_vals) < 2:
            continue
        t_mean, c_mean = float(t_vals.mean()), float(c_vals.mean())
        t_var, c_var = float(t_vals.var(ddof=1)), float(c_vals.var(ddof=1))
        pooled_sd = math.sqrt(max(1e-12, 0.5 * (t_var + c_var)))
        smd = (t_mean - c_mean) / pooled_sd if pooled_sd > 1e-9 else 0.0
        max_abs_smd = max(max_abs_smd, abs(smd))
        numeric_balance.append(
            {
                "covariate": col,
                "treatment_mean": round(t_mean, 4),
                "control_mean": round(c_mean, 4),
                "smd": round(float(smd), 4),
                "abs_smd": round(float(abs(smd)), 4),
                "balanced_smd_lt_0_10": bool(abs(smd) < 0.10),
            }
        )

    categorical_balance: List[Dict[str, Any]] = []
    min_chi2_p = 1.0
    for col in cat_covs:
        ct = pd.crosstab(df[col].astype(str), df["ab_group"])
        if ct.shape[0] < 2 or ct.shape[1] < 2:
            continue
        chi2_stat, p_val, dof, _ = chi2_contingency(ct)
        min_chi2_p = min(min_chi2_p, float(p_val))
        categorical_balance.append(
            {
                "covariate": col,
                "chi2_statistic": round(float(chi2_stat), 4),
                "degrees_of_freedom": int(dof),
                "p_value": round(float(p_val), 4),
                "balanced_p_ge_0_05": bool(p_val >= 0.05),
            }
        )

    n_treat_total = int(len(treat_df))
    n_ctrl_total = int(len(ctrl_df))
    overall_passed = bool(
        all(r["balanced_smd_lt_0_10"] for r in numeric_balance)
        and all(
            r["balanced_p_ge_0_05"]
            for r in categorical_balance
            if r["covariate"] == segment_col
        )
    )

    balance_summary: Dict[str, Any] = {
        "seed": int(seed),
        "segment_col": segment_col,
        "requested_treatment_ratio": float(treatment_ratio),
        "actual_treatment_ratio": round(float(n_treat_total / max(1, len(df))), 4),
        "input_rows": initial_n,
        "ineligible_filtered_out": initial_n - len(df),
        "total_assigned": int(len(df)),
        "n_treatment": n_treat_total,
        "n_control": n_ctrl_total,
        "max_abs_smd": round(float(max_abs_smd), 4),
        "min_chi2_p_value": round(float(min_chi2_p), 4),
        "overall_balance_passed": overall_passed,
        "strata_allocation": stratum_counts,
        "numeric_balance": numeric_balance,
        "categorical_balance": categorical_balance,
    }
    return df, balance_summary


def run_ab_design_cli(config_path: str | Path | None = None) -> Dict[str, Any]:
    """Generate a ready-to-use A/B experiment design JSON using curated NBA pool if present."""
    cfg = load_config(config_path)
    curated_dir = resolve_path(cfg, "curated")
    seed = int(cfg["random_seed"])
    nba_path = curated_dir / "nba_recommendations.parquet"

    if nba_path.exists():
        nba_df = pd.read_parquet(nba_path)
        actionable = nba_df[
            nba_df["is_contact_eligible"].astype(bool)
            & (nba_df["recommended_action"].astype(str) != "Monitor Only — No Outreach Needed")
        ].copy()
        pool_n = int(len(actionable))
        baseline_rate = float(actionable["churn_prob_calibrated"].mean()) if pool_n > 0 else 0.2654
        _, balance = assign_stratified_ab_groups(actionable, segment_col="segment_name", treatment_ratio=0.5, seed=seed)
    else:
        pool_n = 2500
        baseline_rate = 0.2654
        balance = {"note": "nba_recommendations.parquet not yet generated; using illustrative pool."}

    power_df = build_power_curve(
        baseline_churn_rate=baseline_rate,
        alpha=0.05,
        power=0.80,
        available_eligible_pool=pool_n,
    )
    mde_at_pool = minimum_detectable_effect(
        baseline_churn_rate=baseline_rate,
        n_per_arm=max(2, pool_n // 2),
        alpha=0.05,
        power=0.80,
    )
    n_for_5pp = required_sample_size_per_arm(
        baseline_churn_rate=baseline_rate,
        mde_abs=0.05,
        alpha=0.05,
        power=0.80,
    )

    payload: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_churn_rate_actionable_pool": round(baseline_rate, 4),
        "available_actionable_eligible_pool": pool_n,
        "alpha": 0.05,
        "power": 0.80,
        "mde_achievable_at_pool_50_50": mde_at_pool,
        "required_n_per_arm_for_5pp_mde": n_for_5pp,
        "power_curve": power_df.to_dict(orient="records"),
        "stratified_balance_check": balance,
    }
    if curated_dir.exists():
        out_path = curated_dir / "ab_experiment_design.json"
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    )
    res = run_ab_design_cli()
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

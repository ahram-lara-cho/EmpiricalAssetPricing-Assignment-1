"""
partA_factor_loadings.py
─────────────────────────────────────────────────────────────────────────────
Part A-3 & A-4  |  Rolling OLS factor-loading estimation
─────────────────────────────────────────────────────────────────────────────
Covers:
  • Rolling 24-month OLS to estimate seven-factor betas  (Part A-3)
  • Building the stock-month panel of loadings + returns  (Part A-4)

Methodology
───────────
For each stock-month (permno, t) the following time-series OLS is estimated:

    excess_ret_{i,s} = α_i + β_i · F_s + ε_{i,s}
                       s ∈ {t-24, …, t-1}   (strictly past, no look-ahead)

where F_s is the (7×1) vector of factor realisations at month s.

We require at least MIN_OBS = 10 valid observations in the window; otherwise
the beta estimate is discarded (Fama & MacBeth 1973, JPE).

Performance note
────────────────
The inner loop is vectorised at the stock level using NumPy's linalg.solve
(O(K³) per regression, K=7), avoiding Python-level loops over individual
observations.  On a typical laptop this completes in 3–6 minutes for
~6,000 stocks × ~72 months.
"""

import os
import pandas as pd
import numpy as np

from src.config import (
    ROLLING_WINDOW, MIN_OBS,
    ALL_FACTORS,
    LOADING_START, LOADING_END,
    DATA_DIR,
)


# ═══════════════════════════════════════════════════════════════════════════════
# Part A-3  ·  Rolling OLS helper (per stock)
# ═══════════════════════════════════════════════════════════════════════════════

def _rolling_ols_one_stock(
    stock_df: pd.DataFrame,
    target_idx_set: set[int],
    idx_to_ym: dict,
    factor_cols: list[str],
) -> list[tuple]:
    """
    Run rolling OLS for a single stock across all target months.

    Parameters
    ──────────
    stock_df       : rows for one permno, sorted by month_idx
    target_idx_set : integer month indices for which we want betas
    idx_to_ym      : mapping from integer index back to Period
    factor_cols    : factor column names (7 factors)

    Returns
    ───────
    list of (permno, t_idx, betas_array) tuples
    """
    permno      = stock_df["permno"].iloc[0]
    midx_arr    = stock_df["month_idx"].values
    y_arr       = stock_df["excess_ret"].to_numpy(dtype=float)
    X_arr       = stock_df[factor_cols].to_numpy(dtype=float)

    # Build lookup: month_idx → list of row positions within stock_df
    idx_to_pos: dict[int, list[int]] = {}
    for pos, midx in enumerate(midx_arr):
        idx_to_pos.setdefault(int(midx), []).append(pos)

    available = sorted(idx_to_pos.keys())
    results   = []

    for t_idx in target_idx_set:
        # Window: [t_idx - ROLLING_WINDOW, t_idx - 1]  (strictly past)
        win_start = t_idx - ROLLING_WINDOW
        win_end   = t_idx - 1

        # Gather all row positions that fall inside the window
        positions = []
        for midx in available:
            if midx < win_start:
                continue
            if midx > win_end:
                break
            positions.extend(idx_to_pos[midx])

        # Require minimum number of observations
        if len(positions) < MIN_OBS:
            continue

        pos_arr = np.array(positions)
        y       = y_arr[pos_arr]
        X       = X_arr[pos_arr]

        # Prepend a column of ones for the intercept
        X_c = np.column_stack([np.ones(len(y)), X])

        # OLS via normal equations: β = (X'X)^{-1} X'y
        # np.linalg.solve is faster and more numerically stable than lstsq
        # for well-conditioned systems (K=7 factors).
        try:
            betas_all = np.linalg.solve(X_c.T @ X_c, X_c.T @ y)
        except np.linalg.LinAlgError:
            # Skip singular design matrices (e.g. collinear factors)
            continue

        # betas_all[0] is the intercept; we store only the slope betas
        results.append((permno, t_idx, betas_all[1:]))

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# Part A-3  ·  Estimate rolling betas for all stocks
# ═══════════════════════════════════════════════════════════════════════════════

def estimate_rolling_betas(merged: pd.DataFrame) -> pd.DataFrame:
    """
    Estimate seven-factor loadings via rolling 24-month OLS for every
    stock-month in the LOADING_START – LOADING_END window.

    Parameters
    ──────────
    merged : output of data.build_merged_dataset()

    Returns
    ───────
    betas_df : DataFrame with columns
               permno, ym, beta_Mkt-RF, beta_SMB, beta_HML,
               beta_RMW, beta_CMA, beta_Mom, beta_CAT
    """
    # ── Prepare clean working copy ─────────────────────────────────────────
    # Drop rows where any factor or excess return is missing — these cannot
    # contribute to a valid regression window.
    df = merged[["permno", "ym", "excess_ret"] + ALL_FACTORS].copy()
    df = df.dropna().sort_values(["permno", "ym"]).reset_index(drop=True)

    # ── Create integer month index ─────────────────────────────────────────
    # Using integers instead of Period objects for fast window arithmetic.
    all_months  = sorted(df["ym"].unique())
    month_to_idx = {m: i for i, m in enumerate(all_months)}
    idx_to_ym    = {i: m for m, i in month_to_idx.items()}
    df["month_idx"] = df["ym"].map(month_to_idx)

    # ── Determine target months ────────────────────────────────────────────
    # We estimate betas only for months in [LOADING_START, LOADING_END].
    # This implicitly enforces the 24-month burn-in: the first target month
    # (2019-01) needs data back to 2017-01, which is the start of CRSP.
    target_start  = pd.Period(LOADING_START, "M")
    target_end    = pd.Period(LOADING_END,   "M")
    target_months = [m for m in all_months if target_start <= m <= target_end]
    target_idx_set = set(month_to_idx[m] for m in target_months)

    print(
        f"[BETAS] Target months: {len(target_months)} "
        f"({target_months[0]} – {target_months[-1]})"
    )

    # ── Rolling regression loop (vectorised per stock) ─────────────────────
    beta_cols   = [f"beta_{f}" for f in ALL_FACTORS]
    all_results = []
    grouped     = df.groupby("permno")
    n_stocks    = len(grouped)

    for i, (_, stock_df) in enumerate(grouped):
        if (i + 1) % 1_000 == 0:
            print(f"  [{i+1:,}/{n_stocks:,}] stocks processed …")

        stock_df = stock_df.sort_values("month_idx").reset_index(drop=True)
        results  = _rolling_ols_one_stock(
            stock_df, target_idx_set, idx_to_ym, ALL_FACTORS
        )
        all_results.extend(results)

    if not all_results:
        raise ValueError(
            "No valid rolling regressions produced. "
            "Check that merged dataset covers the required date range."
        )

    # ── Assemble output DataFrame ──────────────────────────────────────────
    rows = [
        [permno, idx_to_ym[t_idx]] + list(betas)
        for permno, t_idx, betas in all_results
    ]
    betas_df = pd.DataFrame(rows, columns=["permno", "ym"] + beta_cols)
    betas_df["permno"] = betas_df["permno"].astype(int)

    print(
        f"[BETAS] {len(betas_df):,} stock-month obs | "
        f"{betas_df['permno'].nunique():,} unique stocks | "
        f"{betas_df['ym'].min()} – {betas_df['ym'].max()}"
    )
    return betas_df


# ═══════════════════════════════════════════════════════════════════════════════
# Part A-3  ·  Winsorise estimated betas
# ═══════════════════════════════════════════════════════════════════════════════

def winsorize_betas(betas_df: pd.DataFrame) -> pd.DataFrame:
    """
    Winsorise estimated betas at the 1 %/99 % level across the full panel.

    Extreme beta estimates can arise from very short estimation windows
    (close to MIN_OBS = 10) or near-multicollinear factor realizations.
    Full-panel (not month-by-month) winsorisation is used for betas because
    betas are slow-moving stock characteristics, not cross-sectional return
    observations — following the convention in Frazzini & Pedersen (2014, JFE).
    """
    beta_cols = [c for c in betas_df.columns if c.startswith("beta_")]
    for col in beta_cols:
        lo = betas_df[col].quantile(0.01)
        hi = betas_df[col].quantile(0.99)
        betas_df[col] = betas_df[col].clip(lo, hi)
    return betas_df


# ═══════════════════════════════════════════════════════════════════════════════
# Part A-4  ·  Build analysis panel
# ═══════════════════════════════════════════════════════════════════════════════

def build_panel(
    merged: pd.DataFrame,
    betas_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build the stock-month panel dataset (Part A-4).

    Timing convention (critical for no look-ahead bias)
    ────────────────────────────────────────────────────
    betas estimated at month t use data from [t-24, t-1].
    These betas are then matched to the month-t excess return,
    i.e. the return that is being explained in Part B regressions.

    Returns
    ───────
    panel : DataFrame with columns
            permno, ym, date, excess_ret,
            beta_Mkt-RF, beta_SMB, beta_HML,
            beta_RMW, beta_CMA, beta_Mom, beta_CAT
    """
    beta_cols = [f"beta_{f}" for f in ALL_FACTORS]

    # Contemporaneous excess returns at month t
    ret_t = merged[["permno", "ym", "date", "excess_ret"]].copy()
    ret_t["permno"] = ret_t["permno"].astype(int)

    # Inner join: only keep stock-months where we have both a beta and a return
    panel = betas_df.merge(ret_t, on=["permno", "ym"], how="inner")

    # Drop any remaining NaN rows (defensive)
    panel = panel.dropna(subset=["excess_ret"] + beta_cols)

    # Final sort
    panel = panel.sort_values(["permno", "ym"]).reset_index(drop=True)

    print(
        f"[PANEL] {len(panel):,} stock-month obs | "
        f"{panel['permno'].nunique():,} stocks | "
        f"{panel['ym'].nunique()} months | "
        f"{panel['ym'].min()} – {panel['ym'].max()}"
    )
    return panel


# ═══════════════════════════════════════════════════════════════════════════════
# Part A-4  ·  Save panel
# ═══════════════════════════════════════════════════════════════════════════════

def save_panel(panel: pd.DataFrame) -> None:
    """Save the final panel to DATA_DIR for use by downstream modules."""
    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, "panel.parquet")
    panel.to_parquet(path, index=False)
    print(f"[SAVE]  Panel written to {path}")

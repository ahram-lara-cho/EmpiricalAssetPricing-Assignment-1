"""─────────────────────────────────────────────────────────────────────────────
Part C  |  GRS Test (Gibbons, Ross, and Shanken, 1989)
─────────────────────────────────────────────────────────────────────────────
Covers:
  Part C Step 1 : Sort stocks into 25 portfolios (CAT × HML beta quintiles)
  Part C Step 2 : Compute equal-weighted monthly excess returns per portfolio
  Part C Step 3 : Run time-series regressions of portfolio returns on factors
  Part C Step 4 : Perform the GRS test (joint alpha = 0)
  Part C Step 5 : Report GRS F-stat, p-value, avg |alpha|, and heatmap
  Part C Steps 6 & 7 : Repeat for six-factor model and compare

Methodology
───────────
The GRS test (Gibbons, Ross, and Shanken 1989, Econometrica) tests the joint
null hypothesis H0: α = 0 for all N portfolio intercepts simultaneously.

The test statistic is:

    GRS = (T/N) · [(T−N−K)/(T−K−1)] · (α̂'Σ̂⁻¹α̂) / (1 + μ̂_f'Ω̂_f⁻¹μ̂_f)

Under H0 the statistic follows an F(N, T−N−K) distribution.

Key notation:
  T  = number of time periods (months)
  N  = number of portfolios (25)
  K  = number of factors (7 or 6)
  Σ̂ = (1/T) · Σ ê_t ê_t'   residual covariance matrix (N×N), ddof=0
  Ω̂_f = (1/T) · Σ (f_t−μ_f)(f_t−μ_f)'  factor covariance (K×K), ddof=0
  μ̂_f = sample mean of factor returns (K×1)

Important: Both Σ̂ and Ω̂_f use the MLE (1/T) denominator, consistent with
the original GRS (1989) derivation. Using the unbiased (1/(T-1)) estimator
would produce a slightly different statistic.

Portfolio sorting
─────────────────
We sort on estimated CAT beta and HML beta (user choice), following the
double-sort methodology of Fama & French (1992, JF). Quintile breakpoints
are recomputed each month from the cross-sectional distribution of betas.
Rank-based quintile assignment (rank then qcut) is used to handle ties
and guarantee exactly five bins each month.
"""

import os
import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from src.config import (
    ALL_FACTORS, FF_FACTORS,
    N_QUANTILES, SECOND_SORT_FACTOR,
    OUTPUT_DIR, DATA_DIR,
)


# ═══════════════════════════════════════════════════════════════════════════════
# Part C  ·  Load data
# ═══════════════════════════════════════════════════════════════════════════════

def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    panel = pd.read_parquet(os.path.join(DATA_DIR, "panel.parquet"))
    panel = panel.dropna(
        subset=["excess_ret"] + [f"beta_{f}" for f in ALL_FACTORS]
    ).reset_index(drop=True)

    factors_df = pd.read_parquet(os.path.join(DATA_DIR, "factors.parquet"))
    cat_df     = pd.read_parquet(os.path.join(DATA_DIR, "cat.parquet"))

    # Fix ym dtype for factors
    if "ym" in factors_df.columns:
        if not isinstance(factors_df["ym"].dtype, pd.PeriodDtype):
            factors_df["ym"] = pd.PeriodIndex(factors_df["ym"], freq="M")
        factors_df = factors_df.set_index("ym")

    # Fix ym dtype for cat and merge into factors
    if "ym" in cat_df.columns:
        if not isinstance(cat_df["ym"].dtype, pd.PeriodDtype):
            cat_df["ym"] = pd.PeriodIndex(cat_df["ym"], freq="M")
        cat_df = cat_df.set_index("ym")

    # Merge CAT into factors so all 7 factors are in one DataFrame
    factors_df = factors_df.join(cat_df[["CAT"]], how="left")

    print(
        f"[GRS]  Panel loaded: {len(panel):,} obs | "
        f"{panel['permno'].nunique():,} stocks | "
        f"{panel['ym'].nunique()} months"
    )
    print(
        f"[GRS]  Factors loaded: {len(factors_df)} months | "
        f"columns: {list(factors_df.columns)}"
    )
    return panel, factors_df

# ═══════════════════════════════════════════════════════════════════════════════
# Part C Step 1  ·  Sort stocks into 25 portfolios (5×5) based on the
#                   estimated CAT loading and one other factor loading of
#                   your choice (e.g., HML beta). Use quintile breakpoints
#                   each month from the cross-sectional distribution of
#                   estimated loadings.
# ═══════════════════════════════════════════════════════════════════════════════

def sort_into_portfolios(panel: pd.DataFrame) -> pd.DataFrame:
    """
    Part C Step 1 — Sort stocks into 25 portfolios (5×5) based on the
    estimated CAT loading and HML beta loading each month.

    Sorting variables
    ─────────────────
    Primary sort   : beta_CAT  (estimated CAT factor loading)
    Secondary sort : beta_HML  (estimated HML factor loading; user's choice)

    Both sorts use quintile breakpoints computed from the cross-sectional
    distribution of estimated loadings within each month, following the
    double-sort methodology of Fama & French (1992, JF).

    Tie-breaking
    ────────────
    We use rank-based quintile assignment (rank first, then qcut) rather
    than applying qcut directly to raw beta values. This guarantees exactly
    five non-empty bins each month even when betas have many ties or a
    lumpy distribution — a common issue with estimated factor loadings near
    the boundary of short rolling windows (Fama & French 1992, JF).

    Returns
    ───────
    df : panel with additional columns cat_q, hml_q (quintile 1–5),
         and portfolio (e.g. '3_2' = CAT quintile 3, HML quintile 2)
    """
    df = panel.copy()

    def _rank_quintile(group: pd.DataFrame, col: str, label: str) -> pd.DataFrame:
        """Assign quintile 1–5 via rank then qcut — robust to ties."""
        ranks = group[col].rank(method="first")
        group[label] = pd.qcut(
            ranks, q=N_QUANTILES, labels=range(1, N_QUANTILES + 1)
        )
        return group

    # Assign CAT quintile each month
    df = df.groupby("ym", group_keys=False).apply(
        lambda g: _rank_quintile(g, "beta_CAT", "cat_q")
    )
    # Assign HML quintile each month (SECOND_SORT_FACTOR = "beta_HML" in config)
    df = df.groupby("ym", group_keys=False).apply(
        lambda g: _rank_quintile(g, SECOND_SORT_FACTOR, "hml_q")
    )

    # Drop rows where quintile assignment failed (e.g. month with <5 stocks)
    df = df.dropna(subset=["cat_q", "hml_q"])
    df["cat_q"]     = df["cat_q"].astype(int)
    df["hml_q"]     = df["hml_q"].astype(int)
    df["portfolio"] = df["cat_q"].astype(str) + "_" + df["hml_q"].astype(str)

    print(
        f"[GRS]  Sorted into {df['portfolio'].nunique()} portfolios "
        f"({N_QUANTILES}×{N_QUANTILES} double sort: CAT × HML)"
    )
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# Part C Step 2  ·  Compute equal-weighted monthly excess returns for each
#                   of the 25 portfolios.
# ═══════════════════════════════════════════════════════════════════════════════

def compute_portfolio_returns(sorted_panel: pd.DataFrame) -> pd.DataFrame:
    """
    Part C Step 2 — Compute equal-weighted monthly excess returns for each
    of the 25 portfolios.

    Equal weighting
    ───────────────
    Each portfolio's return is the simple average of its constituent stocks'
    excess returns in that month. Equal weighting avoids return concentration
    in large-cap stocks and is standard in the GRS testing literature
    (Gibbons, Ross & Shanken 1989, Econometrica).

    Balanced panel requirement
    ──────────────────────────
    We drop months where any of the 25 portfolios has no observations.
    An unbalanced panel would cause the N×N residual covariance matrix Σ̂
    to be estimated over different time periods for different portfolios,
    violating the assumptions of the GRS test.

    Returns
    ───────
    port_wide : DataFrame with shape (T, 25)
                rows = ym Period, columns = portfolio labels ('1_1' … '5_5')
    """
    port_ret = (
        sorted_panel
        .groupby(["ym", "portfolio"])["excess_ret"]
        .mean()
        .reset_index()
    )
    port_wide = port_ret.pivot(
        index="ym", columns="portfolio", values="excess_ret"
    )

    # Drop months where not all 25 portfolios have data to ensure
    # a balanced panel for the GRS covariance matrix estimation
    port_wide = port_wide.dropna()

    print(
        f"[GRS]  Portfolio returns: {port_wide.shape[0]} months × "
        f"{port_wide.shape[1]} portfolios"
    )
    return port_wide


# ═══════════════════════════════════════════════════════════════════════════════
# Part C Step 3  ·  Run a time-series regression of each portfolio's excess
#                   return on the seven factors.
# ═══════════════════════════════════════════════════════════════════════════════

def run_ts_regressions(
    port_returns: pd.DataFrame,
    factors_df: pd.DataFrame,
    factor_list: list[str],
) -> dict:
    """
    Part C Step 3 — Run a time-series regression of each portfolio's excess
    return on the specified factors.

    For each portfolio p:
        R_{p,t} = α_p + Σ_k β_{p,k} · F_{k,t} + ε_{p,t}

    where R_{p,t} is the month-t equal-weighted excess return of portfolio p,
    and F_{k,t} are the factor returns at month t.

    The intercept α_p is the Jensen's alpha — the return unexplained by the
    factor model (Jensen 1968, JF). Under a well-specified factor model,
    all α_p should be jointly indistinguishable from zero (GRS 1989).

    Parameters
    ──────────
    port_returns : (T×N) portfolio excess returns, indexed by ym
    factors_df   : factor returns indexed by ym
    factor_list  : which factors to include (7 or 6)

    Returns
    ───────
    dict with alphas (N,), residuals (T×N), t-stats, T, N, K, factors used
    """
    # Align on common months
    common_idx = port_returns.index.intersection(factors_df.index)
    Y = port_returns.loc[common_idx]           # T × N
    F = factors_df.loc[common_idx, factor_list] # T × K

    T, N = Y.shape
    K    = F.shape[1]

    alphas       = np.zeros(N)
    alpha_tstats = np.zeros(N)
    residuals    = pd.DataFrame(
        np.zeros((T, N)), index=common_idx, columns=Y.columns
    )

    X = sm.add_constant(F.to_numpy(dtype=float))  # T × (K+1)

    for i, port in enumerate(Y.columns):
        y           = Y[port].to_numpy(dtype=float)
        res         = sm.OLS(y, X).fit()
        alphas[i]       = res.params[0]      # intercept = alpha
        alpha_tstats[i] = res.tvalues[0]
        residuals[port] = res.resid

    return {
        "alphas":       alphas,
        "alpha_tstats": alpha_tstats,
        "residuals":    residuals.astype(float),
        "portfolios":   list(Y.columns),
        "T": T, "N": N, "K": K,
        "factors": F,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Part C Step 4  ·  Perform the GRS test on the joint null hypothesis that
#                   all 25 intercepts (alphas) are zero.
# ═══════════════════════════════════════════════════════════════════════════════

def grs_test(ts_results: dict) -> dict:
    """
    Part C Step 4 — Perform the GRS test (Gibbons, Ross, and Shanken, 1989)
    on the joint null hypothesis that all 25 intercepts (alphas) are zero.

    GRS statistic
    ─────────────
    GRS = (T/N) · [(T−N−K)/(T−K−1)] · (α̂'Σ̂⁻¹α̂) / (1 + μ̂_f'Ω̂_f⁻¹μ̂_f)

    Under H0: GRS ~ F(N, T−N−K)

    Implementation notes
    ────────────────────
    Both Σ̂ (residual covariance) and Ω̂_f (factor covariance) are estimated
    with the MLE (1/T) denominator (ddof=0), matching the original GRS (1989)
    derivation. Using the unbiased (1/(T−1)) estimator would be inconsistent
    with the theoretical derivation and produce a slightly different statistic.

    The scaling factor (T−N−K)/(T−K−1) — not (T−N−K)/T — is the finite-sample
    correction derived in GRS (1989, p. 1135, eq. 2). This ensures the statistic
    has the exact F distribution under H0 in finite samples.

    References
    ──────────
    Gibbons, Ross & Shanken (1989, Econometrica 57(5), 1121–1152).
    """
    alphas    = ts_results["alphas"]
    residuals = ts_results["residuals"]
    factors   = ts_results["factors"]
    T, N, K   = ts_results["T"], ts_results["N"], ts_results["K"]

    # ── Residual covariance matrix Σ̂ (N×N), MLE estimator (ddof=0) ────────
    # Σ̂ = (1/T) Σ_t ê_t ê_t'  per GRS (1989) eq. (1)
    Sigma     = residuals.cov(ddof=0).to_numpy(dtype=float)   # N × N
    Sigma_inv = np.linalg.inv(Sigma)

    # ── Factor mean and covariance, MLE estimator (ddof=0) ─────────────────
    mu_f      = factors.mean().to_numpy(dtype=float)           # K,
    Omega_f   = factors.cov(ddof=0).to_numpy(dtype=float)      # K × K
    Omega_inv = np.linalg.inv(Omega_f)

    # ── GRS statistic ─────────────────────────────────────────────────────
    # Numerator: quadratic form in alphas weighted by inverse residual cov
    quad_alpha = float(alphas @ Sigma_inv @ alphas)

    # Denominator: 1 + squared Sharpe ratio of ex-post factor tangency portfolio
    # This adjusts for estimation error in factor means (GRS 1989, p.1129)
    sh2_f      = float(mu_f @ Omega_inv @ mu_f)

    # Finite-sample scaling: (T/N) * (T-N-K)/(T-K-1)  [GRS 1989, eq. 2]
    scaling    = (T / N) * ((T - N - K) / (T - K - 1))

    grs_stat   = scaling * (quad_alpha / (1.0 + sh2_f))

    # ── p-value from F(N, T−N−K) distribution ─────────────────────────────
    df1     = N
    df2     = T - N - K
    p_value = 1.0 - stats.f.cdf(grs_stat, df1, df2)

    # ── Average absolute alpha ─────────────────────────────────────────────
    avg_abs_alpha = float(np.mean(np.abs(alphas)))

    print(
        f"  GRS F-stat   : {grs_stat:.4f}\n"
        f"  p-value      : {p_value:.4f}\n"
        f"  Avg |alpha|  : {avg_abs_alpha*100:.4f}% / month\n"
        f"  df           : F({df1}, {df2})"
    )

    return {
        "grs_stat":      grs_stat,
        "p_value":       p_value,
        "avg_abs_alpha": avg_abs_alpha,
        "df1": df1, "df2": df2,
        "T": T, "N": N, "K": K,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Part C Step 5(c)  ·  A 5×5 heatmap of the intercepts.
# ═══════════════════════════════════════════════════════════════════════════════

def plot_alpha_heatmap(
    ts_results: dict,
    grs_results: dict,
    title: str,
    filename: str,
) -> None:
    """
    Part C Step 5(c) — Plot a 5×5 heatmap of portfolio intercepts (alphas).

    Layout
    ──────
    Rows    : CAT beta quintile (Q1 = lowest, Q5 = highest)
    Columns : HML beta quintile (Q1 = lowest, Q5 = highest)
    Values  : alpha in % per month (intercept from time-series regression)

    Color scale
    ───────────
    Red = negative alpha (model overestimates expected return)
    Blue = positive alpha (model underestimates expected return)
    White = zero alpha (model prices correctly)

    The GRS F-statistic and p-value are shown in the plot title for
    easy cross-referencing.
    """
    alphas     = ts_results["alphas"]
    portfolios = ts_results["portfolios"]

    # Build the 5×5 alpha matrix from portfolio labels (e.g. '2_4')
    alpha_matrix = np.full((N_QUANTILES, N_QUANTILES), np.nan)
    for port, alpha in zip(portfolios, alphas):
        cat_q, hml_q = int(port.split("_")[0]), int(port.split("_")[1])
        alpha_matrix[cat_q - 1, hml_q - 1] = alpha * 100  # convert to %

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        alpha_matrix,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",        # red = negative, blue = positive
        center=0,
        xticklabels=[f"HML Q{i}" for i in range(1, N_QUANTILES + 1)],
        yticklabels=[f"CAT Q{i}" for i in range(1, N_QUANTILES + 1)],
        ax=ax,
        cbar_kws={"label": "Alpha (% per month)"},
    )
    ax.set_title(
        f"{title}\n"
        f"GRS F={grs_results['grs_stat']:.4f} "
        f"(p={grs_results['p_value']:.4f}), "
        f"Avg|α|={grs_results['avg_abs_alpha']*100:.4f}%",
        fontsize=12,
    )
    ax.set_xlabel("HML Beta Quintile", fontsize=11)
    ax.set_ylabel("CAT Beta Quintile", fontsize=11)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, filename)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[GRS]  Heatmap saved → {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# Part C Steps 5(a,b) + 6 + 7  ·  Report results and compare models
# ═══════════════════════════════════════════════════════════════════════════════

def build_comparison_table(grs_7f: dict, grs_6f: dict) -> pd.DataFrame:
    """
    Part C Steps 5(a,b) & 7 — Build comparison table for GRS test results.

    Reports for both the seven-factor model (with CAT) and the six-factor
    model (without CAT):
      (a) GRS F-statistic and p-value
      (b) Average absolute intercept across the 25 portfolios

    The comparison directly addresses the assignment question in Step 7:
    does including CAT reduce the GRS F-statistic and avg |alpha|?

    Reference: Gibbons, Ross & Shanken (1989, Econometrica).
    """
    comp = pd.DataFrame({
        "7-Factor (with CAT)": {
            "GRS F-statistic":    round(grs_7f["grs_stat"],      4),
            "p-value":            round(grs_7f["p_value"],        4),
            "Avg |alpha| (% /mo)":round(grs_7f["avg_abs_alpha"] * 100, 4),
            "T (months)":         grs_7f["T"],
            "N (portfolios)":     grs_7f["N"],
            "K (factors)":        grs_7f["K"],
        },
        "6-Factor (no CAT)": {
            "GRS F-statistic":    round(grs_6f["grs_stat"],      4),
            "p-value":            round(grs_6f["p_value"],        4),
            "Avg |alpha| (% /mo)":round(grs_6f["avg_abs_alpha"] * 100, 4),
            "T (months)":         grs_6f["T"],
            "N (portfolios)":     grs_6f["N"],
            "K (factors)":        grs_6f["K"],
        },
    })

    print("\n" + "=" * 60)
    print("GRS TEST COMPARISON  (Expected Output #5)")
    print("=" * 60)
    print(comp.to_string())
    print("=" * 60)
    print(
        "Notes: GRS test (Gibbons, Ross & Shanken 1989) tests H0: all 25\n"
        "portfolio alphas are jointly zero. Both Σ̂ and Ω̂_f use MLE (1/T)\n"
        "estimator consistent with the original GRS derivation.\n"
        "Seven-factor model: Mkt-RF, SMB, HML, RMW, CMA, MOM, CAT.\n"
        "Six-factor model excludes CAT; portfolio sorting unchanged."
    )
    return comp


def save_grs_outputs(comp: pd.DataFrame) -> None:
    """Save GRS comparison table to OUTPUT_DIR."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, "grs_comparison.csv")
    comp.to_csv(path)
    print(f"[SAVE]  GRS comparison table → {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# Part C  ·  Main entry point
# ═══════════════════════════════════════════════════════════════════════════════

def run_part_c() -> dict:
    """
    Execute the complete Part C GRS test pipeline.

    Steps executed
    ──────────────
    Step 1 : Sort into 25 portfolios (CAT × HML beta quintiles)
    Step 2 : Compute equal-weighted portfolio excess returns
    Step 3 : Time-series regressions on 7-factor model
    Step 4 : GRS test on 7-factor model
    Step 5 : Report results and heatmap for 7-factor model
    Step 7 : Repeat Steps 2–5 for 6-factor model (same sorting)
             Compare GRS statistics across models

    (Steps 6 and 7 discussion is in the written report.)

    Can be called standalone in Spyder if panel.parquet exists:

        from src.grs_test import run_part_c
        run_part_c()

    Returns
    ───────
    dict with seven_factor, six_factor results and comparison table
    """
    panel, factors_df = load_data()

    print("\n" + "═" * 60)
    print("PART C  |  GRS Test")
    print("═" * 60)

    # ── Part C Step 1: Sort into 25 portfolios (CAT × HML) ────────────────
    sorted_panel = sort_into_portfolios(panel)

    # ── Part C Step 2: Equal-weighted portfolio excess returns ─────────────
    port_returns = compute_portfolio_returns(sorted_panel)

    # ── Part C Steps 3 & 4: Seven-factor model ────────────────────────────
    print("\n[GRS] Seven-Factor Model (Mkt-RF, SMB, HML, RMW, CMA, MOM, CAT)")
    ts_7f  = run_ts_regressions(port_returns, factors_df, ALL_FACTORS)
    grs_7f = grs_test(ts_7f)

    # ── Part C Step 5: Report heatmap for seven-factor model ───────────────
    plot_alpha_heatmap(
        ts_7f, grs_7f,
        title="7-Factor Model: Portfolio Alphas (% per month)",
        filename="heatmap_7factor.png",
    )

    # ── Part C Step 7: Six-factor model (same portfolio sorting) ──────────
    # Note: portfolio sorting from Step 1 remains the same (CAT + HML quintiles)
    print("\n[GRS] Six-Factor Model (Mkt-RF, SMB, HML, RMW, CMA, MOM) — no CAT")
    ts_6f  = run_ts_regressions(port_returns, factors_df, FF_FACTORS)
    grs_6f = grs_test(ts_6f)

    # ── Part C Step 5 (repeated for 6F): Report heatmap ───────────────────
    plot_alpha_heatmap(
        ts_6f, grs_6f,
        title="6-Factor Model: Portfolio Alphas (% per month)",
        filename="heatmap_6factor.png",
    )

    # ── Part C Steps 5(a,b) & 7: Comparison table ─────────────────────────
    comp = build_comparison_table(grs_7f, grs_6f)
    save_grs_outputs(comp)

    return {
        "seven_factor": {"ts": ts_7f, "grs": grs_7f},
        "six_factor":   {"ts": ts_6f, "grs": grs_6f},
        "comparison":   comp,
        "port_returns": port_returns,
    }

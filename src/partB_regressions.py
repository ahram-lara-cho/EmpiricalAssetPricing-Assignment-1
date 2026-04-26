"""
partB_regressions.py
─────────────────────────────────────────────────────────────────────────────
Part B  |  Cross-sectional regressions
─────────────────────────────────────────────────────────────────────────────
Covers:
  (a) Pooled OLS regression
  (b) Fama-MacBeth regression with Newey-West corrected standard errors
  (c) Pooled OLS regression with date and stock fixed effects
  (d) Same as (c), but with standard errors two-way clustered by date and stock

Methodology
───────────
The cross-sectional regression estimated each month is:

    excess_ret_{i,t} = λ_0 + λ_1·β̂_{i,t}^{Mkt-RF} + … + λ_7·β̂_{i,t}^{CAT} + ε_{i,t}

where β̂_{i,t} are factor loadings estimated using data strictly before month t
(rolling 24-month window), following Fama & MacBeth (1973, JPE).

Standard error corrections
──────────────────────────
(a) Default OLS standard errors. Assumes i.i.d. errors — used as a baseline.

(b) Newey-West HAC correction with bandwidth = 6 months.
    Accounts for serial correlation in the time series of monthly cross-
    sectional lambda estimates. Bandwidth of 6 is standard for monthly
    asset-pricing panels (Cochrane 2005, Asset Pricing, Ch. 12).
    Estimator: Newey & West (1987, Econometrica).

(c) Two-way fixed effects (stock + date) with unadjusted standard errors.
    Stock FE absorb time-invariant stock characteristics (e.g. permanent
    risk profile, industry). Date FE absorb common monthly shocks (e.g.
    macro news, market sentiment). No clustering — used to isolate the
    pure FE impact on point estimates vs. spec (a).

(d) Same two-way FE as (c), but standard errors two-way clustered by stock
    and date simultaneously. Clustering by stock accounts for within-stock
    serial correlation; clustering by date accounts for within-month cross-
    sectional correlation. This is the most conservative and robust
    specification (Thompson 2011, JFE; Petersen 2009, RFS).
"""

import os
import pandas as pd
import numpy as np
import statsmodels.api as sm
from linearmodels.panel import PanelOLS, FamaMacBeth
import warnings
warnings.filterwarnings("ignore")

from src.config import ALL_FACTORS, OUTPUT_DIR, DATA_DIR


# ── Beta column names for the seven-factor model ──────────────────────────────
BETA_COLS = [f"beta_{f}" for f in ALL_FACTORS]


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _stars(p: float) -> str:
    """
    Return significance stars for a p-value.
    *** p<0.01, ** p<0.05, * p<0.10
    """
    if p < 0.01:  return "***"
    if p < 0.05:  return "**"
    if p < 0.10:  return "*"
    return ""


def _prepare_lm_index(panel: pd.DataFrame) -> pd.DataFrame:
    """
    Convert the ym Period column to a month-end Timestamp and set a
    (permno, date) MultiIndex required by linearmodels.

    linearmodels requires the time dimension to be numeric or date-like
    (not a pandas Period). We convert to month-end datetime so that the
    time axis is interpretable and consistently spaced.

    Assumption: month-end alignment is used throughout, consistent with
    the CRSP convention of recording prices and returns at month-end.
    """
    df = panel.copy()
    # Convert Period to month-end Timestamp (e.g. 2019-01 → 2019-01-31)
    df["date_idx"] = df["ym"].dt.to_timestamp(how="end").dt.normalize()
    df = df.set_index(["permno", "date_idx"])
    return df

def _fm_avg_r2(panel: pd.DataFrame) -> float:
    """
    Compute the Fama-MacBeth R² as the average cross-sectional R²
    across all months, following the convention in the empirical asset
    pricing literature (Cochrane 2005, Asset Pricing, Ch. 12).

    This differs from linearmodels' fm.rsquared, which is the R² of
    the time-series of lambda estimates — a different quantity.
    """
    r2_list = []
    for _, group in panel.groupby("ym"):
        # Need enough observations for a meaningful cross-sectional regression
        if len(group) < len(BETA_COLS) + 2:
            continue
        y_g = group["excess_ret"]
        X_g = sm.add_constant(group[BETA_COLS])
        try:
            r2_list.append(sm.OLS(y_g, X_g).fit().rsquared)
        except Exception:
            continue
    return float(np.mean(r2_list))

# ═══════════════════════════════════════════════════════════════════════════════
# Part B  ·  Load panel
# ═══════════════════════════════════════════════════════════════════════════════

def load_panel() -> pd.DataFrame:
    """
    Load the analysis panel saved by factor_loadings.save_panel().

    The panel contains one row per stock-month with:
      - excess_ret  : month-t excess return (dependent variable)
      - beta_*      : seven factor loadings estimated using data before month t
                      (independent variables)
    """
    path  = os.path.join(DATA_DIR, "panel.parquet")
    panel = pd.read_parquet(path)
    panel = panel.dropna(subset=["excess_ret"] + BETA_COLS).reset_index(drop=True)

    print(
        f"[PANEL] Loaded {len(panel):,} obs | "
        f"{panel['permno'].nunique():,} stocks | "
        f"{panel['ym'].nunique()} months"
    )
    return panel


# ═══════════════════════════════════════════════════════════════════════════════
# Part B (a)  ·  Pooled OLS regression
# ═══════════════════════════════════════════════════════════════════════════════

def run_pooled_ols(panel: pd.DataFrame):
    """
    Part B (a) — Pooled OLS regression.

    Regress month-t excess stock returns on the seven factor loadings
    estimated using data strictly before month t. Pools all stock-month
    observations into a single OLS.

    Standard errors are the default homoskedastic OLS standard errors.
    This specification does not account for cross-sectional or time-series
    dependence and serves as the baseline.

    Reference: Fama & MacBeth (1973, JPE) — original motivation for running
    cross-sectional return regressions.
    """
    X = sm.add_constant(panel[BETA_COLS])
    y = panel["excess_ret"]

    res = sm.OLS(y, X).fit()

    print("[B(a)] Pooled OLS — done")
    return res


# ═══════════════════════════════════════════════════════════════════════════════
# Part B (b)  ·  Fama-MacBeth regression with Newey-West corrected standard errors
# ═══════════════════════════════════════════════════════════════════════════════

def run_fama_macbeth(panel_lm: pd.DataFrame):
    """
    Part B (b) — Fama-MacBeth regression with Newey-West corrected
    standard errors.

    Two-pass procedure (Fama & MacBeth 1973, JPE):
      Pass 1 — Each month t, run a cross-sectional OLS of excess returns
               on the seven beta estimates, producing monthly λ_t vectors.
      Pass 2 — The time-series mean of {λ_t} is the FM risk-premium estimate.

    Standard errors use the Newey-West (1987, Econometrica) HAC kernel
    (Bartlett kernel, bandwidth = 6 months) applied to the time series
    of monthly λ_t estimates. This corrects for serial correlation in
    the lambda series that arises from overlapping estimation windows
    and persistent factor exposures.

    Bandwidth choice: 6 months is the conventional choice for monthly
    asset-pricing panels (Cochrane 2005, Asset Pricing, Ch. 12).

    Assumption: We include an intercept in the cross-sectional regression
    to capture any average mispricing not explained by the seven factors,
    following the standard implementation in the empirical asset pricing
    literature (Cochrane 2005).

    Parameters
    ──────────
    panel_lm : DataFrame with (permno, date_idx) MultiIndex,
               output of _prepare_lm_index()
    """
    X = sm.add_constant(panel_lm[BETA_COLS])
    y = panel_lm["excess_ret"]

    res = FamaMacBeth(y, X).fit(
        cov_type="kernel",
        kernel="bartlett",   # Bartlett kernel = Newey-West weighting scheme
        bandwidth=6,         # lag truncation = 6 months (Cochrane 2005)
    )

    print("[B(b)] Fama-MacBeth (Newey-West, bandwidth=6) — done")
    return res


# ═══════════════════════════════════════════════════════════════════════════════
# Part B (c)  ·  Pooled OLS regression with date and stock fixed effects
# ═══════════════════════════════════════════════════════════════════════════════

def run_twoway_fe(panel_lm: pd.DataFrame):
    """
    Part B (c) — Pooled OLS regression with date and stock fixed effects.

    Stock (entity) fixed effects absorb all time-invariant stock-level
    heterogeneity — e.g. permanent industry exposure, chronic illiquidity,
    or stable analyst coverage — that might otherwise bias the beta
    coefficients (Petersen 2009, RFS).

    Date (time) fixed effects absorb common shocks affecting all stocks
    in a given month — e.g. macro announcements, Federal Reserve decisions,
    or market-wide sentiment shifts.

    Standard errors are unadjusted (conventional) in this specification.
    The intercept is not reported as it is absorbed by the fixed effects.

    Parameters
    ──────────
    panel_lm : DataFrame with (permno, date_idx) MultiIndex,
               output of _prepare_lm_index()

    Reference: Petersen (2009, RFS) — discusses the importance of
    controlling for firm and time effects in panel return regressions.
    """
    X = panel_lm[BETA_COLS]    # no constant — absorbed by fixed effects
    y = panel_lm["excess_ret"]

    res = PanelOLS(
        y, X,
        entity_effects=True,   # stock fixed effects
        time_effects=True,     # date fixed effects
        drop_absorbed=True,    # silently drop any collinear variables
    ).fit(cov_type="unadjusted")

    print("[B(c)] Two-way FE (unadjusted s.e.) — done")
    return res


# ═══════════════════════════════════════════════════════════════════════════════
# Part B (d)  ·  Same as (c), but with standard errors two-way clustered
#                by date and stock
# ═══════════════════════════════════════════════════════════════════════════════

def run_twoway_fe_clustered(panel_lm: pd.DataFrame):
    """
    Part B (d) — Pooled OLS regression with date and stock fixed effects,
    standard errors two-way clustered by date and stock.

    Two-way clustering simultaneously corrects for two sources of
    residual dependence that survive after demeaning by fixed effects:

      1. Within-stock serial correlation across months
         (cluster by stock / entity).
         Even after removing stock FE, a stock's residuals can be
         correlated over time due to slow-moving omitted characteristics.

      2. Within-month cross-sectional correlation across stocks
         (cluster by date / time).
         In a given month, all stocks share common shocks (e.g. a surprise
         inflation print) that are not fully absorbed by the date FE.

    Two-way clustering is the most conservative SE estimator and is the
    preferred specification in recent empirical asset pricing work.

    References:
      Thompson (2011, JFE) — derives the two-way cluster estimator.
      Petersen (2009, RFS) — Monte Carlo evidence on clustering in panels.

    Parameters
    ──────────
    panel_lm : DataFrame with (permno, date_idx) MultiIndex,
               output of _prepare_lm_index()
    """
    X = panel_lm[BETA_COLS]
    y = panel_lm["excess_ret"]

    res = PanelOLS(
        y, X,
        entity_effects=True,
        time_effects=True,
        drop_absorbed=True,
    ).fit(
        cov_type="clustered",
        cluster_entity=True,   # cluster by stock
        cluster_time=True,     # cluster by date → two-way clustering
    )

    print("[B(d)] Two-way FE (two-way clustered s.e.) — done")
    return res


# ═══════════════════════════════════════════════════════════════════════════════
# Part B  ·  Regression table (Expected Output #1)
# ═══════════════════════════════════════════════════════════════════════════════

def build_regression_table(res_a, res_b, res_c, res_d, fm_r2: float) -> pd.DataFrame:
    """
    Build the four-column regression table (Expected Output #1).

    Layout
    ──────
    Rows    : intercept, seven beta coefficients, fixed-effects indicator,
              number of observations (N), R²
    Columns : (a) Pooled OLS | (b) Fama-MacBeth | (c) Two-way FE |
              (d) Two-way FE + Two-way Clustered SE

    Each coefficient cell shows the point estimate with significance stars;
    the row immediately below shows the standard error in parentheses.

    Notes on R²
    ───────────
    Specs (a) and (b): overall R² (fraction of total return variance explained).
    Specs (c) and (d): within R² (fraction explained after demeaning by FE),
    which is standard for fixed-effects models and will be lower than the
    overall R² (Wooldridge 2010, Econometric Analysis of Cross Section and
    Panel Data, Ch. 10).
    """

    def _get(res, mtype):
        """Extract params, se, pvals, N, R² from fitted model."""
        if mtype == "ols":
            return res.params, res.bse, res.pvalues, int(res.nobs), res.rsquared
        else:
            return (res.params, res.std_errors, res.pvalues,
                    int(res.nobs), res.rsquared)

    col_labels = [
        "(a) Pooled OLS",
        "(b) Fama-MacBeth",
        "(c) Two-way FE",
        "(d) Two-way FE\n2W Cluster",
    ]
    specs = [
        (res_a, "ols"),
        (res_b, "lm"),
        (res_c, "lm"),
        (res_d, "lm"),
    ]

    # ── Coefficient + SE rows ──────────────────────────────────────────────
    all_vars = ["const"] + BETA_COLS
    rows = []

    for var in all_vars:
        coef_row = {"Variable": var}
        se_row   = {"Variable": ""}

        for label, (res, mtype) in zip(col_labels, specs):
            params, bse, pvals, _, _ = _get(res, mtype)
            if var in params.index:
                c, s, p = params[var], bse[var], pvals[var]
                coef_row[label] = f"{c:.4f}{_stars(p)}"
                se_row[label]   = f"({s:.4f})"
            else:
                # Intercept is absorbed by fixed effects in specs (c) and (d)
                coef_row[label] = "—"
                se_row[label]   = ""

        rows.append(coef_row)
        rows.append(se_row)

    # ── Separator ──────────────────────────────────────────────────────────
    sep = {"Variable": "─" * 14}
    sep.update({lbl: "─" * 14 for lbl in col_labels})
    rows.append(sep)

    # ── Fixed-effects indicator row ────────────────────────────────────────
    fe_row    = {"Variable": "Fixed Effects"}
    fe_labels = ["None", "None", "Stock + Date", "Stock + Date"]
    for lbl, fe in zip(col_labels, fe_labels):
        fe_row[lbl] = fe
    rows.append(fe_row)

    # ── N row ──────────────────────────────────────────────────────────────
    n_row = {"Variable": "N"}
    for lbl, (res, mtype) in zip(col_labels, specs):
        _, _, _, nobs, _ = _get(res, mtype)
        n_row[lbl] = f"{nobs:,}"
    rows.append(n_row)

    # ── R² row ─────────────────────────────────────────────────────────────
    #r2_row = {"Variable": "R²"}
    #for lbl, (res, mtype) in zip(col_labels, specs):
    #    _, _, _, _, r2 = _get(res, mtype)
    #    r2_row[lbl] = f"{r2:.4f}"
    #rows.append(r2_row)
    
    # In the R² row loop, replace the FM entry with:
        # ── R² row ─────────────────────────────────────────────────────────────
    r2_row = {"Variable": "R²"}
    for lbl, (res, mtype) in zip(col_labels, specs):
        if lbl == "(b) Fama-MacBeth":
        # Average cross-sectional R² across months (Cochrane 2005)
        # This differs from linearmodels fm.rsquared — see _fm_avg_r2()
            r2_row[lbl] = f"{fm_r2:.4f}"    # ← fm_r2, not _fm_r2
        else:
            _, _, _, _, r2 = _get(res, mtype)
            r2_row[lbl] = f"{r2:.4f}"
            rows.append(r2_row)

    # ── Assemble DataFrame ─────────────────────────────────────────────────
    table = (
        pd.DataFrame(rows)
        .set_index("Variable")
        .fillna("")
    )
    table.columns = col_labels

    # ── Print ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("TABLE — Cross-Sectional Regression Results  (Expected Output #1)")
    print("Dependent variable: month-t excess stock return")
    print("=" * 80)
    print(table.to_string())
    print("=" * 80)
    print(
        "Notes: Coefficients with standard errors in parentheses.\n"
        "*** p<0.01, ** p<0.05, * p<0.10.\n"
        "(b) Newey-West HAC s.e., Bartlett kernel, bandwidth = 6 months "
        "(Newey & West 1987; Cochrane 2005).\n"
        "(c)/(d) Stock and date fixed effects; intercept absorbed.\n"
        "(d) Two-way clustering by stock and date "
        "(Thompson 2011; Petersen 2009).\n"
        "R² for (c)/(d) is within-R² after demeaning by fixed effects "
        "(Wooldridge 2010)."
    )
    # Remove duplicate R² rows if any


    return table




# ═══════════════════════════════════════════════════════════════════════════════
# Part B  ·  Save output
# ═══════════════════════════════════════════════════════════════════════════════

def save_regression_table(table: pd.DataFrame) -> None:
    """Save the regression table to OUTPUT_DIR as CSV (Expected Output #1)."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, "regression_table.csv")
    table.to_csv(path)
    print(f"[SAVE]  Regression table → {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# Part B  ·  Main entry point
# ═══════════════════════════════════════════════════════════════════════════════

def run_part_b() -> pd.DataFrame:
    """
    Run all four cross-sectional regression specifications and produce
    the regression table (Expected Output #1).

    Called from main.py after Part A has completed and panel.parquet exists.
    Can also be called standalone in Spyder if panel.parquet already exists:

        from src.regressions import run_part_b
        run_part_b()

    Returns
    ───────
    table : the formatted regression table DataFrame
    """
    panel    = load_panel()
    panel_lm = _prepare_lm_index(panel)

    res_a = run_pooled_ols(panel)
    res_b = run_fama_macbeth(panel_lm)
    res_c = run_twoway_fe(panel_lm)
    res_d = run_twoway_fe_clustered(panel_lm)

    # Compute FM R² separately as avg monthly cross-sectional R²
    print("[B(b)] Computing avg cross-sectional R² for Fama-MacBeth...")
    fm_r2 = _fm_avg_r2(panel)
    print(f"[B(b)] FM avg cross-sectional R² = {fm_r2:.4f}")

    table = build_regression_table(res_a, res_b, res_c, res_d, fm_r2)
    save_regression_table(table)
    return table

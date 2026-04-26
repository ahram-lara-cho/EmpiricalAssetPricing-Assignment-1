"""
partA_data.py
─────────────────────────────────────────────────────────────────────────────
Part A-1 & A-2  |  Data pipeline
─────────────────────────────────────────────────────────────────────────────
Covers:
  • Downloading and cleaning CRSP monthly stock data          (Part A-1)
  • Downloading Fama-French 5 factors + Momentum             (Part A-1)
  • Constructing the CAT factor                               (Part A-2)
  • Merging everything into one analysis-ready dataset        (Part A-2)

Key methodological choices (with citations):
  • Delisting-return adjustment:
      Shumway (1997, JF) shows that ignoring delisting returns overstates
      average returns, especially for distressed firms.  When both a monthly
      return and a delisting return are available in the same month, they are
      compounded: (1+ret)*(1+dlret)-1.  When only the delisting return exists,
      it is used directly.
  • Winsorisation at 1 %/99 % each month follows the standard approach in
      Hou, Xue & Zhang (2020, RFS) and the Open Source Asset Pricing library.
  • Share-code / exchange filters follow Davis, Fama & French (2000, JFE):
      shrcd ∈ {10, 11}, exchcd ∈ {1, 2, 3}.
"""

import os
import wrds
import pandas as pd
import numpy as np
import pandas_datareader.data as web

from src.config import (
    SAMPLE_START, SAMPLE_END,
    SHARE_CODES, EXCHANGE_CODES,
    WINSOR_LOWER, WINSOR_UPPER,
    FF_FACTORS, ALL_FACTORS,
    OUTPUT_DIR, DATA_DIR,
)


# ═══════════════════════════════════════════════════════════════════════════════
# Part A-1  ·  CRSP monthly stock data
# ═══════════════════════════════════════════════════════════════════════════════

def download_crsp_monthly(wrds_username: str) -> tuple[pd.DataFrame, wrds.Connection]:
    """
    Download CRSP monthly returns and merge with stock-header information.

    Filters applied
    ───────────────
    • shrcd ∈ {10, 11}  — ordinary domestic common stock only
    • exchcd ∈ {1, 2, 3} — NYSE, NYSE American (AMEX), NASDAQ
    • Date range: SAMPLE_START to SAMPLE_END

    Delisting-return adjustment  (Shumway 1997, JF)
    ─────────────────────────────────────────────────
    CRSP's monthly return (ret) is set to NaN for the month a stock delists.
    We correct this by merging in the delisting return (dlret) from
    crsp.msedelist and compounding it with the monthly return where both
    exist, or substituting it where only dlret is available.

    Returns
    ───────
    crsp : cleaned DataFrame
    db   : open WRDS connection (reused for factor download)
    """
    db   = wrds.Connection(wrds_username=wrds_username)

    # ── 1a. Main monthly file (msf) joined with name history (msenames) ────
    # INNER JOIN ensures we only keep observations that match valid name records,
    # avoiding phantom rows with NULL share/exchange codes.
    query = f"""
        SELECT
            a.permno,
            a.date,
            a.ret,
            a.prc,
            a.shrout,
            b.ticker,
            b.shrcd,
            b.exchcd
        FROM crsp.msf AS a
        INNER JOIN crsp.msenames AS b
            ON  a.permno   = b.permno
            AND b.namedt  <= a.date
            AND a.date    <= b.nameendt
        WHERE a.date BETWEEN '{SAMPLE_START}' AND '{SAMPLE_END}'
          AND b.shrcd  IN {SHARE_CODES}
          AND b.exchcd IN {EXCHANGE_CODES}
          AND ABS(a.prc) >= 1.0
    """
    crsp = db.raw_sql(query, date_cols=["date"])

    # ── 1b. Delisting returns (msedelist) ──────────────────────────────────
    # dlret captures the return a shareholder receives when the stock is removed
    # from the exchange (merger proceeds, bankruptcy settlement, etc.).
    dlret_query = f"""
        SELECT permno, dlstdt AS date, dlret
        FROM crsp.msedelist
        WHERE dlstdt BETWEEN '{SAMPLE_START}' AND '{SAMPLE_END}'
    """
    dlret = db.raw_sql(dlret_query, date_cols=["date"])

    # ── 1c. Align dates to year-month for the merge ────────────────────────
    # We match on year-month (Period) rather than exact date because CRSP
    # records the delisting date as the actual calendar date of delisting,
    # which may not coincide with the month-end date in msf.
    crsp["date"]  = pd.to_datetime(crsp["date"])
    dlret["date"] = pd.to_datetime(dlret["date"])
    crsp["ym"]    = crsp["date"].dt.to_period("M")
    dlret["ym"]   = dlret["date"].dt.to_period("M")

    # Keep one dlret per (permno, ym) — rare edge case of multiple records
    dlret = (dlret
             .sort_values("dlret", ascending=False)
             .drop_duplicates(subset=["permno", "ym"], keep="first"))

    crsp = crsp.merge(
        dlret[["permno", "ym", "dlret"]],
        on=["permno", "ym"], how="left"
    )

    # ── 1d. Compound delisting return into monthly return ──────────────────
    # Case 1 – both ret and dlret available: compound
    # Case 2 – only dlret available (ret is NaN): substitute
    # Case 3 – only ret available: no change needed
    has_ret   = crsp["ret"].notna()
    has_dlret = crsp["dlret"].notna()

    both      = has_ret & has_dlret
    only_dl   = ~has_ret & has_dlret

    crsp.loc[both,    "ret"] = (
        (1 + crsp.loc[both,  "ret"]) *
        (1 + crsp.loc[both,  "dlret"]) - 1
    )
    crsp.loc[only_dl, "ret"] = crsp.loc[only_dl, "dlret"]

    # ── 1e. Basic cleaning ─────────────────────────────────────────────────
    crsp = crsp.drop(columns=["dlret"])
    crsp = crsp.dropna(subset=["ret"])          # drop obs with no usable return
    crsp["permno"] = crsp["permno"].astype(int)

    # Remove duplicate (permno, ym) rows that can arise from name-change
    # overlaps in msenames.  Keep the row with the latest calendar date.
    crsp = (crsp
            .sort_values(["permno", "date"])
            .drop_duplicates(subset=["permno", "ym"], keep="last"))

    # Market equity (price × shares outstanding) — useful for diagnostics
    crsp["me"] = crsp["prc"].abs() * crsp["shrout"]

    print(
        f"[CRSP] {len(crsp):,} stock-month obs | "
        f"{crsp['permno'].nunique():,} unique permnos | "
        f"{crsp['ym'].min()} – {crsp['ym'].max()}"
    )
    return crsp, db


# ═══════════════════════════════════════════════════════════════════════════════
# Part A-1  ·  Winsorisation
# ═══════════════════════════════════════════════════════════════════════════════

def winsorize_by_month(
    df: pd.DataFrame,
    col: str,
    lower: float = WINSOR_LOWER,
    upper: float = WINSOR_UPPER,
) -> pd.DataFrame:
    """
    Winsorise *col* cross-sectionally each month at the [lower, upper]
    percentile range (default 1 % / 99 %).

    Cross-sectional winsorisation is applied separately for each year-month
    so that the clip thresholds reflect contemporaneous market conditions
    rather than the full-sample distribution.

    Assumption: winsorisation is applied to raw returns before any portfolio
    construction or regression, following Hou, Xue & Zhang (2020, RFS).
    """
    def _clip(group: pd.DataFrame) -> pd.DataFrame:
        lo = group[col].quantile(lower)
        hi = group[col].quantile(upper)
        group = group.copy()
        group[col] = group[col].clip(lower=lo, upper=hi)
        return group

    df = df.groupby("ym", group_keys=False).apply(_clip)
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# Part A-1  ·  Fama-French factors + Momentum
# ═══════════════════════════════════════════════════════════════════════════════

def download_ff_factors(db: wrds.Connection) -> pd.DataFrame:
    """
    Download the monthly Fama-French 5 factors and Momentum factor from WRDS.

    Source: ff.fivefactors_monthly and ff.factors_monthly on WRDS.
    Factors are returned in decimal form (already divided by 100 by WRDS).

    Returns
    ───────
    factors : DataFrame indexed by year-month Period
              Columns: Mkt-RF, SMB, HML, RMW, CMA, Mom, RF
    """
    # ── FF5 factors ────────────────────────────────────────────────────────
    ff5 = db.raw_sql(
        f"""
        SELECT date, mktrf, smb, hml, rmw, cma, rf
        FROM ff.fivefactors_monthly
        WHERE date BETWEEN '{SAMPLE_START}' AND '{SAMPLE_END}'
        ORDER BY date
        """,
        date_cols=["date"],
    )
    ff5["ym"] = ff5["date"].dt.to_period("M")
    ff5 = ff5.set_index("ym").drop(columns=["date"])
    ff5.columns = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"]

    # ── Momentum factor ────────────────────────────────────────────────────
    # The UMD (Up Minus Down) momentum factor from Carhart (1997, JF) is
    # available in ff.factors_monthly on WRDS.
    mom = db.raw_sql(
        f"""
        SELECT date, umd
        FROM ff.factors_monthly
        WHERE date BETWEEN '{SAMPLE_START}' AND '{SAMPLE_END}'
        ORDER BY date
        """,
        date_cols=["date"],
    )
    mom["ym"] = mom["date"].dt.to_period("M")
    mom = mom.set_index("ym").drop(columns=["date"])
    mom.columns = ["Mom"]

    # ── Merge into single factors DataFrame ───────────────────────────────
    factors = ff5.join(mom, how="inner")

    print(
        f"[FF]   {len(factors)} months | "
        f"columns: {list(factors.columns)} | "
        f"{factors.index.min()} – {factors.index.max()}"
    )
    return factors


# ═══════════════════════════════════════════════════════════════════════════════
# Part A-2  ·  CAT factor construction
# ═══════════════════════════════════════════════════════════════════════════════

def construct_cat_factor(crsp: pd.DataFrame) -> pd.DataFrame:
    """
    Construct the CAT factor as a long-short equal-weighted portfolio.

    Long  leg : stocks whose ticker begins with "C" (as of month t)
    Short leg : stocks whose ticker begins with "T" (as of month t)

    CAT_t = EW_return(C-stocks)_t  −  EW_return(T-stocks)_t

    Design choices
    ──────────────
    • Ticker assignment uses the ticker as of *each month* (monthly rebalancing),
      so a stock that changes its ticker mid-sample can move between legs.
    • We use raw (pre-winsorise) returns here because the CAT return is itself
      a portfolio return, and portfolio-level winsorisation is not standard
      practice (cf. Fama & French 2015, JFE).
    • Both legs must have at least one stock for a valid CAT observation.

    Returns
    ───────
    cat : DataFrame indexed by year-month Period, single column "CAT"
    """
    # Drop rows without a usable ticker or return
    valid = crsp.dropna(subset=["ticker", "ret"]).copy()

    # Identify the first letter of the ticker for each stock-month
    valid["first_letter"] = valid["ticker"].str[0].str.upper()

    # Separate into long (C) and short (T) legs
    c_stocks = valid[valid["first_letter"] == "C"]
    t_stocks = valid[valid["first_letter"] == "T"]

    # Equal-weighted monthly return for each leg
    long_ret  = c_stocks.groupby("ym")["ret"].mean()
    short_ret = t_stocks.groupby("ym")["ret"].mean()

    # Long minus short = CAT factor return
    cat = (long_ret - short_ret).rename("CAT").to_frame()
    cat = cat.dropna()
    cat.index.name = "ym"

    # Diagnostic: average number of stocks per leg per month
    n_c = c_stocks.groupby("ym")["permno"].nunique()
    n_t = t_stocks.groupby("ym")["permno"].nunique()
    print(
        f"[CAT]  Avg C-stocks/month: {n_c.mean():.0f} | "
        f"Avg T-stocks/month: {n_t.mean():.0f}"
    )
    print(
        f"[CAT]  Mean = {cat['CAT'].mean()*100:.3f} %/mo | "
        f"Std = {cat['CAT'].std()*100:.3f} %/mo"
    )
    return cat


# ═══════════════════════════════════════════════════════════════════════════════
# Part A-2  ·  CAT summary statistics (Expected Output #2)
# ═══════════════════════════════════════════════════════════════════════════════

def cat_summary_statistics(
    factors: pd.DataFrame,
    cat: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute summary statistics for the CAT factor (Expected Output #2).

    Reports
    ───────
    • Mean monthly return (%)
    • Standard deviation of monthly return (%)
    • Annualised Sharpe ratio (assuming zero risk-free rate for the factor)
    • Pairwise correlations with the six Fama-French + Momentum factors

    Returns
    ───────
    summary : DataFrame  (1 row × [stats + correlation columns])
    """
    # Combine CAT with the six FF factors for the overlapping period
    combined = factors[FF_FACTORS].join(cat["CAT"], how="inner")

    # ── Descriptive stats ──────────────────────────────────────────────────
    stats = pd.DataFrame(
        {
            "Mean (% / mo)": [combined["CAT"].mean() * 100],
            "Std (% / mo)":  [combined["CAT"].std()  * 100],
            "Sharpe (ann.)": [
                combined["CAT"].mean() / combined["CAT"].std() * np.sqrt(12)
            ],
            "N months":      [len(combined)],
        },
        index=["CAT"],
    )

    # ── Correlations with FF6 factors ──────────────────────────────────────
    corr = (
        combined.corr()
        .loc["CAT", FF_FACTORS]
        .to_frame("Corr")
        .T
    )
    corr.index = ["CAT"]

    summary = pd.concat([stats, corr], axis=1)

    print("\n[CAT SUMMARY STATISTICS]")
    print(summary.round(4).to_string())
    return summary


# ═══════════════════════════════════════════════════════════════════════════════
# Part A-2  ·  Merge all data into analysis-ready dataset
# ═══════════════════════════════════════════════════════════════════════════════

def build_merged_dataset(
    crsp: pd.DataFrame,
    factors: pd.DataFrame,
    cat: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge CRSP stock returns with FF6 factors and the CAT factor, then
    compute stock-level excess returns.

    Timing convention
    ─────────────────
    All variables are contemporaneous: the month-t excess return is
    ret_t − RF_t, where RF_t is the one-month T-bill rate from the
    Fama-French data library.

    Returns
    ───────
    merged : DataFrame with columns
             permno, ym, date, ret, excess_ret, ticker,
             Mkt-RF, SMB, HML, RMW, CMA, Mom, CAT, RF
    """
    # Merge factors (indexed by ym Period) into CRSP on ym
    merged = crsp.merge(factors.reset_index(), on="ym", how="inner")

    # Merge CAT factor
    merged = merged.merge(cat.reset_index(), on="ym", how="inner")

    # Excess return = raw return minus risk-free rate
    merged["excess_ret"] = merged["ret"] - merged["RF"]

    # Sort for rolling regressions (stock then time)
    merged = merged.sort_values(["permno", "ym"]).reset_index(drop=True)

    print(
        f"[MERGE] {len(merged):,} stock-month obs | "
        f"{merged['permno'].nunique():,} stocks | "
        f"{merged['ym'].nunique()} months"
    )
    return merged


# ═══════════════════════════════════════════════════════════════════════════════
# Part A-2  ·  Save intermediate data
# ═══════════════════════════════════════════════════════════════════════════════

def save_data(
    merged: pd.DataFrame,
    factors: pd.DataFrame,
    cat: pd.DataFrame,
    cat_summary: pd.DataFrame,
) -> None:
    """
    Persist intermediate datasets to DATA_DIR so that downstream modules
    (factor_loadings.py, regressions.py, grs.py) can be run independently
    without re-downloading from WRDS.
    """
    os.makedirs(DATA_DIR, exist_ok=True)

    merged.to_parquet(os.path.join(DATA_DIR, "merged.parquet"), index=False)
    factors.reset_index().to_parquet(
        os.path.join(DATA_DIR, "factors.parquet"), index=False
    )
    cat.reset_index().to_parquet(
        os.path.join(DATA_DIR, "cat.parquet"), index=False
    )
    cat_summary.to_csv(
        os.path.join(DATA_DIR, "cat_summary.csv")
    )

    print(f"[SAVE]  Intermediate data written to {DATA_DIR}/")


def extend_with_2025_csv(
    merged_old: pd.DataFrame,
    factors_df: pd.DataFrame,
    cat_df: pd.DataFrame,
    csv_path: str = "crsp_2025.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Extend the 2017-2024 merged dataset with 2025 data from a manually
    downloaded CRSP CSV (WRDS Stock Version 2 web interface).

    Since the CSV lacks shrcd and exchcd, we apply the exchange/share-code
    filter by proxy: only permnos that passed the filter in 2017-2024 are
    retained. A stock's listing status rarely changes year-to-year, making
    this a valid approximation (Fama & French 2008).

    Returns
    ───────
    merged_full   : concatenated 2017-2025 merged DataFrame
    cat_extended  : CAT factor series extended through 2025
    """
    print("\n[2025] Loading CRSP CSV for 2025 extension...")
    raw = pd.read_csv(csv_path, parse_dates=["MthCalDt"])

    # Standardise column names
    raw.columns = raw.columns.str.lower()
    raw = raw.rename(columns={
        "mthcaldt": "date",
        "mthret":   "ret",
        "mthprc":   "prc",
    })

    # Keep 2025 only
    crsp_2025 = raw[raw["date"].dt.year == 2025].copy()

    # ── Apply filters ──────────────────────────────────────────────────────
    # Permno whitelist proxies for shrcd/exchcd filter
    valid_permnos = set(merged_old["permno"].unique())
    crsp_2025 = crsp_2025[crsp_2025["permno"].isin(valid_permnos)]
    crsp_2025 = crsp_2025[crsp_2025["prc"].abs() >= 1.0]
    crsp_2025 = crsp_2025.dropna(subset=["ret"])
    crsp_2025 = crsp_2025[crsp_2025["shrout"] > 0]

    # ── Align dtypes ───────────────────────────────────────────────────────
    crsp_2025["permno"] = crsp_2025["permno"].astype(int)
    crsp_2025["date"]   = pd.to_datetime(crsp_2025["date"])
    crsp_2025["ym"]     = crsp_2025["date"].dt.to_period("M")
    crsp_2025["me"]     = crsp_2025["prc"].abs() * crsp_2025["shrout"]

    # Deduplicate: one row per (permno, ym)
    crsp_2025 = (crsp_2025
                 .sort_values(["permno", "date"])
                 .drop_duplicates(subset=["permno", "ym"], keep="last"))

    # ── Winsorise 2025 returns cross-sectionally ───────────────────────────
    def _clip(group):
        lo = group["ret"].quantile(WINSOR_LOWER)
        hi = group["ret"].quantile(WINSOR_UPPER)
        group = group.copy()
        group["ret"] = group["ret"].clip(lo, hi)
        return group

    crsp_2025 = crsp_2025.groupby("ym", group_keys=False).apply(_clip)

    print(f"[2025] {len(crsp_2025):,} rows | "
          f"{crsp_2025['permno'].nunique():,} permnos | "
          f"months: {sorted(crsp_2025['ym'].unique())}")

    # ── Extend CAT factor through 2025 ────────────────────────────────────
    valid = crsp_2025.dropna(subset=["ticker"]).copy()
    valid["first_letter"] = valid["ticker"].str[0].str.upper()
    long_ret  = valid[valid["first_letter"] == "C"].groupby("ym")["ret"].mean()
    short_ret = valid[valid["first_letter"] == "T"].groupby("ym")["ret"].mean()
    cat_2025  = (long_ret - short_ret).rename("CAT").to_frame().dropna()
    cat_2025.index.name = "ym"

    cat_extended = pd.concat([
        cat_df,
        cat_2025[~cat_2025.index.isin(cat_df.index)]
    ]).sort_index()

    # ── Merge 2025 CRSP with factors ──────────────────────────────────────
    merged_2025 = crsp_2025.merge(
        factors_df.reset_index(), on="ym", how="inner"
    )
    merged_2025 = merged_2025.merge(
        cat_extended.reset_index(), on="ym", how="inner"
    )
    merged_2025["excess_ret"] = merged_2025["ret"] - merged_2025["RF"]

    # Align columns to merged_old
    shared_cols = [c for c in merged_old.columns if c in merged_2025.columns]
    merged_2025 = merged_2025[shared_cols]

    # ── Concatenate ────────────────────────────────────────────────────────
    merged_full = (pd.concat([merged_old, merged_2025], ignore_index=True)
                   .sort_values(["permno", "ym"])
                   .reset_index(drop=True))

    print(f"[2025] Full merged: {len(merged_full):,} rows | "
          f"{merged_full['ym'].min()} to {merged_full['ym'].max()}")

    return merged_full, cat_extended
"""
─────────────────────────────────────────────────────────────────────────────
Entry point for BME.70034 Assignment 1.

Run from the project root:

    python main.py --wrds-username YOUR_WRDS_ID

Steps executed
──────────────
  Part A-1 : Download CRSP + Fama-French factors
  Part A-2 : Construct CAT factor, merge dataset, compute CAT summary stats
  Part A-3 : Estimate rolling seven-factor betas (24-month window)
  Part A-4 : Build analysis panel (betas + contemporaneous excess returns)
  Part B   : Four cross-sectional regression specifications + table
"""


import os

from src.config import OUTPUT_DIR, DATA_DIR
from src.partA_data import (
    download_crsp_monthly,
    winsorize_by_month,
    download_ff_factors,
    construct_cat_factor,
    cat_summary_statistics,
    build_merged_dataset,
    save_data,
)
from src.partA_factor_loadings import (
    estimate_rolling_betas,
    winsorize_betas,
    build_panel,
    save_panel,
)

from src.partB_regressions import run_part_b
from src.partC_grs_test import run_part_c

def main(wrds_username: str) -> None:
    # Create output directories
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(DATA_DIR,   exist_ok=True)

    # ── Part A-1 : Download CRSP data ─────────────────────────────────────
    print("\n" + "═"*60)
    print("PART A-1  |  Downloading CRSP monthly data")
    print("═"*60)
    crsp, db = download_crsp_monthly(wrds_username)

    # Winsorise monthly returns at 1 %/99 % cross-sectionally each month
    # (assignment requirement; applied to 'ret' before any portfolio construction)
    crsp = winsorize_by_month(crsp, col="ret")
    print(f"[WINSOR] Returns winsorised at 1%/99% each month.")

    # ── Part A-1 : Download Fama-French factors ───────────────────────────
    print("\n" + "═"*60)
    print("PART A-1  |  Downloading Fama-French factors")
    print("═"*60)
    factors = download_ff_factors(db)

    # ── Part A-2 : Construct CAT factor ───────────────────────────────────
    print("\n" + "═"*60)
    print("PART A-2  |  Constructing CAT factor")
    print("═"*60)
    cat = construct_cat_factor(crsp)

    # CAT summary statistics (Expected Output #2)
    cat_summary = cat_summary_statistics(factors, cat)

    # ── Part A-2 : Merge into analysis dataset ────────────────────────────
    print("\n" + "═"*60)
    print("PART A-2  |  Building merged dataset")
    print("═"*60)
    merged = build_merged_dataset(crsp, factors, cat)

    # Save all intermediate data so Parts B and C can be run independently
    save_data(merged, factors, cat, cat_summary)
    
    # ── Extend to 2025 ────────────────────────────────────────────────────
    #from src.partA_data import extend_with_2025_csv
    #merged, cat_extended = extend_with_2025_csv(
    #    merged_old=merged,
    #    factors_df=factors,
    #    cat_df=cat,
    #    csv_path="crsp_2025.csv",
    #)
    #save_data(merged, factors, cat_extended, cat_summary)

    # ── Part A-3 : Rolling beta estimation ───────────────────────────────
    print("\n" + "═"*60)
    print("PART A-3  |  Estimating rolling seven-factor betas")
    print("           (this takes ~5-10 minutes)")
    print("═"*60)
    betas_df = estimate_rolling_betas(merged)

    # Winsorise estimated betas at 1%/99% (full panel)
    betas_df = winsorize_betas(betas_df)
    print("[WINSOR] Betas winsorised at 1%/99% across full panel.")

    # ── Part A-4 : Build analysis panel ──────────────────────────────────
    print("\n" + "═"*60)
    print("PART A-4  |  Building analysis panel")
    print("═"*60)
    panel = build_panel(merged, betas_df)
    save_panel(panel)

    print("\n" + "═"*60)
    print("PART A COMPLETE")
    print(f"  Intermediate data → {DATA_DIR}/")
    print(f"  Next: run  python run_regressions.py  (Part B)")
    print(f"        run  python run_grs.py          (Part C)")
    print("═"*60)
    
    run_part_b()

    print("\n" + "═"*60)
    print("PARTS A + B COMPLETE")
    print(f"  Outputs → {OUTPUT_DIR}/")
    print(f"  Next: add run_part_c() here for Part C (GRS test)")
    print("═"*60)

    run_part_c()

    print("\n" + "="*60)
    print("PARTS A + B + C COMPLETE")
    print(f"  All outputs -> {OUTPUT_DIR}/")
    print("="*60)

# WITH THIS:
if __name__ == "__main__":
        main("ahram_cho")

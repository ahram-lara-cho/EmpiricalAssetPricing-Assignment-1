"""
config.py
─────────────────────────────────────────────────────────────────────────────
Central configuration for BME.70034 Assignment 1.
All tunable constants live here so that changing one value propagates
automatically to every module that imports it.
"""

import os

# ── Project paths ──────────────────────────────────────────────────────────────
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR    = os.path.join(_PROJECT_ROOT, "output")
DATA_DIR      = os.path.join(_PROJECT_ROOT, "data")

# ── Sample period ──────────────────────────────────────────────────────────────
# CRSP download covers 2017–2025 to provide enough history for the 24-month
# rolling burn-in.  The factor-loading panel starts in 2019 (after the burn-in).
SAMPLE_START  = "2017-01-01"
SAMPLE_END    = "2025-12-31"
LOADING_START = "2019-01"     # First month for which betas are reported
LOADING_END   = "2024-12"     # Last month of available CRSP data (as of 2026-04)

# ── CRSP universe filters ──────────────────────────────────────────────────────
# shrcd 10/11 = ordinary domestic common stock (Davis, Fama & French 2000)
# exchcd 1/2/3 = NYSE / NYSE American (AMEX) / NASDAQ
SHARE_CODES    = (10, 11)
EXCHANGE_CODES = (1, 2, 3)

# ── Winsorisation ──────────────────────────────────────────────────────────────
# Monthly cross-sectional winsorisation at 1 % / 99 % following the
# standard practice in the Open Source Asset Pricing library.
WINSOR_LOWER = 0.01
WINSOR_UPPER = 0.99

# ── Rolling regression ─────────────────────────────────────────────────────────
# Assignment specifies window = months t-24 to t-1 (24 months, strictly past).
# Minimum 10 observations required before a beta estimate is kept.
ROLLING_WINDOW = 24
MIN_OBS        = 10

# ── Factor names ───────────────────────────────────────────────────────────────
FF_FACTORS  = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]
ALL_FACTORS = FF_FACTORS + ["CAT"]     # seven-factor model

# ── GRS / portfolio sort ───────────────────────────────────────────────────────
N_QUANTILES        = 5               # quintile (5×5) double sort
SECOND_SORT_FACTOR = "beta_HML"      # second sorting dimension (user's choice)

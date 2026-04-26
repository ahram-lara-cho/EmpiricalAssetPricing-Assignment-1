# Empirical Asset Pricing – Assignment 1
**BME.70034 | Spring 2026**

## Overview
This repository contains the full replication code for Assignment 1. The pipeline downloads CRSP monthly stock data and Fama–French factors from WRDS, constructs a CAT factor, estimates rolling seven-factor betas, and runs cross-sectional regressions and a GRS test.

## Requirements
Python 3.10+ and a valid WRDS account are required.

```bash
pip install -r requirements.txt
```

## How to Run
1. Clone the repository
2. Open `main.py` in Spyder (or any Python environment)
3. On the last line, replace the WRDS username with your own:
   ```python
   main("your_wrds_username")
   ```
4. Run `main.py` — Parts A, B, and C will execute sequentially

Total runtime is approximately 15–20 minutes, most of which is the rolling regression step in Part A-3.

## Project Structure
```
├── main.py                       # Entry point — runs Parts A, B, C
├── requirements.txt
├── data/                         # Auto-generated intermediate parquet files
├── output/                       # Auto-generated tables and heatmaps
└── src/
    ├── config.py                 # Global constants and parameters
    ├── partA_data.py             # CRSP download, FF factors, CAT factor
    ├── partA_factor_loadings.py  # Rolling 24-month OLS beta estimation
    ├── partB_regressions.py      # Four cross-sectional regression specs
    └── partC_grs_test.py         # 5×5 portfolio sort and GRS test
```

## Outputs
| File | Description |
|------|-------------|
| `data/cat_summary.csv` | CAT factor summary statistics and correlations |
| `output/regression_table.csv` | Part B four-specification regression table |
| `output/grs_comparison.csv` | GRS F-statistics for six- and seven-factor models |
| `output/heatmap_7factor.png` | 5×5 alpha heatmap — seven-factor model |
| `output/heatmap_6factor.png` | 5×5 alpha heatmap — six-factor model |

## Notes
- CRSP data on WRDS was available only through December 2024 at the time of execution; the analysis panel covers January 2019 – December 2024 (72 months)
- Fama–French factors are downloaded from WRDS and cover through December 2025
- All methodological assumptions are documented in the code comments with academic citations

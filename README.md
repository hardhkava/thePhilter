# thePhilter: Predicting NYC Residential Sale Prices

Hedonic valuation models for New York City homes (1-3 family houses, condos, co-ops), trained on
**238,395 real sales (2020-2024)** from the NYC Department of Finance, enriched to **108 features**
from PLUTO, the DOF assessment roll (condo apartment sizes), MTA, NYC Parks, NYC DOE, NYPD, the US Census (ACS) and FRED.
The models predict the sale price and flag sales that land far from the predicted value (potentially over- or under-valued).

## Results (2024 test year, never seen in training)
| Model | RMSE (log) | R² (log) | MAE ($) | Median abs % error | Within ±20% |
|---|---|---|---|---|---|
| Median predictor | 0.794 | -0.01 | $693k | 41.5% | 26% |
| Neighbourhood median | 0.669 | 0.28 | $618k | 35.7% | 29% |
| OLS (core features) | 0.513 | 0.58 | $494k | 23.8% | 43% |
| Ridge | 0.430 | 0.70 | $444k | 18.6% | 53% |
| Decision Tree | 0.392 | 0.75 | $344k | 17.7% | 55% |
| Random Forest | 0.356 | 0.80 | $299k | 15.2% | 62% |
| AdaBoost | 0.430 | 0.70 | $372k | 25.5% | 39% |
| Gradient Boosting | 0.344 | 0.81 | $284k | 14.7% | 64% |
| XGBoost | 0.343 | 0.81 | $282k | 14.4% | 65% |
| **LightGBM** | **0.342** | **0.81** | **$282k** | **14.5%** | **65%** |

* PCA (76 of 148 components = 95% of variance) made every tree model worse and slightly helped Ridge.
* Luxury classification (≥ $1.175M): direct LightGBM classifier F1 0.837, PR-AUC 0.920.
* Over/under-valuation: the 80% range contains 78.7% of 2024 sales (calibrated).
* Additional analyses: **B** (visualisation), **E** (error analysis), **F** (interpretability). See `docs/thePhilter_Report.pdf`.

**Model improvement:** our first version (without apartment sizes) had a 17.7% median error overall and 24.8% in
Manhattan. Error analysis showed that small apartments in expensive buildings were valued like the building average,
so we added condo floor areas from the DOF assessment roll and the past prices of the same apartment line, and
retrained everything. Median error fell to 14.5% overall and 15.0% in Manhattan.

Report: [docs/thePhilter_Report.pdf](docs/thePhilter_Report.pdf) · Slides: [docs/thePhilter_Presentation.pptx](docs/thePhilter_Presentation.pptx) ·
Data sources: [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md)

## Team
| Name | Roll No. |
|---|---|
| Hemakshi Jadeja | BT2024002 |
| Aditya Bhat | BT2024035 |
| Hardh Kava | BT2024041 |
| Subhadeep Das | BT2024219 |

## Project structure
```
data/raw/            NYC rolling sales (25 xlsx), PLUTO, MTA stations, 30y mortgage rate   (not in git)
data/external/       ACS 2019 tract tables, parks, schools, NYPD 2019, FRED series         (not in git)
data/processed/      features.parquet, test predictions, valuation flags                  (generated)
src/config.py        paths, constants, split years
src/s01_load_sales.py      load + clean the 25 sales files
src/s02_build_features.py  PLUTO join, spatial/amenity/demographic/macro features, past-sales aggregates
src/s03_eda.py             EDA figures, missingness, VIF, leakage audit
src/features.py            feature groups + Preprocessor (imputation, indicators, one-hot, scaling)
src/s04_train.py           baselines, DT, RF, AdaBoost, GB, XGBoost, LightGBM (+PCA), walk-forward, classification
src/s05_analysis.py        analyses B (visualisation), E (error analysis), F (interpretability) + valuation flags
src/s06_app_assets.py      pre-computed assets for the UI
app/app.py                 Streamlit UI
reports/figures, reports/tables   every figure and number used in the report and slides
reports/build_report.py    builds the report from reports/figures and reports/tables
docs/                      report, slides, data sources
```

## How to run
```bash
pip install -r requirements.txt
python run_all.py                # whole pipeline (~2 h, step s04 is the slow one)
python run_all.py s05_analysis   # resume from a given step
python -m streamlit run app/app.py   # UI at http://localhost:8501
```

## Getting the data
The data is too large for GitHub (PLUTO alone is ~460 MB), so download it into `data/raw` and `data/external`.
The sources are listed in [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md).

## Key design decisions
* **Target:** `log(sale price)`. Raw price skew is 23.8; log price skew is 0.46. Metrics are reported on both scales.
* **Setting:** hedonic valuation at the moment of sale. Every feature is available on the sale date:
  macro series are lagged to their publication date, and neighbourhood aggregates use only the 12 full months *before* the sale month.
* **Validation:** chronological. Train 2020-22, tune on 2023, test on 2024 after refitting on 2020-23.
  We also run walk-forward validation and a leave-one-borough-out check.
* **Leakage audit:** `reports/tables/leakage_audit.csv`. Assessed values, "at present" classes and post-sale fields are dropped.

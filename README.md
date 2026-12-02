# Preoperative albumin‑creatinine ratio for AKI prediction

Code repository for the study investigating the predictive value of preoperative serum albumin‑to‑creatinine ratio for postoperative acute kidney injury after noncardiac surgery.

## Reproducibility Guide
Please run the scripts in the following order:

1. `01_split_then_impute.R`
2. `02_feature_selection.R`
3. `03_model_training_LightGBM.R`
4. `04_calibration_DCA.R`
5. `05_SHAP.R`
6. `06_sensitivity_analysis.R`
7. `07_adjusted_and_RCS_analysis.R`

## Setup
- Put raw data into the `data/` folder
- Update column names inside scripts accordingly
- Random seed is fixed for reproducibility

*Note: Raw patient data cannot be shared due to privacy policies.*

# Tabular Data Classification Project (Credit Score)

End-to-end Machine Learning pipeline on high-dimensional, imbalanced tabular data (`100,000` rows = `12,500` unique customers × `8` monthly records, 3 target classes: `Standard`, `Poor`, `Good`).

## Repository Structure

```text
.
├── archive/                  # Raw, intermediate, processed, and synthetic CSVs
├── figures/                  # Diagnostic plots (missingness, MVI, KDE, correlation diff)
├── results/                  # Student 2 test metrics, predictions, probabilities, feature importances
├── student_1/                # Data cleaning, MVI, encoding/scaling, synthetic data
├── student_2/                # Classical & tree-based models (Perceptron, GBDT + Optuna)
├── student_3/                # Deep tabular model (TabNet) & final evaluation plots
├── requirements.txt
├── .gitignore
└── README.md
```

> **Note:** Run all scripts from the repository root directory so relative paths (`archive/...`, `figures/...`, `results/...`) resolve consistently.

## Setup

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## Data Files (`archive/`)

### Ready-to-Use Files for Modeling (Student 2 & Student 3)

| File | Shape | Description |
| :--- | :--- | :--- |
| `archive/X_train_processed.csv` | `(80000, 54)` | Group-split (`10,000` customers), imputed (`KNNImputer`), encoded, and `RobustScaler`-scaled training features. Zero missing values, zero text columns, underscore-normalized column names, no `Customer_ID`. |
| `archive/X_test_processed.csv` | `(20000, 54)` | Held-out test features (`2,500` unseen customers) transformed using parameters fitted **only** on `X_train`. |
| `archive/y_train.csv` | `(80000, 1)` | Training labels (`Credit_Score`: `Standard` 53.2%, `Poor` 29.1%, `Good` 17.7%). |
| `archive/y_test.csv` | `(20000, 1)` | Test labels (`Credit_Score`: `Standard` 52.9%, `Poor` 28.6%, `Good` 18.5%). |
| `archive/groups_train.csv` | `(80000, 1)` | `Customer_ID` group labels for `X_train`, used for leak-free `StratifiedGroupKFold` cross-validation. |
| `archive/synth_smote_full.csv` | `(127782, 55)` | SMOTE-balanced training dataset (includes `Credit_Score` column; `42,594` rows per class). |
| `archive/synth_ctgan.csv` | `(20000, 55)` | Pure synthetic dataset generated via `CTGAN` (`epochs=150`), used for synthetic quality benchmarking. |

### Intermediate Pipeline Files

| File | Description |
| :--- | :--- |
| `archive/train.csv` | Original raw dataset (`100,000 x 28`). |
| `archive/cleaned_data.csv` | Cleaned dataset after type fixes, PII removal (`ID`, `Name`, `SSN`), domain bounds, and `3 * IQR` outlier filtering (`5.07%` overall / `5.51%` feature missingness; `Customer_ID` retained solely for group splitting). |
| `archive/X_train_knn.csv`, `archive/X_test_knn.csv` | Post-`KNNImputer` group-split datasets prior to categorical encoding and scaling. |

---

## Student 1 — Data Architecture, Preprocessing & Synthetic Data (`student_1/`)

Run in order from the project root:

1. **`student_1/data_cleaning.py`**  
   - Parses corrupted numeric strings, converts `Credit_History_Age` to total months, drops PII (`ID`, `Name`, `SSN`) while retaining `Customer_ID` for group-aware splitting, normalizes corrupted categorical tokens to `NaN`, applies domain bounds + `3 * IQR` outlier filtering, and saves `figures/raw_*.png`, `figures/cleaned_*.png`, and `figures/outliers_scatter_before_after.png`.
2. **`student_1/mvi_comparison.py`**  
   - Performs an 80/20 **customer-level** `GroupShuffleSplit` on `Customer_ID` **before** imputation (and removes `Customer_ID` from features) so all 8 monthly rows of a customer stay in the same split with zero group leakage. Saves `archive/groups_train.csv`.
   - Compares `SimpleImputer` (Median/Mode: `0.6838` Acc / `0.6492` F1-Macro), `IterativeImputer` (MICE: `0.6822` Acc / `0.6469` F1-Macro), and `KNNImputer` (`0.6826` Acc / `0.6468` F1-Macro) — all three perform nearly identically once customer leakage is removed. Saves `X_train_knn.csv`, `X_test_knn.csv`, `y_train.csv`, `y_test.csv`, and `figures/mvi_comparison.png`.
3. **`student_1/encoding_scaling.py`**  
   - Applies Ordinal (`Credit_Mix`), Binary (`Payment_of_Min_Amount`), `OneHotEncoder` (`Occupation`, `Month`, `Payment_Behaviour`), and `MultiLabelBinarizer` (`Type_of_Loan`: `6,261` unique strings → `9` binary flags).
   - Normalizes feature names (spaces → `_`) and scales the 17 continuous numerical columns with `RobustScaler`. Saves `X_train_processed.csv` and `X_test_processed.csv`.
4. **`student_1/synthetic_data.py`**  
   - Generates balanced synthetic samples using `SMOTE` (`+47,782` synthetic rows → `127,782` total) and `CTGAN` (`sdv`, `epochs=150` on a stratified `20,000`-row sample). Saves `synth_smote_full.csv`, `synth_ctgan.csv`, and `figures/class_distribution_smote.png`.
5. **`student_1/synthetic_eval.py`**  
   - Evaluates statistical fidelity:
     - **SMOTE (Synthetic Only):** Mean KS `0.0887` | Mean Wasserstein `0.1105` | Mean Corr Diff `0.0326`
     - **CTGAN:** Mean KS `0.1383` | Mean Wasserstein `0.1731` | Mean Corr Diff `0.0839`
   - Evaluates ML utility on unseen test customers:
     - **TRTR (Real):** `0.6950` Acc / `0.6709` F1-Macro
     - **SMOTE (Balanced):** `0.6978` Acc / `0.6846` F1-Macro (`+0.0137` F1-Macro gain over imbalanced real data)
     - **TSTR (CTGAN):** `0.5784` Acc / `0.5089` F1-Macro
   - Generates `figures/synth_ml_utility.png`, `figures/synth_kde_comparison.png`, and `figures/synth_corr_diff.png`.

---

## Student 2 — Classical & Tree-Based Modeling (`student_2/`)

Run from the project root: `python student_2/models.py`

1. **Leak-Free Cross-Validation**: Uses 5-fold `StratifiedGroupKFold` with `archive/groups_train.csv` for both model selection/Optuna tuning and Perceptron probability calibration.
2. **Default GBDT Comparison (5-Fold Group CV, F1-Macro)**:
   - **LightGBM:** `0.6696 ± 0.0042` (`4.36s`) — selected for Optuna tuning
   - **CatBoost:** `0.6589 ± 0.0034` (`57.45s`)
   - **XGBoost:** `0.6541 ± 0.0051` (`4.61s`)
3. **Optuna Tuning (30 trials)**: Best 5-fold Group CV F1-Macro = `0.6732`.
4. **Held-Out Test Set Results (`20,000` rows / `2,500` unseen customers)**:

| Model | Accuracy | F1-Macro | F1-Weighted | ROC-AUC (OvR) | PR-AUC (Macro) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Perceptron (calibrated) | `0.5577` | `0.3565` | `0.4595` | `0.7803` | `0.6108` |
| LightGBM (Optuna) | `0.7068` | `0.6862` | `0.7072` | `0.8585` | `0.7325` |

5. **Saved Artifacts for Student 3 (`results/`)**:
   - `results/student2_test_metrics.csv`, `results/gbdt_comparison.csv`, `results/gbdt_feature_importance.csv`
   - `results/perceptron_test_preds.npy`, `results/perceptron_test_probs.npy`
   - `results/gbdt_test_preds.npy`, `results/gbdt_test_probs.npy`

---

## Student 3 — TabNet & Comparative Analytics (`student_3/`)

*(To be completed by Student 3)*

- `student_3/...`: `TabNet` (`pytorch-tabnet`) training, attention mask plots, combined ROC/PR curves, and confusion matrix grid (consuming `archive/X_train_processed.csv`, `archive/X_test_processed.csv`, `archive/groups_train.csv`, and `results/*.npy`).

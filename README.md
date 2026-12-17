# Tabular Data Classification Project (Credit Score)

End-to-end Machine Learning pipeline on high-dimensional, imbalanced tabular data (`100,000` rows, 3 target classes: `Standard`, `Poor`, `Good`).

## Repository Structure

```text
.
├── archive/                  # Raw, intermediate, processed, and synthetic CSVs
├── figures/                  # Diagnostic plots (missingness, KDE, correlation diff)
├── student_1/                # Data cleaning, MVI, encoding/scaling, synthetic data
├── student_2/                # Classical & tree-based models (Perceptron, GBDT)
├── student_3/                # Deep tabular model (TabNet) & final evaluation plots
├── requirements.txt
├── .gitignore
└── README.md
```

> **Note:** Run all scripts from the repository root directory so relative paths (`archive/...`, `figures/...`) resolve consistently.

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
| `archive/X_train_processed.csv` | `(80000, 54)` | Imputed (`KNNImputer`), encoded, and `RobustScaler`-scaled training features. Zero missing values, zero text columns, underscore-normalized column names. |
| `archive/X_test_processed.csv` | `(20000, 54)` | Held-out test features transformed using parameters fitted **only** on `X_train`. |
| `archive/y_train.csv` | `(80000, 1)` | Stratified training labels (`Credit_Score`: `Standard`, `Poor`, `Good`). |
| `archive/y_test.csv` | `(20000, 1)` | Stratified test labels (`Credit_Score`). |
| `archive/synth_smote_full.csv` | `(127617, 55)` | SMOTE-balanced training dataset (includes `Credit_Score` column; `42,539` rows per class). Optional for class-imbalance experiments. |
| `archive/synth_ctgan.csv` | `(20000, 55)` | Pure synthetic dataset generated via `CTGAN` (`epochs=150`), used for synthetic quality benchmarking. |

### Intermediate Pipeline Files

| File | Description |
| :--- | :--- |
| `archive/train.csv` | Original raw dataset (`100,000 x 28`). |
| `archive/cleaned_data.csv` | Cleaned dataset after type fixes, PII removal, domain bounds, and `3 * IQR` outlier filtering (`5.28%` missing values). |
| `archive/X_train_knn.csv`, `archive/X_test_knn.csv` | Post-`KNNImputer` split datasets prior to categorical encoding and scaling. |

---

## Student 1 — Data Architecture, Preprocessing & Synthetic Data (`student_1/`)

Run in order from the project root:

1. **`student_1/data_cleaning.py`**  
   - Parses corrupted numeric strings, converts `Credit_History_Age` to total months, drops PII (`ID`, `Customer_ID`, `Name`, `SSN`), normalizes corrupted categorical tokens to `NaN`, applies domain bounds + `3 * IQR` outlier filtering, and saves `figures/raw_*.png` and `figures/cleaned_*.png` (`missingno` plots).
2. **`student_1/mvi_comparison.py`**  
   - Performs stratified 80/20 `train_test_split` **before** imputation to prevent data leakage.
   - Compares `SimpleImputer` (Median/Mode: `0.7947` Acc / `0.7824` F1-Macro), `IterativeImputer` (MICE: `0.8007` Acc / `0.7898` F1-Macro), and `KNNImputer` (`0.8011` Acc / `0.7902` F1-Macro). Saves `X_train_knn.csv` and `X_test_knn.csv`.
3. **`student_1/encoding_scaling.py`**  
   - Applies Ordinal (`Credit_Mix`), Binary (`Payment_of_Min_Amount`), `OneHotEncoder` (`Occupation`, `Month`, `Payment_Behaviour`), and `MultiLabelBinarizer` (`Type_of_Loan`: `6,261` unique strings → `9` binary flags).
   - Normalizes feature names (spaces → `_`) and scales the 17 continuous numerical columns with `RobustScaler`. Saves `X_train_processed.csv` and `X_test_processed.csv`.
4. **`student_1/synthetic_data.py`**  
   - Generates balanced synthetic samples using `SMOTE` and `CTGAN` (`sdv`, `epochs=150` on a stratified `20,000`-row sample). Saves `synth_smote_full.csv` and `synth_ctgan.csv`.
5. **`student_1/synthetic_eval.py`**  
   - Evaluates statistical fidelity (`KS-test`, `Wasserstein Distance`, correlation matrix difference) and ML utility (`TRTR`: `0.7975` Acc / `0.7843` F1-Macro vs `SMOTE`: `0.7655` Acc / `0.7527` F1-Macro vs `TSTR CTGAN`: `0.5837` Acc / `0.5801` F1-Macro).
   - Generates `figures/synth_kde_comparison.png` and `figures/synth_corr_diff.png`.

---

## Student 2 — Classical & Tree-Based Modeling (`student_2/`)

*(To be completed by Student 2)*

- `student_2/...`: Baseline `Perceptron` and tuned GBDT (`XGBoost` / `LightGBM` / `CatBoost`).

---

## Student 3 — TabNet & Comparative Analytics (`student_3/`)

*(To be completed by Student 3)*

- `student_3/...`: `TabNet` (`pytorch-tabnet`) training, attention mask plots, combined ROC/PR curves, and confusion matrix grid.

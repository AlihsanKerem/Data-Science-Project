import pandas as pd
import numpy as np
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns

X_real = pd.read_csv("archive/X_train_processed.csv")
smote_full = pd.read_csv("archive/synth_smote_full.csv")
ctgan_df = pd.read_csv("archive/synth_ctgan.csv")

# Isolate pure synthetic SMOTE rows (exclude original training rows)
X_smote_only = smote_full.drop(columns=["Credit_Score"]).iloc[len(X_real):]
X_ctgan = ctgan_df.drop(columns=["Credit_Score"])

num_cols = [
    "Age", "Annual_Income", "Monthly_Inhand_Salary", "Num_Bank_Accounts",
    "Num_Credit_Card", "Interest_Rate", "Num_of_Loan", "Delay_from_due_date",
    "Num_of_Delayed_Payment", "Changed_Credit_Limit", "Num_Credit_Inquiries",
    "Outstanding_Debt", "Credit_Utilization_Ratio", "Credit_History_Age",
    "Total_EMI_per_month", "Amount_invested_monthly", "Monthly_Balance"
]

for name, X_syn in [("SMOTE (Synthetic Only)", X_smote_only), ("CTGAN", X_ctgan)]:
    ks_scores, wd_scores = [], []
    for col in num_cols:
        ks_stat, _ = ks_2samp(X_real[col], X_syn[col])
        wd = wasserstein_distance(X_real[col], X_syn[col])
        ks_scores.append(ks_stat)
        wd_scores.append(wd)
    print(f"{name:22s} | Mean KS: {np.mean(ks_scores):.4f} | Mean Wasserstein: {np.mean(wd_scores):.4f}")

# ML Utility Evaluation (TRTR vs TSTR)
y_real = pd.read_csv("archive/y_train.csv")["Credit_Score"]
X_test = pd.read_csv("archive/X_test_processed.csv")
y_test = pd.read_csv("archive/y_test.csv")["Credit_Score"]

experiments = [
    ("TRTR (Real)", X_real, y_real),
    ("TSTR (CTGAN)", X_ctgan, ctgan_df["Credit_Score"]),
    ("SMOTE (Balanced)", smote_full.drop(columns=["Credit_Score"]), smote_full["Credit_Score"]),
]

print("\n--- ML Utility Test (TRTR vs TSTR) ---")
for name, X_tr, y_tr in experiments:
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(X_tr, y_tr)
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="macro")
    print(f"{name:22s} | Accuracy: {acc:.4f} | F1-Macro: {f1:.4f}")

# Mandatory Plot 2: Real vs. Synthetic Feature Distributions (KDE)
top_features = ["Annual_Income", "Outstanding_Debt", "Interest_Rate", "Credit_History_Age"]

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for ax, col in zip(axes.ravel(), top_features):
    sns.kdeplot(X_real[col], ax=ax, label="Real", linewidth=2)
    sns.kdeplot(X_smote_only[col], ax=ax, label="SMOTE", linestyle="--")
    sns.kdeplot(X_ctgan[col], ax=ax, label="CTGAN", linestyle=":")
    ax.set_title(f"{col} Distribution")
    ax.legend()

plt.tight_layout()
plt.savefig("figures/synth_kde_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved KDE plot: figures/synth_kde_comparison.png")

# Mandatory Plot 3: Correlation Difference Matrix (|Corr_Real - Corr_Synthetic|)
corr_real = X_real[num_cols].corr()
corr_smote_diff = (corr_real - X_smote_only[num_cols].corr()).abs()
corr_ctgan_diff = (corr_real - X_ctgan[num_cols].corr()).abs()

print(f"Mean Correlation Diff | SMOTE: {corr_smote_diff.values.mean():.4f} | CTGAN: {corr_ctgan_diff.values.mean():.4f}")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
sns.heatmap(corr_smote_diff, ax=axes[0], cmap="Reds", vmin=0, vmax=0.3)
axes[0].set_title("|Corr_Real - Corr_SMOTE|")

sns.heatmap(corr_ctgan_diff, ax=axes[1], cmap="Reds", vmin=0, vmax=0.3)
axes[1].set_title("|Corr_Real - Corr_CTGAN|")

plt.tight_layout()
plt.savefig("figures/synth_corr_diff.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved correlation difference plot: figures/synth_corr_diff.png")
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sdv.metadata import Metadata
from sdv.single_table import CTGANSynthesizer
from plot_utils import plot_class_distribution_comparison

X_train = pd.read_csv("archive/X_train_processed.csv")
y_train = pd.read_csv("archive/y_train.csv")["Credit_Score"]

# 1. SMOTE oversampling on minority classes
print("Class distribution before SMOTE:\n", y_train.value_counts())

smote = SMOTE(random_state=42)
X_smote_full, y_smote_full = smote.fit_resample(X_train, y_train)

# Slice out only the newly generated synthetic rows
X_smote_only = X_smote_full.iloc[len(X_train):]
y_smote_only = y_smote_full.iloc[len(y_train):]

print("\nClass distribution after SMOTE:\n", y_smote_full.value_counts())
print("\nPure synthetic SMOTE rows shape:", X_smote_only.shape)
print("Pure synthetic SMOTE class distribution:\n", y_smote_only.value_counts())

# Plot original vs. post-SMOTE class distribution
plot_class_distribution_comparison(y_train, y_smote_full)

# 2. CTGAN synthetic generation on a stratified 20,000-row sample
train_full = X_train.copy()
train_full["Credit_Score"] = y_train.values

train_sample, _ = train_test_split(
    train_full, train_size=20000, stratify=train_full["Credit_Score"], random_state=42
)

metadata = Metadata.detect_from_dataframes(data={"train": train_sample})
ctgan = CTGANSynthesizer(metadata, epochs=150, batch_size=500, verbose=True)

ctgan.fit({"train": train_sample})
synth_ctgan = ctgan.sample(num_rows=20000)["train"]

# Save synthetic datasets to avoid re-training
# synth_ctgan.to_csv("archive/synth_ctgan.csv", index=False)

smote_df = X_smote_full.copy()
smote_df["Credit_Score"] = y_smote_full.values
# smote_df.to_csv("archive/synth_smote_full.csv", index=False)

print("CTGAN synthetic shape:", synth_ctgan.shape)
print("CTGAN class distribution:\n", synth_ctgan["Credit_Score"].value_counts())

print("\n--- Total Row Count Summary ---")
print(f"Original training set    : {len(X_train):,}")
print(f"Added SMOTE synthetic    : {len(X_smote_only):,}")
print(f"Post-SMOTE total         : {len(X_smote_full):,}")
print(f"CTGAN synthetic generated: {len(synth_ctgan):,}")
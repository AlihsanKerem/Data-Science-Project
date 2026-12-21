import pandas as pd
import numpy as np
from plot_utils import plot_missingness_overview, plot_outlier_cleaning_scatter

def convert(value):
    if pd.isna(value):
        return np.nan
    parts = value.split(" ")
    total_months = (int(parts[0]) * 12) + int(parts[3]) 
    return total_months

df = pd.read_csv("archive/train.csv", low_memory=False)

# Plot raw missingness before cleaning
plot_missingness_overview(df, prefix="raw")

# Strip underscores and convert numeric-like string columns
numerical_columns = [
    "Age", "Annual_Income", "Monthly_Balance", "Amount_invested_monthly",
    "Outstanding_Debt", "Changed_Credit_Limit", "Num_of_Delayed_Payment", "Num_of_Loan"
]
for column in numerical_columns:
    df[column] = df[column].astype(str).str.replace("_", "", regex=False)
    df[column] = pd.to_numeric(df[column], errors="coerce")

# Snapshot numeric Age and Annual_Income before outlier removal
raw_scatter = df[["Age", "Annual_Income"]].copy()

df["Credit_History_Age"] = df["Credit_History_Age"].apply(convert)

# Drop identifier / PII columns (keep Customer_ID for group-aware train/test split)
df = df.drop(columns=["SSN", "ID", "Name"])

# Replace corrupted categorical placeholders with NaN
str_columns = [
    "Month", "Occupation", "Credit_Mix",
    "Payment_of_Min_Amount", "Payment_Behaviour", "Type_of_Loan"
]
for column in str_columns:
    df[column] = df[column].replace(["_______", "_", "NM", "!@9#%8"], np.nan)

# Apply domain validity bounds
df.loc[(df["Age"] < 0) | (df["Age"] > 100), "Age"] = np.nan
df.loc[(df["Num_Bank_Accounts"] < 0) | (df["Num_Bank_Accounts"] > 20), "Num_Bank_Accounts"] = np.nan
df.loc[(df["Num_Credit_Card"] < 0) | (df["Num_Credit_Card"] > 20), "Num_Credit_Card"] = np.nan
df.loc[(df["Num_of_Loan"] < 0) | (df["Num_of_Loan"] > 20), "Num_of_Loan"] = np.nan
df.loc[df["Interest_Rate"] > 100, "Interest_Rate"] = np.nan
df.loc[df["Delay_from_due_date"] < 0, "Delay_from_due_date"] = np.nan
df.loc[(df["Num_of_Delayed_Payment"] < 0) | (df["Num_of_Delayed_Payment"] > 50), "Num_of_Delayed_Payment"] = np.nan
df.loc[df["Num_Credit_Inquiries"] > 50, "Num_Credit_Inquiries"] = np.nan
df.loc[df["Monthly_Balance"] < 0, "Monthly_Balance"] = np.nan

# Filter extreme right-tail outliers using 3 * IQR
for col in ["Annual_Income", "Total_EMI_per_month", "Amount_invested_monthly", "Outstanding_Debt", "Changed_Credit_Limit"]:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    upper_bound = Q3 + 3 * IQR
    df.loc[df[col] > upper_bound, col] = np.nan

# Plot cleaned missingness and before/after outlier scatter
plot_missingness_overview(df, prefix="cleaned")
plot_outlier_cleaning_scatter(raw_scatter, df)

df.to_csv("archive/cleaned_data.csv", index=False)
df.info()
print("--------------------------------")
print(df.describe())

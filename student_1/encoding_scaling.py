import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.preprocessing import RobustScaler
from sklearn.preprocessing import StandardScaler

X_train = pd.read_csv("archive/X_train_knn.csv")
X_test = pd.read_csv("archive/X_test_knn.csv")

def split_loans(series):
    return series.str.replace(", and ", ", ", regex=False).str.split(", ")

# ------------------------

# 1. Ordinal (Credit_Mix) and Binary (Payment_of_Min_Amount) mapping
credit_mix_map = {"Bad": 0, "Standard": 1, "Good": 2}
min_pay_map = {"No": 0, "Yes": 1}

for data in [X_train, X_test]:
    data["Credit_Mix"] = data["Credit_Mix"].map(credit_mix_map)
    data["Payment_of_Min_Amount"] = data["Payment_of_Min_Amount"].map(min_pay_map)

# 2. One-Hot Encoding for nominal categorical columns
ohe_cols = ["Occupation", "Month", "Payment_Behaviour"]
ohe = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")

train_ohe = pd.DataFrame(
    ohe.fit_transform(X_train[ohe_cols]),
    columns=ohe.get_feature_names_out(ohe_cols),
    index=X_train.index,
)
test_ohe = pd.DataFrame(
    ohe.transform(X_test[ohe_cols]),
    columns=ohe.get_feature_names_out(ohe_cols),
    index=X_test.index,
)

X_train = pd.concat([X_train.drop(columns=ohe_cols), train_ohe], axis=1)
X_test = pd.concat([X_test.drop(columns=ohe_cols), test_ohe], axis=1)

print("Shape after One-Hot (Train / Test):", X_train.shape, X_test.shape)

# 3. Multi-label binarization for Type_of_Loan (6,261 combinations -> 9 binary loan flags)
mlb = MultiLabelBinarizer()

train_loans = pd.DataFrame(
    mlb.fit_transform(split_loans(X_train["Type_of_Loan"])),
    columns=[f"Loan_{c}" for c in mlb.classes_],
    index=X_train.index,
)
test_loans = pd.DataFrame(
    mlb.transform(split_loans(X_test["Type_of_Loan"])),
    columns=[f"Loan_{c}" for c in mlb.classes_],
    index=X_test.index,
)

X_train = pd.concat([X_train.drop(columns=["Type_of_Loan"]), train_loans], axis=1)
X_test = pd.concat([X_test.drop(columns=["Type_of_Loan"]), test_loans], axis=1)

# Normalize spaces in feature names for LightGBM / XGBoost compatibility
X_train.columns = X_train.columns.str.replace(" ", "_", regex=False)
X_test.columns = X_test.columns.str.replace(" ", "_", regex=False)

print("Final shape (Train / Test):", X_train.shape, X_test.shape)
print("Remaining non-numeric columns:", X_train.select_dtypes(exclude=["number"]).columns.tolist())

# 4. RobustScaler on continuous numerical columns (outlier-resistant)
num_cols = [
    "Age", "Annual_Income", "Monthly_Inhand_Salary", "Num_Bank_Accounts",
    "Num_Credit_Card", "Interest_Rate", "Num_of_Loan", "Delay_from_due_date",
    "Num_of_Delayed_Payment", "Changed_Credit_Limit", "Num_Credit_Inquiries",
    "Outstanding_Debt", "Credit_Utilization_Ratio", "Credit_History_Age",
    "Total_EMI_per_month", "Amount_invested_monthly", "Monthly_Balance"
]

scaler = RobustScaler()
X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test[num_cols] = scaler.transform(X_test[num_cols])

print("Post-scaling Train medians (expected ~0.0):")
print(X_train[num_cols].median().round(2))

# Save processed datasets for modeling and synthetic data generation
# X_train.to_csv("archive/X_train_processed.csv", index=False)
# X_test.to_csv("archive/X_test_processed.csv", index=False)
print("Processed datasets saved! Final shape:", X_train.shape, X_test.shape)

# Comparison: Unscaled vs StandardScaler vs RobustScaler on Annual_Income
raw_inc = pd.read_csv("archive/X_train_knn.csv")[["Annual_Income"]]

std_inc = StandardScaler().fit_transform(raw_inc)
rob_inc = X_train[["Annual_Income"]].values

print("--- Annual_Income: Unscaled vs StandardScaler vs RobustScaler ---")
print(f"Unscaled       | Median: {raw_inc['Annual_Income'].median():.2f} | Min: {raw_inc['Annual_Income'].min():.2f} | Max: {raw_inc['Annual_Income'].max():.2f}")
print(f"StandardScaler | Median: {pd.Series(std_inc.ravel()).median():.2f} | Min: {std_inc.min():.2f} | Max: {std_inc.max():.2f}")
print(f"RobustScaler   | Median: {pd.Series(rob_inc.ravel()).median():.2f} | Min: {rob_inc.min():.2f} | Max: {rob_inc.max():.2f}")
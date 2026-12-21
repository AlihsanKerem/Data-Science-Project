import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.impute import SimpleImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.impute import KNNImputer
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from plot_utils import plot_model_score_comparison

df = pd.read_csv("archive/cleaned_data.csv")

X = df.drop(columns=["Credit_Score"])
y = df["Credit_Score"]
groups = X.pop("Customer_ID")  # Not a feature; used only for group-aware split

# Group 80/20 train/test split before imputation: all 8 monthly rows of a customer stay in the same split
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups))
X_train = X.iloc[train_idx].reset_index(drop=True)
X_test = X.iloc[test_idx].reset_index(drop=True)
y_train = y.iloc[train_idx].reset_index(drop=True)
y_test = y.iloc[test_idx].reset_index(drop=True)
groups.iloc[train_idx].reset_index(drop=True).to_csv("archive/groups_train.csv", index=False)

num_cols = X_train.select_dtypes(include=["number"]).columns
cat_cols = X_train.select_dtypes(exclude=["number"]).columns

# 1. Baseline Simple MVI (Median / Mode)
X_train_simple = X_train.copy()
X_test_simple = X_test.copy()

num_imputer = SimpleImputer(strategy="median")
cat_imputer = SimpleImputer(strategy="most_frequent")

X_train_simple[num_cols] = num_imputer.fit_transform(X_train_simple[num_cols])
X_test_simple[num_cols] = num_imputer.transform(X_test_simple[num_cols])

X_train_simple[cat_cols] = cat_imputer.fit_transform(X_train_simple[cat_cols])
X_test_simple[cat_cols] = cat_imputer.transform(X_test_simple[cat_cols])

print("Simple MVI missing count (Train / Test):", X_train_simple.isnull().sum().sum(), "/", X_test_simple.isnull().sum().sum())

# 2. IterativeImputer (MICE)
X_train_mice = X_train.copy()
X_test_mice = X_test.copy()

mice_imputer = IterativeImputer(max_iter=10, random_state=42)

X_train_mice[num_cols] = mice_imputer.fit_transform(X_train_mice[num_cols])
X_test_mice[num_cols] = mice_imputer.transform(X_test_mice[num_cols])

X_train_mice[cat_cols] = cat_imputer.fit_transform(X_train_mice[cat_cols])
X_test_mice[cat_cols] = cat_imputer.transform(X_test_mice[cat_cols])

print("MICE missing count (Train / Test):", X_train_mice.isnull().sum().sum(), "/", X_test_mice.isnull().sum().sum())

# 3. KNNImputer (scaled with RobustScaler before distance calculation, then inverse-transformed)
X_train_knn = X_train.copy()
X_test_knn = X_test.copy()

scaler = RobustScaler()
train_scaled = scaler.fit_transform(X_train_knn[num_cols])
test_scaled = scaler.transform(X_test_knn[num_cols])

knn_imputer = KNNImputer(n_neighbors=5)
train_imputed = knn_imputer.fit_transform(train_scaled)
test_imputed = knn_imputer.transform(test_scaled)

X_train_knn[num_cols] = scaler.inverse_transform(train_imputed)
X_test_knn[num_cols] = scaler.inverse_transform(test_imputed)

X_train_knn[cat_cols] = cat_imputer.transform(X_train_knn[cat_cols])
X_test_knn[cat_cols] = cat_imputer.transform(X_test_knn[cat_cols])

print("KNN missing count (Train / Test):", X_train_knn.isnull().sum().sum(), "/", X_test_knn.isnull().sum().sum())

# -----------------------------

datasets = {
    "Simple (Median)": (X_train_simple[num_cols], X_test_simple[num_cols]),
    "MICE (Iterative)": (X_train_mice[num_cols], X_test_mice[num_cols]),
    "KNN": (X_train_knn[num_cols], X_test_knn[num_cols]),
}

mvi_labels, mvi_acc, mvi_f1 = [], [], []

for name, (X_tr, X_te) in datasets.items():
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(X_tr, y_train)
    preds = clf.predict(X_te)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="macro")
    print(f"{name:18s} | Accuracy: {acc:.4f} | F1-Macro: {f1:.4f}")
    mvi_labels.append(name)
    mvi_acc.append(acc)
    mvi_f1.append(f1)

# Plot MVI comparison scores
plot_model_score_comparison(
    mvi_labels,
    mvi_acc,
    mvi_f1,
    title="MVI Methods Comparison (Random Forest)",
    save_path="figures/mvi_comparison.png",
    ylim=(0.55, 0.75),
)

X_train_knn.to_csv("archive/X_train_knn.csv", index=False)
X_test_knn.to_csv("archive/X_test_knn.csv", index=False)
y_train.to_csv("archive/y_train.csv", index=False)
y_test.to_csv("archive/y_test.csv", index=False)
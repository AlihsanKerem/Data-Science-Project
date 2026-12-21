"""
Student 2 - Classical & Tree-Based Models
1. Perceptron baseline (calibrated with group-aware CV to get probabilities)
2. Quick comparison: XGBoost vs LightGBM vs CatBoost (default parameters, 5-fold group CV)
3. Optuna tuning of the best GBDT
4. Test evaluation + save results for Student 3

Run from the project root:  python student_2/models.py
"""

import os
import time

import numpy as np
import pandas as pd
import optuna
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import Perceptron
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             roc_auc_score, average_precision_score)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.preprocessing import label_binarize

RANDOM_STATE = 42
N_TRIALS = int(os.environ.get("N_TRIALS", 30))   # number of Optuna trials
LABELS = {"Poor": 0, "Standard": 1, "Good": 2}   # agreed with Student 3
os.makedirs("results", exist_ok=True)

# ---------------------------------------------------------------- 1. Load data
X_train = pd.read_csv("archive/X_train_processed.csv")
X_test = pd.read_csv("archive/X_test_processed.csv")
y_train = pd.read_csv("archive/y_train.csv").iloc[:, 0].map(LABELS).values
y_test = pd.read_csv("archive/y_test.csv").iloc[:, 0].map(LABELS).values
print("Train:", X_train.shape, "Test:", X_test.shape)

# Group CV: the 8 months of one customer always stay in the same fold
groups = pd.read_csv("archive/groups_train.csv").iloc[:, 0].values
cv = list(StratifiedGroupKFold(n_splits=5, shuffle=True,
                               random_state=RANDOM_STATE)
          .split(X_train, y_train, groups))


def evaluate(name, y_true, preds, probs):
    """Return the main metrics for imbalanced multi-class data."""
    y_bin = label_binarize(y_true, classes=[0, 1, 2])
    return {
        "model": name,
        "accuracy": accuracy_score(y_true, preds),
        "f1_macro": f1_score(y_true, preds, average="macro"),
        "f1_weighted": f1_score(y_true, preds, average="weighted"),
        "roc_auc_ovr": roc_auc_score(y_true, probs, multi_class="ovr",
                                     average="macro"),
        "pr_auc_macro": average_precision_score(y_bin, probs, average="macro"),
    }


# ------------------------------------------------------ 2. Perceptron baseline
# The Perceptron has no predict_proba, so we wrap it with CalibratedClassifierCV
# using the same group-aware CV folds so calibration is also leak-free.
perceptron = CalibratedClassifierCV(
    Perceptron(eta0=0.1, alpha=1e-4, max_iter=1000, class_weight="balanced",
               random_state=RANDOM_STATE),
    method="sigmoid", cv=cv)
perceptron.fit(X_train, y_train)
perc_probs = perceptron.predict_proba(X_test)
perc_preds = perc_probs.argmax(axis=1)

# ----------------------------------- 3. Compare the 3 GBDT (default parameters)
candidates = {
    "XGBoost": XGBClassifier(random_state=RANDOM_STATE, n_jobs=-1,
                             eval_metric="mlogloss"),
    "LightGBM": LGBMClassifier(random_state=RANDOM_STATE, n_jobs=-1,
                               verbose=-1),
    "CatBoost": CatBoostClassifier(random_state=RANDOM_STATE, verbose=0,
                                   thread_count=-1),
}
comparison = []
for name, model in candidates.items():
    start = time.time()
    scores = cross_val_score(model, X_train, y_train, cv=cv,
                             scoring="f1_macro", n_jobs=1)
    comparison.append({"model": name, "cv_f1_macro": scores.mean(),
                       "cv_std": scores.std(),
                       "time_s": time.time() - start})
comparison = pd.DataFrame(comparison).sort_values("cv_f1_macro",
                                                  ascending=False)
comparison.to_csv("results/gbdt_comparison.csv", index=False)
print("\nGBDT comparison (default parameters, 5-fold CV):")
print(comparison.round(4).to_string(index=False))
best_name = comparison.iloc[0]["model"]
print("Best GBDT:", best_name)


# ------------------------------------------------ 4. Optuna tuning (best GBDT)
def build_model(name, p):
    """Create the chosen GBDT with the parameters proposed by Optuna."""
    if name == "LightGBM":
        return LGBMClassifier(random_state=RANDOM_STATE, n_jobs=-1,
                              verbose=-1, **p)
    if name == "XGBoost":
        p = {k.replace("num_leaves", "max_leaves"): v for k, v in p.items()}
        return XGBClassifier(random_state=RANDOM_STATE, n_jobs=-1,
                             eval_metric="mlogloss", **p)
    p = {"iterations": p["n_estimators"], "learning_rate": p["learning_rate"],
         "depth": min(p["max_depth"], 10), "subsample": p["subsample"],
         "bootstrap_type": "Bernoulli"}
    return CatBoostClassifier(random_state=RANDOM_STATE, verbose=0,
                              thread_count=-1, **p)


def objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 800),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2,
                                             log=True),
        "max_depth": trial.suggest_int("max_depth", 4, 12),
        "num_leaves": trial.suggest_int("num_leaves", 31, 255),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
    }
    if best_name == "LightGBM":
        params["subsample_freq"] = 1
    model = build_model(best_name, params)
    return cross_val_score(model, X_train, y_train, cv=cv,
                           scoring="f1_macro").mean()


optuna.logging.set_verbosity(optuna.logging.WARNING)
study = optuna.create_study(direction="maximize",
                            sampler=optuna.samplers.TPESampler(
                                seed=RANDOM_STATE))
study.optimize(objective, n_trials=N_TRIALS)
print("\nBest CV F1-macro after Optuna:", round(study.best_value, 4))
print("Best parameters:", study.best_params)

best_params = dict(study.best_params)
if best_name == "LightGBM":
    best_params["subsample_freq"] = 1
gbdt = build_model(best_name, best_params)
gbdt.fit(X_train, y_train)
gbdt_probs = gbdt.predict_proba(X_test)
gbdt_preds = gbdt_probs.argmax(axis=1)

# ------------------------------------------------------- 5. Test evaluation
results = pd.DataFrame([
    evaluate("Perceptron (calibrated)", y_test, perc_preds, perc_probs),
    evaluate(f"{best_name} (Optuna)", y_test, gbdt_preds, gbdt_probs),
])
results.to_csv("results/student2_test_metrics.csv", index=False)
print("\nTest set results:")
print(results.round(4).to_string(index=False))
names = list(LABELS)
print("\nPerceptron report:\n",
      classification_report(y_test, perc_preds, target_names=names))
print(f"{best_name} report:\n",
      classification_report(y_test, gbdt_preds, target_names=names))

# ----------------------------------------- 6. Save the files for Student 3
# Rows keep the order of X_test_processed.csv, columns of probs = classes 0,1,2
np.save("results/perceptron_test_preds.npy", perc_preds)
np.save("results/perceptron_test_probs.npy", perc_probs)
np.save("results/gbdt_test_preds.npy", gbdt_preds)
np.save("results/gbdt_test_probs.npy", gbdt_probs)

importance = pd.DataFrame({"feature": X_train.columns,
                           "importance": gbdt.feature_importances_})
importance = importance.sort_values("importance", ascending=False)
importance.to_csv("results/gbdt_feature_importance.csv", index=False)
print("\nTop 10 features:")
print(importance.head(10).to_string(index=False))
print("\nAll files saved in results/")

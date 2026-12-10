import json
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
os.makedirs("outputs", exist_ok=True)

CANDIDATES = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
              "tickets_90d", "avg_resolution_hours", "high_priority_tickets",
              "usage_change_pct", "usage_3m_avg_gb", "line", "contract"]

df = pd.read_csv("outputs/subscriber_features.csv")          # file order, never sorted or shuffled
df[["tickets_90d", "high_priority_tickets"]] = df[["tickets_90d", "high_priority_tickets"]].fillna(0)

y = df["churned"]
X = pd.get_dummies(df[CANDIDATES], columns=["line", "contract"], drop_first=True).astype(float)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y)

split_info = {}


def save_split_info():
    with open("outputs/split_and_baseline.json", "w") as f:
        json.dump(split_info, f, indent=2)


# ---------- Task 1: split and lazy baseline ----------
split_info.update({
    "train_rows": int(len(X_train)),
    "test_rows": int(len(X_test)),
    "train_churners": int(y_train.sum()),
    "test_churners": int(y_test.sum()),
    "lazy_accuracy": round(float((y_test == 0).mean()), 4),
    "lazy_recall": 0,
})
save_split_info()


# ---------- Task 2: leakage scan ----------
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

NUMERIC = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
           "tickets_90d", "avg_resolution_hours", "high_priority_tickets",
           "usage_change_pct", "usage_3m_avg_gb"]

leak_cols = pd.DataFrame({
    "retention_offer_declined": df["retention_offer_declined"].astype(float),
    "cancellation_reason": df["cancellation_reason"].notna().astype(float),
})

scan = []
for col in NUMERIC + list(leak_cols.columns):
    values = df[col] if col in NUMERIC else leak_cols[col]
    values = values.fillna(values.median())
    a = roc_auc_score(y, values)
    auc = max(a, 1 - a)
    scan.append((col, round(auc, 3), bool(auc >= 0.90)))
pd.DataFrame(scan, columns=["feature", "single_feature_auc", "flagged"]).to_csv(
    "outputs/leakage_scan.csv", index=False)


# ---------- Task 2b: model with and without the leaks ----------
def fit_lr(train_X, test_X):
    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=1000, random_state=SEED))
    pipe.fit(train_X, y_train)
    auc = roc_auc_score(y_test, pipe.predict_proba(test_X)[:, 1])
    coefs = np.abs(pipe[-1].coef_[0])
    order = np.sort(coefs)
    return auc, order[-1], float(np.median(order[:-1]))


X_leak = pd.concat([X, leak_cols], axis=1)
rows = []
for name, features in [("clean", X), ("with_leaks", X_leak)]:
    auc, biggest, median_other = fit_lr(features.loc[X_train.index], features.loc[X_test.index])
    rows.append((name, round(auc, 3), round(biggest, 3), round(median_other, 3)))
pd.DataFrame(rows, columns=["variant", "test_auc", "largest_abs_coefficient",
                            "median_abs_other_coefficients"]).to_csv(
    "outputs/leakage_model_comparison.csv", index=False)

print(pd.read_csv("outputs/leakage_scan.csv"))
print(pd.read_csv("outputs/leakage_model_comparison.csv"))


# ---------- Task 3: compare 16 model families ----------
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

cv = StratifiedKFold(5, shuffle=True, random_state=SEED)


def make_models():
    return {
        "lr": LogisticRegression(max_iter=1000, random_state=SEED),
        "knn_k3": KNeighborsClassifier(n_neighbors=3),
        "knn_k5": KNeighborsClassifier(n_neighbors=5),
        "knn_k7": KNeighborsClassifier(n_neighbors=7),
        "knn_k9": KNeighborsClassifier(n_neighbors=9),
        "knn_k11": KNeighborsClassifier(n_neighbors=11),
        "knn_k7_manhattan": KNeighborsClassifier(n_neighbors=7, p=1),
        "dt_entropy": DecisionTreeClassifier(criterion="entropy", random_state=SEED),
        "dt_gini": DecisionTreeClassifier(criterion="gini", random_state=SEED),
        "dt_entropy_d4": DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED),
        "rf_10": RandomForestClassifier(n_estimators=10, random_state=SEED),
        "rf_20": RandomForestClassifier(n_estimators=20, random_state=SEED),
        "rf_50": RandomForestClassifier(n_estimators=50, random_state=SEED),
        "rf_100": RandomForestClassifier(n_estimators=100, random_state=SEED),
        "gb_lr0.1": GradientBoostingClassifier(learning_rate=0.1, max_depth=3, n_estimators=100, random_state=SEED),
        "gb_lr0.5": GradientBoostingClassifier(learning_rate=0.5, max_depth=3, n_estimators=100, random_state=SEED),
    }


comparison = []
for name, model in make_models().items():
    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)
    res = cross_validate(pipe, X_train, y_train, cv=cv, return_train_score=True,
                         scoring=["f1", "roc_auc", "accuracy"])
    auc_mean = res["test_roc_auc"].mean()
    auc_std = res["test_roc_auc"].std(ddof=1)
    comparison.append((name,
                       res["test_f1"].mean(), res["test_f1"].std(ddof=1),
                       auc_mean, auc_std, auc_mean - 2 * auc_std, auc_mean + 2 * auc_std,
                       res["test_accuracy"].mean(), res["train_accuracy"].mean(),
                       res["fit_time"].mean()))

pd.DataFrame(comparison, columns=[
    "model", "cv_f1_mean", "cv_f1_std", "cv_auc_mean", "cv_auc_std", "cv_auc_low",
    "cv_auc_high", "cv_accuracy_mean", "train_accuracy_mean", "fit_seconds_mean"]).round(4).to_csv(
    "outputs/model_comparison.csv", index=False)

pd.set_option("display.width", 200)
print(pd.read_csv("outputs/model_comparison.csv")[
    ["model", "cv_f1_mean", "cv_auc_mean", "cv_accuracy_mean", "train_accuracy_mean"]].to_string())


# ---------- Task 4: three ways to handle the imbalance ----------
from imblearn.over_sampling import SMOTE
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

imp = SimpleImputer(strategy="median").fit(X_train)
scaler = StandardScaler().fit(imp.transform(X_train))
Xtr = scaler.transform(imp.transform(X_train))
Xte = scaler.transform(imp.transform(X_test))


def score_variant(name, model, Xa, ya):
    model.fit(Xa, ya)
    pred = model.predict(Xte)
    proba = model.predict_proba(Xte)[:, 1]
    return (name, accuracy_score(y_test, pred), precision_score(y_test, pred),
            recall_score(y_test, pred), f1_score(y_test, pred), roc_auc_score(y_test, proba))


Xs, ys = SMOTE(random_state=SEED).fit_resample(Xtr, y_train)
imbalance = [
    score_variant("none", LogisticRegression(max_iter=1000, random_state=SEED), Xtr, y_train),
    score_variant("class_weight_balanced",
                  LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED), Xtr, y_train),
    score_variant("smote", LogisticRegression(max_iter=1000, random_state=SEED), Xs, ys),
]
pd.DataFrame(imbalance, columns=["strategy", "accuracy", "precision", "recall", "f1", "roc_auc"]).round(4).to_csv(
    "outputs/imbalance_comparison.csv", index=False)

split_info["smote_train_rows"] = int(len(ys))
split_info["smote_train_churners"] = int(ys.sum())
save_split_info()

print(pd.read_csv("outputs/imbalance_comparison.csv").to_string())
print(split_info)


# ---------- Task 5: choose the threshold by money ----------
lr_plain = LogisticRegression(max_iter=1000, random_state=SEED).fit(Xtr, y_train)
proba_test = lr_plain.predict_proba(Xte)[:, 1]

rows = []
for thr in np.round(np.arange(0.10, 0.701, 0.05), 2):
    pred = proba_test >= thr
    tp = int(((pred == 1) & (y_test == 1)).sum())
    fp = int(((pred == 1) & (y_test == 0)).sum())
    fn = int(((pred == 0) & (y_test == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn)
    f1 = 2 * tp / (2 * tp + fp + fn)
    net = tp * 0.35 * 4800 - (tp + fp) * 500
    rows.append((float(thr), tp, fp, fn, round(precision, 4), round(recall, 4), round(f1, 4), round(net, 2)))

threshold_table = pd.DataFrame(rows, columns=[
    "threshold", "tp", "fp", "fn", "precision", "recall", "f1", "net_value_inr"])
threshold_table.to_csv("outputs/threshold_table.csv", index=False)

best_money = threshold_table.loc[threshold_table["net_value_inr"].idxmax()]
best_f1 = threshold_table.loc[threshold_table["f1"].idxmax()]      # first max = lower threshold on a tie
with open("outputs/chosen_threshold.json", "w") as f:
    json.dump({
        "threshold": float(best_money["threshold"]),
        "net_value_inr": float(best_money["net_value_inr"]),
        "f1_optimal_threshold": float(best_f1["threshold"]),
        "net_value_at_f1_optimal_inr": float(best_f1["net_value_inr"]),
    }, f, indent=2)

print(threshold_table.to_string())
print(open("outputs/chosen_threshold.json").read())


# ---------- Task 6: coefficients and out-of-fold churn scores ----------
from sklearn.model_selection import cross_val_predict

pd.DataFrame({"feature": X.columns, "coefficient": lr_plain.coef_[0].round(4)}).to_csv(
    "outputs/lr_coefficients.csv", index=False)

T = float(best_money["threshold"])
pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                     LogisticRegression(max_iter=1000, random_state=SEED))
oof = cross_val_predict(pipe, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                        method="predict_proba")[:, 1].round(4)

band = np.where(oof >= T, "High", np.where(oof >= T / 2, "Medium", "Low"))
scores = pd.DataFrame({"subscriber_id": df["subscriber_id"], "churn_probability": oof, "risk_band": band})
scores.to_csv("outputs/churn_scores.csv", index=False)

summary = {
    "oof_roc_auc": round(float(roc_auc_score(y, oof)), 4),
    "threshold": T,
    "rows_per_band": {b: int((band == b).sum()) for b in ["High", "Medium", "Low"]},
    "churn_rate_per_band": {b: round(float(y[band == b].mean()), 4) for b in ["High", "Medium", "Low"]},
}
with open("outputs/churn_scores_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

# D-4: the same 13 thresholds with the contact cost doubled to INR 1,000
dbl = threshold_table[["threshold", "tp", "fp"]].copy()
dbl["net_value_inr_cost_1000"] = dbl["tp"] * 0.35 * 4800 - (dbl["tp"] + dbl["fp"]) * 1000
dbl.to_csv("outputs/threshold_table_double_cost.csv", index=False)

print(pd.read_csv("outputs/lr_coefficients.csv").to_string())
print(open("outputs/churn_scores_summary.json").read())
print(dbl.to_string())

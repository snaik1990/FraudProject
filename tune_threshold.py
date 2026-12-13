"""Select an F1-balanced operating threshold for Fraud Watch.

Run from the project folder using the same scikit-learn version used to
create fraud_model_final.pkl (requirements.txt pins 1.9.1).

Expected files:
  fraud_model_final.pkl (or models/fraud_model_final.pkl)
  transactions_data.csv and train_fraud_labels.csv
  OR Data/refined/transactions_data.csv and train_fraud_labels.csv

The script does NOT retrain or overwrite the model. It saves a separate
fraud_model_balanced.pkl with the same fitted model and an F1-optimised
validation threshold.
"""
from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

warnings.filterwarnings("default", category=UserWarning)
ROOT = Path(__file__).resolve().parent


def first_existing(paths, description):
    for path in paths:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Cannot find {description}. Checked: " + ", ".join(map(str, paths))
    )


model_path = first_existing(
    [ROOT / "models" / "fraud_model_final.pkl", ROOT / "fraud_model_final.pkl",
     ROOT / "fraud_model_final(1).pkl"],
    "fraud_model_final.pkl",
)
data_dirs = [ROOT / "Data" / "refined", ROOT / "data" / "refined", ROOT]
data_dir = next(
    (d for d in data_dirs
     if any((d / n).is_file() for n in ["transactions_data.csv", "transactions_data(1).csv"])
     and any((d / n).is_file() for n in ["train_fraud_labels.csv", "train_fraud_labels(1).csv"])),
    None,
)
if data_dir is None:
    raise FileNotFoundError("Could not find both transaction and fraud-label CSV files.")


def find_csv(stem):
    return first_existing(
        [data_dir / f"{stem}.csv", data_dir / f"{stem}(1).csv"], stem + ".csv"
    )


artifact = joblib.load(model_path)
if not isinstance(artifact, dict) or "model" not in artifact:
    raise ValueError("The model artifact must be a dictionary containing 'model'.")
model = artifact["model"]
features = artifact["features"]

transactions = pd.read_csv(find_csv("transactions_data"), low_memory=False)
labels = pd.read_csv(find_csv("train_fraud_labels"))

# Reproduce the final notebook's labelled join and leakage-aware features.
transactions["id"] = transactions["id"].astype("string").str.strip()
labels["transaction_id"] = labels["transaction_id"].astype("string").str.strip()
target_candidates = ["fraud_label", "fraud", "is_fraud", "label"]
target = next((c for c in target_candidates if c in labels.columns), None)
if target is None:
    raise ValueError(f"No fraud target column found in labels: {labels.columns.tolist()}")

df = transactions.merge(
    labels[["transaction_id", target]],
    left_on="id", right_on="transaction_id", how="inner", validate="one_to_one",
).drop(columns=["transaction_id"]).rename(columns={target: "fraud_label"})
df["fraud_label"] = pd.to_numeric(df["fraud_label"], errors="raise").astype(int)
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df = df.dropna(subset=["date", "client_id", "amount"]).copy()
df = df.sort_values(["client_id", "date", "id"]).reset_index(drop=True)
df["customer_prior_txn_count"] = df.groupby("client_id").cumcount()
cumulative = df.groupby("client_id")["amount"].cumsum()
prior_cumulative = cumulative - df["amount"]
df["customer_prior_avg_amount"] = np.where(
    df["customer_prior_txn_count"] > 0,
    prior_cumulative / df["customer_prior_txn_count"], np.nan,
)
df["customer_amount_deviation"] = df["amount"] - df["customer_prior_avg_amount"]
df["customer_amount_ratio"] = (
    df["amount"] / df["customer_prior_avg_amount"].replace(0, np.nan)
)
for col in ["customer_amount_deviation", "customer_amount_ratio"]:
    df[col] = df[col].replace([np.inf, -np.inf], np.nan)
df["transaction_hour"] = df["date"].dt.hour
df["use_chip"] = df["use_chip"].astype("string").str.strip().replace({
    "Swipe": "Swipe Transaction", "Chip": "Chip Transaction",
    "Online": "Online Transaction",
})
df["mcc"] = df["mcc"].astype("string").str.strip()

X = df[features].copy()
y = df["fraud_label"].copy()
for col in ["amount", "transaction_hour", "customer_prior_txn_count",
            "customer_prior_avg_amount", "customer_amount_deviation",
            "customer_amount_ratio"]:
    if col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")

# Exact same stratified fit/validation/test split as the final notebook.
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y,
)
X_fit, X_validation, y_fit, y_validation = train_test_split(
    X_train_full, y_train_full, test_size=0.20,
    random_state=42, stratify=y_train_full,
)

validation_probability = model.predict_proba(X_validation[features])[:, 1]
precision_curve, recall_curve, thresholds = precision_recall_curve(
    y_validation, validation_probability,
)
# precision_recall_curve returns one extra precision/recall point without a threshold.
precision_values = precision_curve[:-1]
recall_values = recall_curve[:-1]
f1_values = (2 * precision_values * recall_values) / np.maximum(
    precision_values + recall_values, 1e-15
)
best_index = int(np.argmax(f1_values))
balanced_threshold = float(thresholds[best_index])
predictions = (validation_probability >= balanced_threshold).astype(int)
tn, fp, fn, tp = confusion_matrix(y_validation, predictions, labels=[0, 1]).ravel()

balanced_artifact = dict(artifact)
balanced_artifact.update({
    "threshold": balanced_threshold,
    "threshold_strategy": "maximum_validation_f1",
    "threshold_metrics": {
        "validation_precision": float(precision_score(y_validation, predictions, zero_division=0)),
        "validation_recall": float(recall_score(y_validation, predictions, zero_division=0)),
        "validation_f1": float(f1_score(y_validation, predictions, zero_division=0)),
        "validation_flagged": int(predictions.sum()),
        "validation_tn": int(tn), "validation_fp": int(fp),
        "validation_fn": int(fn), "validation_tp": int(tp),
    },
    "original_threshold": float(artifact["threshold"]),
    "threshold_selection_data": "validation only; test set not used",
})
output_path = ROOT / "fraud_model_balanced.pkl"
joblib.dump(balanced_artifact, output_path)

print(f"scikit-learn version: {sklearn.__version__}")
print(f"Original threshold: {float(artifact['threshold']):.6f}")
print(f"F1-balanced threshold: {balanced_threshold:.6f}")
print(f"Validation precision: {balanced_artifact['threshold_metrics']['validation_precision']:.2%}")
print(f"Validation recall: {balanced_artifact['threshold_metrics']['validation_recall']:.2%}")
print(f"Validation F1: {balanced_artifact['threshold_metrics']['validation_f1']:.4f}")
print(f"Flagged: {int(predictions.sum()):,} / {len(y_validation):,}")
print(f"TN={tn:,}, FP={fp:,}, FN={fn:,}, TP={tp:,}")
print(f"Saved separate balanced artifact: {output_path}")

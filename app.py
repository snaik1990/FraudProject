import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

# ------------------------------------------------------------
# Fraud Watch — final-model dashboard
# Uses the same labelled population, feature engineering and
# stratified fit/validation/test split as 03_fraud_detection_final.ipynb.
# ------------------------------------------------------------

st.set_page_config(
    page_title="Fraud Watch",
    page_icon="🛡️",
    layout="wide",
)

warnings.filterwarnings("ignore", category=UserWarning)

CURRENT_DIR = Path(__file__).resolve().parent
MODEL_PATH_CANDIDATES = [
    CURRENT_DIR / "fraud_model_balanced.pkl",
    CURRENT_DIR / "models" / "fraud_model_balanced.pkl",
    CURRENT_DIR / "models" / "fraud_model_final.pkl",
    CURRENT_DIR / "fraud_model_final.pkl",
    CURRENT_DIR / "fraud_model_final(1).pkl",
]
DATA_FILE_CANDIDATES = {
    "transactions": ("transactions_data.csv", "transactions_data(1).csv"),
    "labels": ("train_fraud_labels.csv", "train_fraud_labels(1).csv"),
}


def resolve_data_file(data_dir: Path, file_key: str):
    """Resolve canonical project filenames or the names used by uploaded files."""
    for filename in DATA_FILE_CANDIDATES[file_key]:
        candidate = data_dir / filename
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not find {file_key} CSV in {data_dir}. "
        f"Expected one of: {', '.join(DATA_FILE_CANDIDATES[file_key])}"
    )


def find_project_data_dir():
    """Find Data/refined or data/refined, with a flat-file fallback beside app.py."""
    for root in (CURRENT_DIR, *CURRENT_DIR.parents):
        for folder in ("Data", "data"):
            candidate = root / folder / "refined"
            if candidate.is_dir():
                try:
                    resolve_data_file(candidate, "transactions")
                    resolve_data_file(candidate, "labels")
                    return candidate
                except FileNotFoundError:
                    pass

    # Convenient fallback for a demo folder containing app.py and the two CSVs.
    try:
        resolve_data_file(CURRENT_DIR, "transactions")
        resolve_data_file(CURRENT_DIR, "labels")
        return CURRENT_DIR
    except FileNotFoundError:
        return None


MODEL_PATH = next(
    (path for path in MODEL_PATH_CANDIDATES if path.is_file()),
    None,
)
DATA_DIR = find_project_data_dir()


@st.cache_resource
def load_model_artifact(model_path: str):
    artifact = joblib.load(model_path)

    if not isinstance(artifact, dict) or "model" not in artifact:
        raise ValueError(
            "The model file is not the expected final artifact dictionary."
        )

    model = artifact["model"]
    threshold = float(artifact["threshold"])
    features = artifact.get("features")

    if not features:
        raise ValueError("The model artifact does not contain its feature list.")

    if not hasattr(model, "predict_proba"):
        raise ValueError("The saved model does not support predict_proba().")

    return model, threshold, list(features), artifact


@st.cache_data(show_spinner="Loading and preparing labelled transactions...")
def load_and_prepare_data(data_dir: str):
    data_path = Path(data_dir)

    transactions = pd.read_csv(
        resolve_data_file(data_path, "transactions"),
        low_memory=False,
    )
    labels = pd.read_csv(resolve_data_file(data_path, "labels"))

    target_candidates = ["fraud_label", "fraud", "is_fraud", "label"]
    target_column = next(
        (column for column in target_candidates if column in labels.columns),
        None,
    )

    if "id" not in transactions.columns:
        raise ValueError("transactions_data.csv is missing the 'id' column.")
    if "transaction_id" not in labels.columns:
        raise ValueError("train_fraud_labels.csv is missing 'transaction_id'.")
    if target_column is None:
        raise ValueError(
            "Could not identify the fraud target column in train_fraud_labels.csv."
        )

    transactions["id"] = (
        transactions["id"].astype("string").str.strip()
    )
    labels["transaction_id"] = (
        labels["transaction_id"].astype("string").str.strip()
    )

    # This is the same one-to-one labelled join used in the final notebook.
    df = transactions.merge(
        labels[["transaction_id", target_column]],
        left_on="id",
        right_on="transaction_id",
        how="inner",
        validate="one_to_one",
    )
    df = df.drop(columns=["transaction_id"]).rename(
        columns={target_column: "fraud_label"}
    )
    df["fraud_label"] = pd.to_numeric(
        df["fraud_label"], errors="raise"
    ).astype(int)

    # Reproduce the final notebook's leakage-aware behavioural features.
    required = ["date", "client_id", "amount", "use_chip", "mcc"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(
            "The transaction data is missing required columns: "
            + ", ".join(missing)
        )

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "client_id", "amount"]).copy()
    df = df.sort_values(
        ["client_id", "date", "id"]
    ).reset_index(drop=True)

    df["customer_prior_txn_count"] = (
        df.groupby("client_id").cumcount()
    )
    cumulative_amount = df.groupby("client_id")["amount"].cumsum()
    prior_cumulative_amount = cumulative_amount - df["amount"]

    df["customer_prior_avg_amount"] = np.where(
        df["customer_prior_txn_count"] > 0,
        prior_cumulative_amount / df["customer_prior_txn_count"],
        np.nan,
    )
    df["customer_amount_deviation"] = (
        df["amount"] - df["customer_prior_avg_amount"]
    )
    df["customer_amount_ratio"] = (
        df["amount"]
        / df["customer_prior_avg_amount"].replace(0, np.nan)
    )

    for column in [
        "customer_amount_deviation",
        "customer_amount_ratio",
    ]:
        df[column] = df[column].replace([np.inf, -np.inf], np.nan)

    df["transaction_hour"] = df["date"].dt.hour
    df["use_chip"] = df["use_chip"].astype("string").str.strip()
    df["use_chip"] = df["use_chip"].replace(
        {
            "Swipe": "Swipe Transaction",
            "Chip": "Chip Transaction",
            "Online": "Online Transaction",
        }
    )
    df["mcc"] = df["mcc"].astype("string").str.strip()

    features = [
        "amount",
        "use_chip",
        "mcc",
        "transaction_hour",
        "customer_prior_txn_count",
        "customer_prior_avg_amount",
        "customer_amount_deviation",
        "customer_amount_ratio",
    ]
    numerical_features = [
        "amount",
        "transaction_hour",
        "customer_prior_txn_count",
        "customer_prior_avg_amount",
        "customer_amount_deviation",
        "customer_amount_ratio",
    ]

    X = df[features].copy()
    y = df["fraud_label"].copy()

    for column in numerical_features:
        X[column] = pd.to_numeric(X[column], errors="coerce")

    # Exact stratified split settings from the final notebook.
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )
    X_fit, X_validation, y_fit, y_validation = train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.20,
        random_state=42,
        stratify=y_train_full,
    )

    return df, X_validation, y_validation, X_test, y_test


def evaluate_at_threshold(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    return {
        "predictions": predictions,
        "flagged": int(predictions.sum()),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def render_confusion_matrix(metrics):
    matrix = pd.DataFrame(
        [
            [metrics["tn"], metrics["fp"]],
            [metrics["fn"], metrics["tp"]],
        ],
        index=["Actual legitimate", "Actual fraud"],
        columns=["Predicted legitimate", "Predicted fraud"],
    )
    st.dataframe(matrix, use_container_width=True)


# ------------------------------------------------------------
# Header and setup validation
# ------------------------------------------------------------

st.title("🛡️ Fraud Watch")
st.caption(
    "Debit Card Fraud Detection | Final Logistic Regression Model"
)

if MODEL_PATH is None:
    st.error(
        "Could not find fraud_model_balanced.pkl or fraud_model_final.pkl. Place the model in the "
        "'models' folder beside app.py, or directly beside app.py."
    )
    st.stop()

if DATA_DIR is None:
    st.error(
        "Could not find Data/refined containing transactions_data.csv "
        "and train_fraud_labels.csv. Keep the notebook's project folder "
        "structure, or place the data files in Data/refined."
    )
    st.stop()

try:
    fraud_model, saved_threshold, model_features, model_artifact = (
        load_model_artifact(str(MODEL_PATH))
    )
    (
        all_transactions,
        X_validation,
        y_validation,
        X_test,
        y_test,
    ) = load_and_prepare_data(str(DATA_DIR))

    missing_features = [
        feature for feature in model_features
        if feature not in X_validation.columns
    ]
    if missing_features:
        raise ValueError(
            "The dataset does not produce the model's required features: "
            + ", ".join(missing_features)
        )

    validation_probabilities = fraud_model.predict_proba(
        X_validation[model_features]
    )[:, 1]
    test_probabilities = fraud_model.predict_proba(
        X_test[model_features]
    )[:, 1]

except Exception as exc:
    st.error(f"Fraud Watch could not initialise: {exc}")
    st.info(
        "Check that the CSV files match the final notebook and that "
        "the scikit-learn version used to load the pickle matches "
        "the version used when the model was saved."
    )
    st.stop()


# ------------------------------------------------------------
# Sidebar navigation
# ------------------------------------------------------------

st.sidebar.title("Fraud Watch")
st.sidebar.caption("Investigation workspace")
page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Review Flagged Transactions",
        "Threshold Trade-offs",
        "Check a Transaction",
    ],
)

st.sidebar.divider()
st.sidebar.write("**Model:** Logistic Regression")
st.sidebar.write(f"**Saved threshold:** {saved_threshold:.2%}")
st.sidebar.write(f"**Features:** {len(model_features)}")
st.sidebar.write(f"**Selected C:** {model_artifact.get('selected_C', 'N/A')}")
st.sidebar.caption("Validation data is used for interactive threshold analysis.")


# ------------------------------------------------------------
# 1. OVERVIEW
# ------------------------------------------------------------

if page == "Overview":
    st.header("Model Performance Overview")

    validation_metrics = evaluate_at_threshold(
        y_validation, validation_probabilities, saved_threshold
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Validation transactions", f"{len(y_validation):,}")
    c2.metric("Flagged transactions", f"{validation_metrics['flagged']:,}")
    c3.metric("Precision", f"{validation_metrics['precision']:.2%}")
    c4.metric("Recall", f"{validation_metrics['recall']:.2%}")

    st.subheader("Validation performance")
    c1, c2, c3 = st.columns(3)
    c1.metric(
        "PR-AUC",
        f"{average_precision_score(y_validation, validation_probabilities):.4f}",
    )
    c2.metric(
        "ROC-AUC",
        f"{roc_auc_score(y_validation, validation_probabilities):.4f}",
    )
    c3.metric("F1-score", f"{validation_metrics['f1']:.4f}")

    st.subheader("Validation confusion matrix")
    render_confusion_matrix(validation_metrics)

    if model_artifact.get("threshold_strategy") == "maximum_validation_f1":
        st.info(
            f"The balanced operating threshold is {saved_threshold:.2%}. "
            "It was selected by maximising validation F1-score, the harmonic "
            "mean of precision and recall. The original model threshold is "
            f"{float(model_artifact.get('original_threshold', saved_threshold)):.2%}."
        )
    else:
        st.info(
            f"The saved operating threshold is {saved_threshold:.2%}. "
            f"The final notebook selected it on validation data using a "
            f"{float(model_artifact.get('precision_floor', 0.15)):.0%} "
            "minimum precision constraint and maximising recall among eligible thresholds."
        )

    st.divider()
    st.subheader("Held-out test results")
    test_metrics = evaluate_at_threshold(
        y_test, test_probabilities, saved_threshold
    )

    t1, t2, t3, t4 = st.columns(4)
    t1.metric("Test PR-AUC", f"{average_precision_score(y_test, test_probabilities):.4f}")
    t2.metric("Test ROC-AUC", f"{roc_auc_score(y_test, test_probabilities):.4f}")
    t3.metric("Test precision", f"{test_metrics['precision']:.2%}")
    t4.metric("Test recall", f"{test_metrics['recall']:.2%}")

    st.caption(
        "Test results use the saved validation-selected threshold. "
        "The test set is not used by the interactive threshold controls."
    )


# ------------------------------------------------------------
# 2. REVIEW FLAGGED TRANSACTIONS
# ------------------------------------------------------------

elif page == "Review Flagged Transactions":
    st.header("Review Flagged Transactions")
    st.write(
        "Explore validation transactions that the model flags at the "
        "selected operating threshold."
    )

    review_df = all_transactions.loc[X_validation.index].copy()
    review_df["fraud_probability"] = validation_probabilities
    review_df["predicted_fraud"] = (
        validation_probabilities >= saved_threshold
    ).astype(int)
    # Risk bands start at the actual saved alert threshold, so every flagged
    # transaction belongs to Medium or High and is visible in the default view.
    review_df["risk_level"] = np.select(
        [
            review_df["fraud_probability"] >= 0.70,
            review_df["fraud_probability"] >= saved_threshold,
        ],
        ["High", "Medium"],
        default="Low",
    )

    flagged_df = review_df[
        review_df["predicted_fraud"] == 1
    ].copy()

    f1, f2, f3 = st.columns(3)
    f1.metric("Flagged", f"{len(flagged_df):,}")
    f2.metric(
        "Flagged and labelled fraud",
        f"{int(flagged_df['fraud_label'].sum()):,}",
    )
    f3.metric(
        "Flagged but labelled legitimate",
        f"{int((flagged_df['fraud_label'] == 0).sum()):,}",
    )

    left, right = st.columns(2)
    with left:
        risk_filter = st.multiselect(
            "Risk band",
            ["Low", "Medium", "High"],
            default=["Medium", "High"],
        )
    with right:
        channel_values = sorted(
            flagged_df["use_chip"].dropna().astype(str).unique().tolist()
        )
        channel_filter = st.multiselect(
            "Payment method",
            channel_values,
            default=channel_values,
        )

    filtered = flagged_df[
        flagged_df["risk_level"].astype(str).isin(risk_filter)
        & flagged_df["use_chip"].astype(str).isin(channel_filter)
    ].copy()

    display_columns = [
        column for column in [
            "id",
            "date",
            "client_id",
            "amount",
            "use_chip",
            "mcc",
            "fraud_probability",
            "risk_level",
            "fraud_label",
        ]
        if column in filtered.columns
    ]

    st.caption(
        "Fraud label is included for this educational validation-data demo "
        "so model predictions can be compared with known labels. In a live "
        "production workflow, this would be replaced by an investigation outcome."
    )

    st.dataframe(
        filtered[display_columns].sort_values(
            "fraud_probability", ascending=False
        ).style.format(
            {
                "amount": "{:,.2f}",
                "fraud_probability": "{:.2%}",
            },
            na_rep="—",
        ),
        use_container_width=True,
        hide_index=True,
    )

    csv_data = filtered[display_columns].to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download filtered flagged transactions (CSV)",
        data=csv_data,
        file_name="fraud_watch_flagged_transactions.csv",
        mime="text/csv",
    )

    st.divider()
    st.subheader("Investigate an individual transaction")

    if not filtered.empty:
        selected_id = st.selectbox(
            "Select transaction ID",
            filtered["id"].astype(str).tolist(),
        )
        selected = filtered[
            filtered["id"].astype(str) == selected_id
        ].iloc[0]

        d1, d2, d3 = st.columns(3)
        d1.metric("Fraud probability", f"{selected['fraud_probability']:.2%}")
        d2.metric("Transaction amount", f"{selected['amount']:,.2f}")
        d3.metric("Risk band", str(selected["risk_level"]))

        details = {
            "Transaction ID": selected.get("id"),
            "Customer ID": selected.get("client_id"),
            "Date": selected.get("date"),
            "Payment method": selected.get("use_chip"),
            "Merchant category code": selected.get("mcc"),
            "Transaction hour": selected.get("transaction_hour"),
            "Previous transaction count": selected.get("customer_prior_txn_count"),
            "Previous average amount": selected.get("customer_prior_avg_amount"),
            "Amount deviation": selected.get("customer_amount_deviation"),
            "Amount ratio": selected.get("customer_amount_ratio"),
            "Known validation label": (
                "Fraud" if int(selected["fraud_label"]) == 1 else "Legitimate"
            ),
        }
        st.dataframe(
            pd.DataFrame(
                [{"Field": key, "Value": value} for key, value in details.items()]
            ),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No transactions match the selected filters.")


# ------------------------------------------------------------
# 3. THRESHOLD TRADE-OFFS
# ------------------------------------------------------------

elif page == "Threshold Trade-offs":
    st.header("Investigate Threshold Trade-offs")
    st.write(
        "Move the threshold to see how the number of alerts, precision, "
        "recall and missed fraud change. All interactive metrics below "
        "are calculated on the validation partition."
    )

    selected_threshold = st.slider(
        "Fraud classification threshold",
        min_value=0.01,
        max_value=0.99,
        value=float(np.clip(saved_threshold, 0.01, 0.99)),
        step=0.01,
        format="%.2f",
    )

    current = evaluate_at_threshold(
        y_validation, validation_probabilities, selected_threshold
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Flagged transactions", f"{current['flagged']:,}")
    c2.metric("Precision", f"{current['precision']:.2%}")
    c3.metric("Recall", f"{current['recall']:.2%}")
    c4.metric("F1-score", f"{current['f1']:.4f}")

    c1, c2 = st.columns(2)
    c1.metric("False positives", f"{current['fp']:,}")
    c2.metric("False negatives", f"{current['fn']:,}")

    st.subheader("Confusion matrix at selected threshold")
    render_confusion_matrix(current)

    st.divider()
    st.subheader("How performance changes with threshold")

    threshold_rows = []
    for threshold_value in np.linspace(0.01, 0.99, 99):
        values = evaluate_at_threshold(
            y_validation,
            validation_probabilities,
            float(threshold_value),
        )
        threshold_rows.append(
            {
                "Threshold": threshold_value,
                "Precision": values["precision"],
                "Recall": values["recall"],
                "F1-score": values["f1"],
                "Flagged transactions": values["flagged"],
                "False positives": values["fp"],
                "False negatives": values["fn"],
            }
        )

    curve_df = pd.DataFrame(threshold_rows).set_index("Threshold")
    st.line_chart(
        curve_df[["Precision", "Recall", "F1-score"]],
        use_container_width=True,
    )

    st.subheader("Alert volume by threshold")
    st.line_chart(
        curve_df[["Flagged transactions", "False positives", "False negatives"]],
        use_container_width=True,
    )

    st.subheader("Compare selected operating points")
    comparison_points = sorted(
        set(
            [
                0.20,
                0.30,
                0.40,
                0.50,
                0.60,
                0.70,
                0.80,
                round(saved_threshold, 2),
                round(selected_threshold, 2),
            ]
        )
    )

    comparison_rows = []
    for threshold_value in comparison_points:
        values = evaluate_at_threshold(
            y_validation,
            validation_probabilities,
            threshold_value,
        )
        comparison_rows.append(
            {
                "Threshold": threshold_value,
                "Flagged": values["flagged"],
                "Precision": values["precision"],
                "Recall": values["recall"],
                "F1-score": values["f1"],
                "False positives": values["fp"],
                "False negatives": values["fn"],
            }
        )

    comparison_df = pd.DataFrame(comparison_rows)
    st.dataframe(
        comparison_df.style.format(
            {
                "Threshold": "{:.0%}",
                "Precision": "{:.2%}",
                "Recall": "{:.2%}",
                "F1-score": "{:.4f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    if model_artifact.get("threshold_strategy") == "maximum_validation_f1":
        st.info(
            f"The saved balanced threshold is {saved_threshold:.2%}, selected "
            "by maximising F1-score on validation data. F1 balances precision "
            "and recall. The slider is for investigation; moving it does not "
            "overwrite the saved model threshold."
        )
    else:
        precision_floor = float(model_artifact.get("precision_floor", 0.15))
        st.info(
            f"The final notebook selected {saved_threshold:.2%} as its operating "
            f"threshold by maximising validation recall among thresholds meeting "
            f"the {precision_floor:.0%} precision floor. The slider is for "
            "investigation; moving it does not overwrite the saved model threshold."
        )


# ------------------------------------------------------------
# 4. MANUAL TRANSACTION CHECK — retained from existing app
# ------------------------------------------------------------

elif page == "Check a Transaction":
    st.header("Check a Transaction")
    st.write(
        "Enter transaction details to obtain a fraud probability "
        "from the saved final model."
    )

    with st.form("transaction_check_form"):
        amount = st.number_input(
            "Transaction amount",
            min_value=0.0,
            value=100.0,
            step=10.0,
        )
        use_chip = st.selectbox(
            "Payment method",
            [
                "Swipe Transaction",
                "Chip Transaction",
                "Online Transaction",
            ],
        )
        mcc = st.number_input(
            "Merchant Category Code (MCC)",
            min_value=0,
            value=5411,
            step=1,
        )
        transaction_hour = st.slider(
            "Transaction hour",
            min_value=0,
            max_value=23,
            value=14,
        )

        st.subheader("Customer transaction history")
        prior_count = st.number_input(
            "Previous transaction count",
            min_value=0,
            value=0,
            step=1,
        )
        prior_average = st.number_input(
            "Previous average transaction amount",
            min_value=0.0,
            value=0.0,
            step=10.0,
        )

        submitted = st.form_submit_button("Check Transaction")

    if submitted:
        if prior_count == 0 or prior_average <= 0:
            prior_average_for_model = np.nan
            amount_deviation = np.nan
            amount_ratio = np.nan
        else:
            prior_average_for_model = float(prior_average)
            amount_deviation = float(amount - prior_average)
            amount_ratio = float(amount / prior_average)

        transaction_values = {
            "amount": float(amount),
            "use_chip": str(use_chip),
            "mcc": str(int(mcc)),
            "transaction_hour": int(transaction_hour),
            "customer_prior_txn_count": int(prior_count),
            "customer_prior_avg_amount": prior_average_for_model,
            "customer_amount_deviation": amount_deviation,
            "customer_amount_ratio": amount_ratio,
        }

        missing = [
            feature for feature in model_features
            if feature not in transaction_values
        ]
        if missing:
            st.error("Missing model inputs: " + ", ".join(missing))
        else:
            transaction = pd.DataFrame(
                [
                    {
                        feature: transaction_values[feature]
                        for feature in model_features
                    }
                ],
                columns=model_features,
            )
            fraud_score = float(
                fraud_model.predict_proba(transaction)[0, 1]
            )

            st.subheader("Prediction result")
            if fraud_score >= saved_threshold:
                st.error("⚠️ Potential fraud — flag for further review.")
            else:
                st.success("Below the saved fraud alert threshold.")

            st.metric("Fraud probability", f"{fraud_score:.2%}")
            st.caption(
                f"Saved classification threshold: {saved_threshold:.2%}"
            )
            st.progress(float(np.clip(fraud_score, 0.0, 1.0)))

            with st.expander("Features sent to the model"):
                st.dataframe(transaction.T, use_container_width=True)


# ------------------------------------------------------------
# Footer
# ------------------------------------------------------------

st.divider()
st.caption(
    "Fraud Watch | Final Logistic Regression | AI Intermediate Course Project"
)

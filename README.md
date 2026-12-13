# 💳 Fraud Watch – Debit Card Fraud Detection System

## 1. Project Overview

Fraud Watch is a machine learning-based debit card fraud detection system developed as part of an AI Intermediate course project.

The objective is to identify potentially fraudulent transactions while controlling the number of false alerts generated for manual investigation.

The main business question addressed by this project is:

> **Are we catching fraud without flooding reviewers with false alerts?**

The project uses Logistic Regression to estimate the probability of fraud for each transaction. A configurable classification threshold is then applied to decide whether a transaction should be flagged for further review.

A Streamlit dashboard provides an interactive interface to explore model performance, review flagged transactions, understand threshold trade-offs and test individual transactions.

## 2. Project Objectives

- Analyse transaction data and identify patterns associated with fraudulent activity.
- Develop a baseline fraud detection model.
- Improve model performance through feature engineering and model optimisation.
- Balance precision and recall to reduce unnecessary fraud alerts.
- Evaluate the final model using an independent test dataset.
- Build an interactive dashboard to demonstrate the model.

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Model | Logistic Regression |
| Model Persistence | Joblib |
| Visualisation | Matplotlib, Seaborn |
| Dashboard | Streamlit |
| Development Environment | Jupyter Notebook / VS Code |

## 4. Project Structure

```text
fraud detection/
│
├── Data/
│   ├── original/
│   └── refined/
│       ├── transactions_data.csv
│       ├── train_fraud_labels.csv
│       ├── mcc_codes.csv
│       └── users_data.csv
│
├── notebook/
│   ├── 01_fraud_detection_baseline.ipynb
│   ├── 02_fraud_detection_improved.ipynb
│   └── 03_fraud_detection_final.ipynb
│
├── results/
│   └── balanced_model_test_comparison.csv
│
├── app.py
├── fraud_model_balanced.pkl
├── tune_threshold.py
├── README.md
├── requirements.txt
└── .gitignore
```

### Important files

- **app.py:** Streamlit application for interactive fraud detection.
- **fraud_model_balanced.pkl:** Final model artifact used by the dashboard, including the selected classification threshold and model feature information.
- **tune_threshold.py:** Selects the classification threshold using validation data and saves the balanced model artifact.
- **balanced_model_test_comparison.csv:** Contains the comparison of original and balanced model performance on the test dataset.
- **notebook/:** Contains the baseline, improved and final model development stages.

## 5. Model Development Approach

The project was developed in three stages.

### Stage 1 – Baseline Model

A baseline Logistic Regression model was developed to establish initial fraud detection performance.

### Stage 2 – Improved Model

Feature engineering and model improvements were introduced to improve the model's ability to distinguish fraudulent transactions from genuine transactions.

### Stage 3 – Balanced Model

The final probability model was retained, and its classification threshold was optimised using validation data.

The threshold was selected by maximising the F1-score.

F1-score is the harmonic mean of precision and recall:

\[
F1 = 2 \times \frac{Precision \times Recall}{Precision + Recall}
\]

This approach aims to balance the number of correctly identified fraud cases against the number of false alerts.

**Important:** The model was not retrained during threshold tuning. The probability model remained unchanged; only the classification threshold was adjusted.

## 6. Final Model Evaluation

The final balanced model was evaluated against the original model using the same held-out test dataset.

### Test Results

| Metric | Original Model | Balanced Model |
|---|---:|---:|
| Classification Threshold | 0.2895 | 0.8614 |
| Precision | 14.99% | **56.80%** |
| Recall | **90.36%** | 66.39% |
| F1-score | 0.2571 | **0.6122** |
| Flagged Transactions | 16,071 | 3,116 |
| False Positives | 13,662 | 1,346 |
| False Negatives | 257 | 896 |
| PR-AUC | 0.5445 | 0.5445 |
| ROC-AUC | 0.9270 | 0.9270 |

### Key Observations

- Precision improved from 14.99% to 56.80%.
- F1-score improved from 0.2571 to 0.6122.
- False positives reduced from 13,662 to 1,346.
- The number of flagged transactions reduced from 16,071 to 3,116.
- Recall decreased from 90.36% to 66.39%, meaning more fraudulent transactions were missed.
- PR-AUC and ROC-AUC remained unchanged because the underlying probability model was not retrained.

### Business Interpretation

The balanced model significantly reduces unnecessary alerts and improves the proportion of flagged transactions that are actually fraudulent.

However, this comes at the cost of lower fraud detection recall.

The final model was selected because it provides a better balance between precision and recall, as measured by F1-score.

The choice of threshold would depend on the business cost of missed fraud versus unnecessary manual investigations.

## 7. Streamlit Dashboard

The application provides four main sections.

### 1. Overview

Provides an overall view of the model's performance, including:

- Precision, recall and F1-score.
- Confusion matrix.
- Fraud detection performance.
- Classification threshold.

### 2. Review Flagged Transactions

Allows users to:

- Explore transactions flagged by the model.
- Review transaction details.
- Examine fraud probability and risk classification.
- Investigate individual flagged transactions.

### 3. Threshold Trade-offs

Allows users to adjust the classification threshold and observe its impact on:

- Precision.
- Recall.
- F1-score.
- Number of flagged transactions.
- False positives and false negatives.

This section demonstrates the trade-off between catching more fraud and reducing unnecessary alerts.

### 4. Check a Transaction

Allows users to enter transaction information and obtain a fraud prediction.

The application displays:

- Fraud probability.
- Classification result.
- Selected threshold.
- Transaction features supplied to the model.

## 8. Installation and Setup

### Prerequisites

- Python installed.
- pip package manager.
- VS Code or another Python development environment.

### Step 1 – Clone or download the project

Open the project directory in a terminal.

### Step 2 – Create a virtual environment (recommended)

```bash
python -m venv venv
```

Activate the environment:

**Windows:**

```bash
venv\Scripts\activate
```

### Step 3 – Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4 – Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your browser.

## 9. Threshold Tuning (Optional)

The balanced model artifact is already available in the project root.

To reproduce the threshold selection and generate the balanced model again, run:

```bash
python tune_threshold.py
```

The script uses validation data to select the threshold that maximises F1-score and saves the resulting model artifact as:

```text
fraud_model_balanced.pkl
```

This step is optional when running the existing dashboard.

## 10. Key Learning Outcomes

Through this project, the following concepts were explored:

- Data exploration and preprocessing.
- Feature engineering.
- Logistic Regression classification.
- Imbalanced classification.
- Precision, recall and F1-score.
- Precision-Recall AUC and ROC-AUC.
- Confusion matrix interpretation.
- Classification threshold optimisation.
- Model evaluation using separate validation and test datasets.
- Deploying a machine learning model using Streamlit.

## 11. Conclusion

Fraud Watch demonstrates an end-to-end machine learning workflow, from data preparation and model development to evaluation and interactive deployment.

The project highlights an important real-world challenge in fraud detection: maximising fraud detection while keeping false alerts manageable.

The final balanced model achieves a test F1-score of **0.6122** and improves precision to **56.80%**, while reducing false positives substantially compared with the original model.

The Streamlit dashboard makes these results accessible and demonstrates how classification threshold decisions affect fraud detection outcomes.

---

**Project:** Fraud Watch – Debit Card Fraud Detection System  
**Model:** Logistic Regression  
**Evaluation Strategy:** Validation-based F1 threshold selection followed by independent test evaluation  
**Dashboard:** Streamlit

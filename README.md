# Credit Card Fraud Detection Using Machine Learning

A reproducible machine-learning project for identifying potentially fraudulent credit-card transactions.

## Project scope

This project follows the work described in the resume:
- Data preprocessing and exploratory data analysis (EDA)
- Feature engineering using transaction time and amount
- Classification with Logistic Regression, Decision Tree, and Random Forest
- Evaluation using precision, recall, F1-score, and confusion matrix
- Handling class imbalance with class weights

## Dataset

Use the public **Credit Card Fraud Detection** dataset commonly hosted on Kaggle:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Download `creditcard.csv` and place it in the `data/` folder:

```text
Credit_Card_Fraud_Detection/
├── data/
│   └── creditcard.csv
```

The dataset should contain a `Class` target column (0 = legitimate, 1 = fraud), plus transaction features. The standard dataset has `Time`, `Amount`, and anonymized features `V1` through `V28`.

## Setup

Python 3.10 or later is recommended.

```bash
python -m venv .venv
```

Windows:
```bash
.venv\Scripts\activate
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run

From the project root:

```bash
python src/train.py
```

The script creates:
- `reports/class_distribution.png`
- `reports/confusion_matrix_logistic_regression.png`
- `reports/confusion_matrix_decision_tree.png`
- `reports/confusion_matrix_random_forest.png`
- `reports/model_metrics.csv`
- `reports/model_comparison.png`
- `reports/model_summary.txt`

## Methodology

1. Load and validate the CSV dataset.
2. Inspect missing values, duplicates, target distribution, and summary statistics.
3. Split features and target using a stratified train/test split.
4. Scale `Amount` and `Time` using training data only.
5. Train Logistic Regression, Decision Tree, and Random Forest classifiers.
6. Use `class_weight="balanced"` where supported to reduce the effect of class imbalance.
7. Compare models using precision, recall, F1-score, and confusion matrix.

## Important evaluation note

Fraud datasets are highly imbalanced. Accuracy alone can be misleading. Review fraud-class precision, recall, F1-score, and the confusion matrix. The test set is kept separate from training.

## Repository checklist

Before publishing:
- Add the dataset source and licence details.
- Run the project and inspect the generated metrics.
- Do not claim a model score until it is produced by your own run.
- Add screenshots of your actual outputs to the README if desired.

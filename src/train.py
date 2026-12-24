
from pathlib import Path
import warnings
import joblib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    ConfusionMatrixDisplay,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore", category=UserWarning)

# Project paths
ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "creditcard.csv"
REPORTS = ROOT / "reports"
MODELS_DIR = ROOT / "models"

REPORTS.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)


# 1. Load dataset
def load_data(path: Path) -> pd.DataFrame:

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {path}"
        )

    df = pd.read_csv(path)

    if "Class" not in df.columns:
        raise ValueError("Class column not found.")

    if not set(df["Class"].dropna().unique()).issubset({0, 1}):
        raise ValueError("Invalid target values.")

    if df.empty:
        raise ValueError("Dataset is empty.")

    return df


# 2. Exploratory Data Analysis
def exploratory_analysis(df):

    print("\n--- Dataset Information ---")
    print("Dataset Shape:", df.shape)

    print("\n--- Missing Values ---")
    print(df.isnull().sum().head(15))

    print("\n--- Duplicate Rows ---")
    print(df.duplicated().sum())

    print("\n--- Class Distribution ---")
    print(df["Class"].value_counts())

    # Class distribution graph
    plt.figure(figsize=(6, 4))

    sns.countplot(data=df, x="Class")

    plt.title("Credit Card Transaction Distribution")
    plt.xlabel("Class (0 = Legitimate, 1 = Fraud)")
    plt.ylabel("Number of Transactions")

    plt.tight_layout()

    plt.savefig(
        REPORTS / "class_distribution.png",
        dpi=160
    )

    plt.close()

    # Amount distribution graph
    plt.figure(figsize=(7, 4))

    sns.histplot(
        data=df,
        x="Amount",
        hue="Class",
        bins=50,
        log_scale=(False, True),
        element="step",
        stat="density",
        common_norm=False
    )

    plt.title("Transaction Amount Distribution")
    plt.tight_layout()

    plt.savefig(
        REPORTS / "amount_distribution.png",
        dpi=160
    )

    plt.close()


# 3. Data Preprocessing and Feature Engineering
def feature_engineering(df):

    cleaned = df.drop_duplicates().copy()

    y = cleaned["Class"].astype(int)

    X = cleaned.drop(columns=["Class"])

    numeric_features = X.select_dtypes(
        include=[np.number]
    ).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())
                ]),
                numeric_features
            )
        ],
        remainder="drop"
    )

    return X, y, preprocessor


# 4. Model Evaluation
def evaluate_model(name, model, X_test, y_test):

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    cm = confusion_matrix(y_test, predictions)

    # Confusion Matrix
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Legitimate", "Fraud"]
    )

    fig, ax = plt.subplots(figsize=(5, 4))

    display.plot(
        ax=ax,
        values_format="d",
        colorbar=False
    )

    ax.set_title(f"{name} - Confusion Matrix")

    fig.tight_layout()

    safe_name = name.lower().replace(" ", "_")

    fig.savefig(
        REPORTS / f"confusion_matrix_{safe_name}.png",
        dpi=160
    )

    plt.close(fig)

    print(f"\n--- {name} ---")

    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Legitimate", "Fraud"],
            zero_division=0
        )
    )

    print("Confusion Matrix:\n", cm)

    return {
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        "True Negatives": int(cm[0, 0]),
        "False Positives": int(cm[0, 1]),
        "False Negatives": int(cm[1, 0]),
        "True Positives": int(cm[1, 1])
    }


# 5. Main Function
def main():

    # Load dataset
    df = load_data(DATA_PATH)

    # Perform EDA
    exploratory_analysis(df)

    # Preprocessing
    X, y, preprocessor = feature_engineering(df)

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Machine Learning Models
    models = {

        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            solver="liblinear",
            random_state=42
        ),

        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            random_state=42,
            max_depth=12,
            min_samples_leaf=2
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
            min_samples_leaf=2
        )
    }

    results = []

    trained_pipelines = {}

    # Train and evaluate models
    for name, classifier in models.items():

        pipeline = Pipeline([
            ("preprocessing", preprocessor),
            ("classifier", classifier)
        ])

        print(f"\nTraining {name}...")

        pipeline.fit(X_train, y_train)

        trained_pipelines[name] = pipeline

        results.append(
            evaluate_model(
                name,
                pipeline,
                X_test,
                y_test
            )
        )

    # Model comparison
    metrics = pd.DataFrame(results)

    metrics = metrics.sort_values(
        "F1-score",
        ascending=False
    )

    metrics.to_csv(
        REPORTS / "model_metrics.csv",
        index=False
    )

    # Save best model
    best_model_name = metrics.iloc[0]["Model"]

    best_model = trained_pipelines[best_model_name]

    joblib.dump(
        best_model,
        MODELS_DIR / "best_model.joblib"
    )

    print("\n--- Best Model ---")
    print(best_model_name)

    print("\nBest model saved successfully!")
    print(MODELS_DIR / "best_model.joblib")

    # Model comparison graph
    plot_data = metrics.melt(
        id_vars="Model",
        value_vars=["Precision", "Recall", "F1-score"],
        var_name="Metric",
        value_name="Score"
    )

    plt.figure(figsize=(9, 5))

    sns.barplot(
        data=plot_data,
        x="Model",
        y="Score",
        hue="Metric"
    )

    plt.ylim(0, 1)

    plt.title("Machine Learning Model Comparison")

    plt.xticks(rotation=10)

    plt.tight_layout()

    plt.savefig(
        REPORTS / "model_comparison.png",
        dpi=160
    )

    plt.close()

    # Save evaluation summary
    best = metrics.iloc[0]

    summary = (
        "Model Evaluation Summary\n"
        "========================\n"
        f"Best Model: {best['Model']}\n"
        f"Accuracy: {best['Accuracy']:.4f}\n"
        f"Precision: {best['Precision']:.4f}\n"
        f"Recall: {best['Recall']:.4f}\n"
        f"F1-score: {best['F1-score']:.4f}\n\n"
        "Model saved in models/best_model.joblib\n"
        "See model_metrics.csv for full results.\n"
    )

    (REPORTS / "model_summary.txt").write_text(
        summary,
        encoding="utf-8"
    )

    print("\n--- Model Comparison ---")

    print(metrics.to_string(index=False))

    print("\nReports saved in:", REPORTS)


if __name__ == "__main__":
    main()

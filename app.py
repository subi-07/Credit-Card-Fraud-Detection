
from pathlib import Path
import streamlit as st
import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

@st.cache_resource
def load_model():
    return joblib.load(ROOT / "models" / "best_model.joblib")

@st.cache_data
def load_data():
    return pd.read_csv(ROOT / "data" / "creditcard.csv")

@st.cache_data
def load_metrics():
    return pd.read_csv(ROOT / "reports" / "model_metrics.csv")


st.title("💳 Credit Card Fraud Detection")
st.caption("Machine Learning Based Fraud Detection System")

try:
    model = load_model()
    df = load_data()
    metrics = load_metrics()

    st.success("Random Forest Model Loaded Successfully")

    st.header("Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Transactions", f"{len(df):,}")
    col2.metric("Legitimate Transactions", f"{(df.Class == 0).sum():,}")
    col3.metric("Fraud Transactions", f"{(df.Class == 1).sum():,}")

    st.divider()

    st.header("Model Performance")

    st.dataframe(
        metrics,
        use_container_width=True,
        hide_index=True
    )

    st.bar_chart(
        metrics.set_index("Model")[["Precision", "Recall", "F1-score"]]
    )

    st.divider()

    st.header("Fraud Prediction")

    row = st.number_input(
        "Enter Transaction Row Number",
        min_value=0,
        max_value=len(df) - 1,
        value=0,
        step=1
    )

    transaction = df.iloc[int(row)].drop("Class")

    with st.expander("View Transaction Details"):
        st.dataframe(transaction.to_frame("Value"))

    if st.button("Check Transaction", type="primary"):

        input_data = transaction.to_frame().T

        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]

        if prediction == 1:
            st.error("FRAUD TRANSACTION DETECTED")
        else:
            st.success("LEGITIMATE TRANSACTION")

        st.metric(
            "Fraud Probability",
            f"{probability * 100:.2f}%"
        )

        actual = int(df.iloc[int(row)]["Class"])

        st.info(
            "Actual Dataset Label: "
            + ("Fraud" if actual == 1 else "Legitimate")
        )

    st.caption(
        "Academic demonstration only. "
        "Not intended for real banking decisions."
    )

except Exception as e:
    st.error(f"Unable to load project files: {e}")

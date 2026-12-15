
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Smart Investment Risk Analyzer",
    page_icon="📈",
    layout="wide"
)

@st.cache_resource
def load_models():
    return joblib.load("smart_investment_models.pkl")

@st.cache_data
def load_data():
    return pd.read_csv("stock_data_small.csv")

bundle = load_models()
df = load_data()

st.title("📈 Smart Investment Risk Analyzer")
st.subheader("Machine Learning Based Stock Risk Classification")

st.divider()

ticker_list = sorted(df["Ticker"].dropna().unique())

selected_ticker = st.selectbox("Select a Stock", ticker_list)

model_choice = st.selectbox(
    "Select Machine Learning Model",
    ["Logistic Regression", "Decision Tree"]
)

stock = df[df["Ticker"] == selected_ticker].iloc[0]

features = bundle["feature_names"]

input_data = pd.DataFrame(
    [[stock[col] for col in features]],
    columns=features
)

if st.button("Analyze Investment Risk"):

    if model_choice == "Logistic Regression":
        model = bundle["logistic_model"]
    else:
        model = bundle["decision_tree_model"]

    prediction = model.predict(input_data)[0]

    st.subheader("Risk Analysis Result")

    if prediction == "Low":
        st.success("Low Risk")
    elif prediction == "Medium":
        st.warning("Medium Risk")
    else:
        st.error("High Risk")

    col1, col2, col3 = st.columns(3)

    col1.metric("Closing Price", f"${stock['Close']:.2f}")
    col2.metric("Volume", f"{stock['Volume']:,.0f}")
    col3.metric("Volatility", f"{stock['Volatility']:.4f}")

    st.caption(f"Stock: {selected_ticker}")

st.divider()
st.caption("Educational Project – Not Financial Advice.")

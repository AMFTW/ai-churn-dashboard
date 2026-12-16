import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st

st.set_page_config(page_title="Churn Prediction", layout="centered")


@st.cache_resource
def load():
    model = joblib.load("model/model.joblib")
    columns = joblib.load("model/columns.joblib")
    return model, columns, shap.TreeExplainer(model)


model, columns, explainer = load()

st.title("Customer Churn Prediction Dashboard")
st.write("Enter a customer's details to estimate their churn risk and see what drives it.")

# Input ranges match the training data, so the model never sees values it hasn't learned from.
col1, col2 = st.columns(2)
with col1:
    age = st.slider("Age", 18, 65, 35)
    tenure = st.slider("Tenure (months)", 1, 60, 24)
    usage = st.slider("Usage frequency (per month)", 1, 30, 15)
    support_calls = st.slider("Support calls", 0, 10, 2)
with col2:
    payment_delay = st.slider("Payment delay (days)", 0, 30, 5)
    last_interaction = st.slider("Days since last interaction", 1, 30, 10)
    total_spend = st.number_input("Total spend ($)", 100.0, 1000.0, 600.0, step=10.0)
    gender = st.selectbox("Gender", ["Female", "Male"])
subscription = st.selectbox("Subscription type", ["Basic", "Standard", "Premium"])
contract = st.selectbox("Contract length", ["Monthly", "Quarterly", "Annual"], index=2)

if st.button("Predict", type="primary"):
    row = pd.DataFrame([{
        "Age": age,
        "Gender": gender,
        "Tenure": tenure,
        "Usage Frequency": usage,
        "Support Calls": support_calls,
        "Payment Delay": payment_delay,
        "Subscription Type": subscription,
        "Contract Length": contract,
        "Total Spend": total_spend,
        "Last Interaction": last_interaction,
    }])
    X = pd.get_dummies(row).reindex(columns=columns, fill_value=0).astype(float)

    risk = model.predict_proba(X)[0, 1]
    if risk >= 0.5:
        st.error(f"Likely to churn - risk {risk:.0%}")
    else:
        st.success(f"Likely to stay - churn risk {risk:.0%}")

    st.subheader("Why this prediction?")
    st.caption("Bars to the right push towards churn, bars to the left towards staying.")
    sv = explainer(X)
    fig = plt.figure()
    shap.plots.waterfall(sv[0, :, 1], max_display=8, show=False)
    st.pyplot(fig)

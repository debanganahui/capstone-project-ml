import streamlit as st
import joblib
import numpy as np

# Load trained model
model = joblib.load('loan_model.pkl')

st.set_page_config(page_title="Loan Eligibility Prediction", page_icon="🏦")
st.title("🏦 Loan Eligibility Prediction")
st.write("Enter applicant details below to check loan approval status.")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    married = st.selectbox("Married", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
    education = st.selectbox("Education", ["Graduate", "Not Graduate"])
    self_employed = st.selectbox("Self Employed", ["No", "Yes"])
    property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

with col2:
    applicant_income = st.number_input("Applicant Monthly Income", min_value=0, value=5000)
    coapplicant_income = st.number_input("Co-applicant Monthly Income", min_value=0, value=0)
    loan_amount = st.number_input("Loan Amount (in thousands)", min_value=1, value=120)
    loan_term = st.selectbox("Loan Amount Term (in months)", [360, 180, 240, 120, 84, 60, 36, 12])
    credit_history = st.selectbox("Credit History", ["Good (1.0 - Cleared past debts)", "Bad (0.0 - Unpaid/Defaults)"])

if st.button("Predict Loan Eligibility", type="primary"):
    # Encode inputs exactly like the training dataset
    gender_val = 1 if gender == "Male" else 0
    married_val = 1 if married == "Yes" else 0
    dep_val = 3 if dependents == "3+" else int(dependents)
    edu_val = 1 if education == "Graduate" else 0
    emp_val = 1 if self_employed == "Yes" else 0
    prop_val = {"Rural": 0, "Semiurban": 1, "Urban": 2}[property_area]
    cred_val = 1.0 if "1.0" in credit_history else 0.0

    features = np.array([[
        gender_val, married_val, dep_val, edu_val, emp_val,
        applicant_income, coapplicant_income, loan_amount, loan_term,
        cred_val, prop_val
    ]])

    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0][1] * 100

    if prediction == 1:
        st.success(f"✅ Congratulations! You are **ELIGIBLE** for the loan. (Approval Confidence: {probability:.1f}%)")
    else:
        st.error(f"❌ Sorry, you are **NOT ELIGIBLE** for the loan based on the provided details. (Approval Confidence: {probability:.1f}%)")

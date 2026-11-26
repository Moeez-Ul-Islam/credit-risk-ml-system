"""Credit Risk demo (Streamlit) — same XGBoost model as the FastAPI app.

Streamlit Community Cloud version: runs on CPU, so there is no GPU quota
to run out of (unlike the free Hugging Face ZeroGPU Space).
"""
import pickle

import pandas as pd
import streamlit as st

with open("credit_risk_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("best_threshold.pkl", "rb") as f:
    threshold = pickle.load(f)

FEATURES = ['person_age', 'person_income', 'person_emp_length', 'loan_amnt',
            'loan_int_rate', 'loan_percent_income', 'cb_person_cred_hist_length',
            'person_home_ownership_OTHER', 'person_home_ownership_OWN',
            'person_home_ownership_RENT', 'loan_intent_EDUCATION',
            'loan_intent_HOMEIMPROVEMENT', 'loan_intent_MEDICAL',
            'loan_intent_PERSONAL', 'loan_intent_VENTURE', 'loan_grade_B',
            'loan_grade_C', 'loan_grade_D', 'loan_grade_E', 'loan_grade_F',
            'loan_grade_G', 'cb_person_default_on_file_Y']


def predict(person_age, person_income, person_home_ownership, person_emp_length,
            loan_intent, loan_grade, loan_amnt, loan_int_rate,
            loan_percent_income, cb_person_default_on_file,
            cb_person_cred_hist_length):
    row = pd.DataFrame([{
        "person_age": person_age,
        "person_income": person_income,
        "person_home_ownership": person_home_ownership,
        "person_emp_length": person_emp_length,
        "loan_intent": loan_intent,
        "loan_grade": loan_grade,
        "loan_amnt": loan_amnt,
        "loan_int_rate": loan_int_rate,
        "loan_percent_income": loan_percent_income,
        "cb_person_default_on_file": cb_person_default_on_file,
        "cb_person_cred_hist_length": cb_person_cred_hist_length,
    }])
    row["person_emp_length"] = row["person_emp_length"].fillna(4.0)
    row["loan_int_rate"] = row["loan_int_rate"].fillna(10.99)
    row = pd.get_dummies(row, columns=["person_home_ownership", "loan_intent",
                                       "loan_grade", "cb_person_default_on_file"],
                         drop_first=True)
    row = row.reindex(columns=FEATURES, fill_value=0)
    probability = float(model.predict_proba(row)[0, 1])
    prediction = int(probability >= threshold)
    return probability, "High Risk" if prediction == 1 else "Low Risk"


if __name__ == "__main__":
    st.title("Credit Risk Prediction")
    st.write("XGBoost model (ROC-AUC 0.949, F1 0.824) trained on 32,581 loans. "
             "Enter the loan details to see the default probability.")

    person_age = st.number_input("Age", value=22)
    person_income = st.number_input("Annual Income", value=59000)
    person_home_ownership = st.selectbox(
        "Home Ownership", ["RENT", "OWN", "MORTGAGE", "OTHER"])
    person_emp_length = st.number_input("Employment Length (years)", value=3)
    loan_intent = st.selectbox(
        "Loan Intent", ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE",
                        "HOMEIMPROVEMENT", "DEBT CONSOLIDATION"])
    loan_grade = st.selectbox("Loan Grade", ["A", "B", "C", "D", "E", "F", "G"],
                              index=3)
    loan_amnt = st.number_input("Loan Amount", value=35000)
    loan_int_rate = st.number_input("Interest Rate (%)", value=16.02)
    loan_percent_income = st.number_input("Loan Percent of Income", value=0.59)
    cb_person_default_on_file = st.selectbox("Default on File Before",
                                             ["Y", "N"])
    cb_person_cred_hist_length = st.number_input(
        "Credit History Length (years)", value=3)

    if st.button("Predict"):
        probability, result = predict(
            person_age, person_income, person_home_ownership,
            person_emp_length, loan_intent, loan_grade, loan_amnt,
            loan_int_rate, loan_percent_income, cb_person_default_on_file,
            cb_person_cred_hist_length)
        st.metric("Default Probability", f"{probability:.4f}")
        if result == "High Risk":
            st.error(result)
        else:
            st.success(result)

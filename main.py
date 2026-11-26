from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import pickle

app = FastAPI()

with open('credit_risk_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('best_threshold.pkl', 'rb') as f:
    threshold = pickle.load(f)

FEATURES = ['person_age', 'person_income', 'person_emp_length', 'loan_amnt',
            'loan_int_rate', 'loan_percent_income', 'cb_person_cred_hist_length',
            'person_home_ownership_OTHER', 'person_home_ownership_OWN',
            'person_home_ownership_RENT', 'loan_intent_EDUCATION',
            'loan_intent_HOMEIMPROVEMENT', 'loan_intent_MEDICAL',
            'loan_intent_PERSONAL', 'loan_intent_VENTURE', 'loan_grade_B',
            'loan_grade_C', 'loan_grade_D', 'loan_grade_E', 'loan_grade_F',
            'loan_grade_G', 'cb_person_default_on_file_Y']


class LoanApplication(BaseModel):
    person_age: int
    person_income: float
    person_home_ownership: str
    person_emp_length: float
    loan_intent: str
    loan_grade: str
    loan_amnt: float
    loan_int_rate: float
    loan_percent_income: float
    cb_person_default_on_file: str
    cb_person_cred_hist_length: int


@app.post('/predict')
def predict(data: LoanApplication):
    input_df = pd.DataFrame([data.model_dump()])
    input_df['person_emp_length'] = input_df['person_emp_length'].fillna(4.0)
    input_df['loan_int_rate'] = input_df['loan_int_rate'].fillna(10.99)
    input_df = pd.get_dummies(input_df, columns=['person_home_ownership', 'loan_intent', 'loan_grade', 'cb_person_default_on_file'], drop_first=True)
    input_df = input_df.reindex(columns=FEATURES, fill_value=0)
    probability = float(model.predict_proba(input_df)[0, 1])
    prediction = int(probability >= threshold)
    return {
        'default_probability': probability,
        'default_prediction': prediction,
        'threshold': threshold,
        'Result': 'High Risk' if prediction == 1 else 'Low Risk'
    }

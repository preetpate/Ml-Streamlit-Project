import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Customer Churn Prediction API")

model = joblib.load("churn_model.pkl")


class Customer(BaseModel):
    tenure: int
    monthly_charges: float
    total_charges: float
    contract: str
    internet_service: str
    tech_support: str
    payment_method: str
    paperless_billing: str
    support_calls: int


@app.get("/")
def home():
    return {"message": "Customer Churn Prediction API is running"}


@app.post("/predict")
def predict(customer: Customer):
    data = pd.DataFrame([customer.model_dump()])

    prediction = int(model.predict(data)[0])
    probability = model.predict_proba(data)[0][1]

    return {
        "churn_prediction": prediction,
        "churn_status": "Likely to Churn" if prediction == 1 else "Likely to Stay",
        "churn_probability": round(float(probability), 4)
    }

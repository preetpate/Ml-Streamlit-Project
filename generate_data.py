import pandas as pd
import numpy as np

np.random.seed(42)
n = 5000

df = pd.DataFrame({
    "tenure": np.random.randint(1, 73, n),
    "monthly_charges": np.random.uniform(20, 120, n).round(2),
    "total_charges": np.random.uniform(100, 8000, n).round(2),
    "contract": np.random.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.20]),
    "internet_service": np.random.choice(["DSL", "Fiber optic", "No"], n),
    "tech_support": np.random.choice(["Yes", "No"], n),
    "payment_method": np.random.choice(["Electronic check", "Credit card", "Bank transfer", "Mailed check"], n),
    "paperless_billing": np.random.choice(["Yes", "No"], n),
    "support_calls": np.random.randint(0, 10, n)
})

risk = (
    (df["tenure"] < 12) * 1.2 +
    (df["monthly_charges"] > 80) * 0.7 +
    (df["contract"] == "Month-to-month") * 1.5 +
    (df["tech_support"] == "No") * 0.5 +
    (df["support_calls"] >= 5) * 1.0 +
    (df["payment_method"] == "Electronic check") * 0.4
)

probability = 1 / (1 + np.exp(-(risk - 2.5)))
df["churn"] = (np.random.random(n) < probability).astype(int)

df.to_csv("customer_churn.csv", index=False)

print("Dataset generated successfully!")
print(df.head())
print("\nChurn distribution:")
print(df["churn"].value_counts())

import pandas as pd
import joblib

model = joblib.load("house_price_model.pkl")

df = pd.read_csv("housing.csv")
df.drop(["id", "date"], axis=1, inplace=True)

X = df.drop("price", axis=1)
y = df["price"]

sample_house = X.iloc[[0]]
actual_price = y.iloc[0]

prediction = model.predict(sample_house)

print(f"Actual Price    : ${actual_price:,.2f}")
print(f"Predicted Price : ${prediction[0]:,.2f}")
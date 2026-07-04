import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Load dataset
print("Loading dataset...")
df = pd.read_csv("housing.csv")

# Dataset information
print("Dataset Shape:", df.shape)

# Remove unnecessary columns
df.drop(["id", "date"], axis=1, inplace=True)

# Features and Target
X = df.drop("price", axis=1)
y = df["price"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training model...")

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n===== MODEL RESULTS =====")
print("MAE :", mae)
print("MSE :", mse)
print("R2 Score :", r2)

# Feature Coefficients
coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
})

print("\n===== FEATURE COEFFICIENTS =====")
print(coefficients.sort_values(
    by="Coefficient",
    ascending=False
))

# Graph
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted House Prices")

# Save graph
plt.savefig("actual_vs_predicted.png")
plt.close()

print("\nGraph saved as actual_vs_predicted.png")

# Save model
joblib.dump(model, "house_price_model.pkl")

print("Model saved as house_price_model.pkl")
print("\nProject completed successfully!")
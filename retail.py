import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Load dataset
data = pd.read_csv("sales.csv")

print("\nDataset:")
print(data)

# Convert month names to numbers
data["Month_Number"] = range(1, 13)

# Features and target
X = data[["Month_Number"]]
y = data["Sales"]

# Create and train model
model = LinearRegression()

model.fit(X, y)

# Predict values
predictions = model.predict(X)

# Plot graph
plt.figure(figsize=(8,5))

plt.plot(
    data["Month"],
    data["Sales"],
    marker="o",
    linewidth=2,
    label="Actual Sales"
)

plt.plot(
    data["Month"],
    predictions,
    marker="o",
    linewidth=2,
    label="Predicted Sales"
)

plt.xlabel("Month")
plt.ylabel("Sales")
plt.title("Retail Sales Analysis and Prediction")

plt.legend()

plt.show()

# Predict next month
next_month = model.predict([[13]])

print("\nPredicted Sales for Next Month:")

print("₹", round(next_month[0],2))
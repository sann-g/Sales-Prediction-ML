import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# Load dataset
df = pd.read_csv("Advertising.csv")

# Show first 5 rows
print(df.head())

# Dataset info
print(df.info())

# Statistics
print(df.describe())

# Check null values
print(df.isnull().sum())
# Visualize relationships
sns.pairplot(df)

# plt.show()
plt.figure(figsize=(8,6))

sns.heatmap(df.corr(numeric_only=True), annot=True)

# plt.show()
# Remove unnecessary column if present
if 'Unnamed: 0' in df.columns:
    df = df.drop('Unnamed: 0', axis=1)

# Features
X = df.drop("Sales", axis=1)

# Target
y = df["Sales"]
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
error = mean_absolute_error(y_test, y_pred)

print("Mean Absolute Error:", error)
sample = [[230.1, 37.8, 69.2]]

prediction = model.predict(sample)

print("Predicted Sales:", prediction[0])
print("Model Coefficients:", model.coef_)

print("Model Intercept:", model.intercept_)
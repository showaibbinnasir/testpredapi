import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import joblib

rng = np.random.RandomState(42)
n = 200
sq_ft = rng.normal(1500, 350, n).clip(300)
bedrooms = rng.randint(1, 6, n)
age = rng.randint(0, 60, n)

price = 50 * sq_ft + 10000 * bedrooms - 300 * age + rng.normal(0, 20000, n)

df = pd.DataFrame({
    "sq_ft": sq_ft,
    "bedrooms": bedrooms,
    "age": age,
    "price": price
})

X = df[["sq_ft", "bedrooms", "age"]]
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)

pred = model.predict(X_test)
mse = mean_squared_error(y_test, pred)
print(f"Test MSE: {mse:.2f}")
joblib.dump(model, "model.joblib")
joblib.dump(["sq_ft", "bedrooms", "age"], "model_columns.joblib")
print("Saved model.joblib and model_columns.joblib")

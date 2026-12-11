import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Load dataset
df = pd.read_csv("dataset/Bengaluru_House_Data.csv")

print("Original Dataset:", df.shape)

# Select important columns
df = df[["location", "size", "total_sqft", "bath", "price"]]

# Remove missing values
df = df.dropna()

# Extract BHK
df["BHK"] = df["size"].apply(
    lambda x: int(x.split(" ")[0])
)

# Convert total_sqft into numeric
def convert_sqft(x):
    try:
        values = x.split("-")

        if len(values) == 2:
            return (float(values[0]) + float(values[1])) / 2

        return float(x)

    except:
        return None

df["total_sqft"] = df["total_sqft"].apply(convert_sqft)

df = df.dropna()

# Rename columns
df = df.rename(columns={
    "total_sqft": "Area"
})

# Remove unrealistic values
df = df[
    (df["Area"] > 300) &
    (df["Area"] < 10000) &
    (df["BHK"] <= 10) &
    (df["bath"] <= 10) &
    (df["price"] > 0)
]

# Keep locations having at least 10 records
location_count = df["location"].value_counts()

valid_locations = location_count[
    location_count >= 10
].index

df["location"] = df["location"].apply(
    lambda x: x if x in valid_locations else "Other"
)

print("Cleaned Dataset:", df.shape)

# Features and target
X = df[["location", "Area", "bath", "BHK"]]
y = df["price"]

# Preprocessing
preprocessor = ColumnTransformer([
    ("location", OneHotEncoder(handle_unknown="ignore"),
     ["location"])
], remainder="passthrough")

# Machine Learning model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ))
])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Train
print("Training model...")

model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("MAE:", mae)
print("R2 Score:", r2)

# Save model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/house_price_model.pkl")

print("Model saved successfully!")
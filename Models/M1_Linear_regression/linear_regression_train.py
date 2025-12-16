# ==========================================
# Spotify Analysis - Linear Regression (Train)
# File: Models/M1_Linear_regression/linear_regression_train.py
# ==========================================

import os
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import joblib

# ------------------------------------------
# Get base project directory
# ------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ------------------------------------------
# Paths
# ------------------------------------------
DATA_PATH = os.path.join(BASE_DIR, "Spotify.CSV", "spotify_train.xlsx")
MODEL_DIR = os.path.join(BASE_DIR, "Models", "M1_Linear_regression")
MODEL_PATH = os.path.join(MODEL_DIR, "linear_regression_model.pkl")

# ------------------------------------------
# Load Training Dataset
# ------------------------------------------
print("Loading training dataset...")
df = pd.read_excel(DATA_PATH)

print("Dataset Shape:", df.shape)

# ------------------------------------------
# Select Features and Target
# ------------------------------------------
FEATURES = [
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo"
]

TARGET = "popularity"

X = df[FEATURES]
y = df[TARGET]

print("Features shape:", X.shape)
print("Target shape:", y.shape)

# ------------------------------------------
# Train Linear Regression Model
# ------------------------------------------
print("\nTraining Linear Regression model...")
model = LinearRegression()
model.fit(X, y)

print("Model training completed!")

# ------------------------------------------
# Save the trained model
# ------------------------------------------
joblib.dump(model, MODEL_PATH)
print("\nModel saved successfully at:")
print(MODEL_PATH)

# ------------------------------------------
# Display Coefficients
# ------------------------------------------
coefficients = pd.DataFrame({
    "Feature": FEATURES,
    "Coefficient": model.coef_
})

print("\nModel Coefficients:")
print(coefficients)

print("\nTraining completed successfully!")

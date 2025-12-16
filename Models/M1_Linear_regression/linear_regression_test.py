# ==========================================
# Spotify Analysis - Linear Regression (Test)
# File: Models/M1_Linear_regression/linear_regression_test.py
# ==========================================

import os
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# ------------------------------------------
# Get base project directory
# ------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ------------------------------------------
# Paths
# ------------------------------------------
TEST_DATA_PATH = os.path.join(BASE_DIR, "Spotify.CSV", "spotify_test.xlsx")
MODEL_DIR = os.path.join(BASE_DIR, "Models", "M1_Linear_regression")
MODEL_PATH = os.path.join(MODEL_DIR, "linear_regression_model.pkl")
RESULTS_PATH = os.path.join(MODEL_DIR, "linear_regression_results.csv")

# ------------------------------------------
# Load Test Dataset
# ------------------------------------------
print("Loading test dataset...")
df_test = pd.read_excel(TEST_DATA_PATH)
print("Test Dataset Shape:", df_test.shape)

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

X_test = df_test[FEATURES]
y_test = df_test[TARGET]

# ------------------------------------------
# Load Trained Model
# ------------------------------------------
print("\nLoading trained model...")
model = joblib.load(MODEL_PATH)
print("Model loaded successfully!")

# ------------------------------------------
# Make Predictions
# ------------------------------------------
print("\nMaking predictions...")
y_pred = model.predict(X_test)

# ------------------------------------------
# Evaluate Model Performance
# ------------------------------------------
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

# ------------------------------------------
# Save Results to CSV
# ------------------------------------------
results_df = pd.DataFrame({
    "Metric": ["MAE", "MSE", "RMSE", "R2_Score"],
    "Value": [mae, mse, rmse, r2]
})

results_df.to_csv(RESULTS_PATH, index=False)

print("\nModel Evaluation Results:")
print(results_df)

print("\nResults saved automatically at:")
print(RESULTS_PATH)

print("\nTesting completed successfully!")

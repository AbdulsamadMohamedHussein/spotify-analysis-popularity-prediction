# ==========================================
# Spotify Analysis - XGBoost (Train)
# File: Models/M6_XGBoost/xgboost_train.py
# ==========================================

import os
import pandas as pd
import joblib
from xgboost import XGBRegressor

# ------------------------------------------
# Get base project directory
# ------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ------------------------------------------
# Paths
# ------------------------------------------
DATA_PATH = os.path.join(BASE_DIR, "Spotify.CSV", "spotify_train.xlsx")
MODEL_DIR = os.path.join(BASE_DIR, "Models", "M6_XGBoost")
MODEL_PATH = os.path.join(MODEL_DIR, "xgboost_model.pkl")

os.makedirs(MODEL_DIR, exist_ok=True)

# ------------------------------------------
# Load Training Dataset
# ------------------------------------------
print("Loading training dataset...")
df = pd.read_excel(DATA_PATH)
print("Dataset Shape:", df.shape)

# ------------------------------------------
# Features and Target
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

# ------------------------------------------
# Train XGBoost Regressor
# ------------------------------------------
print("\nTraining XGBoost Regressor...")
model = XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.9,
    colsample_bytree=0.9,
    random_state=42,
    objective="reg:squarederror"
)

model.fit(X, y)

print("Model training completed!")

# ------------------------------------------
# Save Model
# ------------------------------------------
joblib.dump(model, MODEL_PATH)
print("\nModel saved at:")
print(MODEL_PATH)

print("\nTraining completed successfully!")

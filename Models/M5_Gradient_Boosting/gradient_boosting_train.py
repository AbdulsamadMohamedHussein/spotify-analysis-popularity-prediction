# ==========================================
# Spotify Analysis - Gradient Boosting (Train)
# File: Models/M5_Gradient_Boosting/gradient_boosting_train.py
# ==========================================

import os
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
import joblib

# ------------------------------------------
# Get base project directory
# ------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ------------------------------------------
# Paths
# ------------------------------------------
DATA_PATH = os.path.join(BASE_DIR, "Spotify.CSV", "spotify_train.xlsx")
MODEL_DIR = os.path.join(BASE_DIR, "Models", "M5_Gradient_Boosting")
MODEL_PATH = os.path.join(MODEL_DIR, "gradient_boosting_model.pkl")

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
# Train Gradient Boosting Model
# ------------------------------------------
print("\nTraining Gradient Boosting Regressor...")
model = GradientBoostingRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=3,
    random_state=42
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

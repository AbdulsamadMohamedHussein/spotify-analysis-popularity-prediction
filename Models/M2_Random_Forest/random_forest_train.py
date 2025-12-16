# ==========================================
# Spotify Analysis - Random Forest (Train)
# File: Models/M2_Random_Forest/random_forest_train.py
# ==========================================

import os
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import joblib

# ------------------------------------------
# Get base project directory
# ------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ------------------------------------------
# Paths
# ------------------------------------------
DATA_PATH = os.path.join(BASE_DIR, "Spotify.CSV", "spotify_train.xlsx")
MODEL_DIR = os.path.join(BASE_DIR, "Models", "M2_Random_Forest")
MODEL_PATH = os.path.join(MODEL_DIR, "random_forest_model.pkl")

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
# Train Random Forest Model
# ------------------------------------------
print("\nTraining Random Forest Regressor...")
model = RandomForestRegressor(
    n_estimators=200,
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

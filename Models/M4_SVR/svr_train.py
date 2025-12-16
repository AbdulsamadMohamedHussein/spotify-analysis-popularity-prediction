# ==========================================
# Spotify Analysis - SVR (Train)
# File: Models/M4_SVR/svr_train.py
# ==========================================

import os
import pandas as pd
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
import joblib

# ------------------------------------------
# Get base project directory
# ------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ------------------------------------------
# Paths
# ------------------------------------------
DATA_PATH = os.path.join(BASE_DIR, "Spotify.CSV", "spotify_train.xlsx")
MODEL_DIR = os.path.join(BASE_DIR, "Models", "M4_SVR")
MODEL_PATH = os.path.join(MODEL_DIR, "svr_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")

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
# Feature Scaling (MANDATORY for SVR)
# ------------------------------------------
print("\nScaling features...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ------------------------------------------
# Train SVR Model
# ------------------------------------------
print("\nTraining SVR model...")
model = SVR(
    kernel="rbf",
    C=100,
    epsilon=0.1
)

model.fit(X_scaled, y)

print("Model training completed!")

# ------------------------------------------
# Save Model and Scaler
# ------------------------------------------
joblib.dump(model, MODEL_PATH)
joblib.dump(scaler, SCALER_PATH)

print("\nModel and scaler saved at:")
print(MODEL_DIR)

print("\nTraining completed successfully!")

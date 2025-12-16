# ==========================================
# Spotify Analysis - Exploratory Data Analysis
# File: EDA/Eda.py
# ==========================================

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ------------------------------------------
# Create plots directory
# ------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLOTS_DIR = os.path.join(BASE_DIR, "EDA", "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

# ------------------------------------------
# Load dataset safely (NO PATH ERRORS)
# ------------------------------------------
DATA_PATH = os.path.join(BASE_DIR, "Spotify.CSV", "spotify_train.xlsx")

print("Loading dataset from:")
print(DATA_PATH)

df = pd.read_excel(DATA_PATH)

print("\nDataset Loaded Successfully!")
print("Dataset Shape:", df.shape)

# ------------------------------------------
# Basic Dataset Information
# ------------------------------------------
print("\nDataset Info:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# ------------------------------------------
# Check Missing Values
# ------------------------------------------
print("\nMissing Values:")
print(df.isnull().sum())

# ------------------------------------------
# Feature Engineering
# ------------------------------------------
df["duration_min"] = df["duration_ms"] / 60000

# ------------------------------------------
# Popularity Distribution
# ------------------------------------------
plt.figure()
sns.histplot(df["popularity"], bins=20, kde=True)
plt.title("Popularity Distribution")
plt.xlabel("Popularity")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "popularity_distribution.png"))
plt.show()

# ------------------------------------------
# Danceability vs Popularity
# ------------------------------------------
plt.figure()
sns.scatterplot(x="danceability", y="popularity", data=df)
plt.title("Danceability vs Popularity")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "danceability_vs_popularity.png"))
plt.show()

# ------------------------------------------
# Energy vs Loudness
# ------------------------------------------
plt.figure()
sns.scatterplot(x="energy", y="loudness", data=df)
plt.title("Energy vs Loudness")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "energy_vs_loudness.png"))
plt.show()

# ------------------------------------------
# Tempo Distribution
# ------------------------------------------
plt.figure()
sns.histplot(df["tempo"], bins=20, kde=True)
plt.title("Tempo Distribution")
plt.xlabel("Tempo (BPM)")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "tempo_distribution.png"))
plt.show()

# ------------------------------------------
# Valence vs Energy
# ------------------------------------------
plt.figure()
sns.scatterplot(x="valence", y="energy", data=df)
plt.title("Valence vs Energy")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "valence_vs_energy.png"))
plt.show()

# ------------------------------------------
# Correlation Heatmap
# ------------------------------------------
plt.figure(figsize=(12, 8))
corr = df.select_dtypes(include="number").corr()
sns.heatmap(corr, cmap="coolwarm", linewidths=0.5)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "correlation_heatmap.png"))
plt.show()

print("\nEDA COMPLETED SUCCESSFULLY!")
print("Plots saved in:", PLOTS_DIR)

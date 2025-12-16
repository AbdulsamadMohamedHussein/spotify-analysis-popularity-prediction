# 🎵 Spotify Analysis & Popularity Prediction

## 📌 Project Overview

This project analyzes Spotify audio features and applies multiple machine learning regression models to predict song popularity.  
The objective is to understand how musical attributes such as danceability, energy, loudness, tempo, and valence influence popularity.

The project follows a complete data science workflow:
- Exploratory Data Analysis (EDA)
- Feature engineering
- Model training and testing
- Model evaluation and comparison
- Final model selection

---

## 📂 Project Structure

PROJECT 5
│
├── README.md
│
├── EDA
│   ├── Eda.py
│   └── plots
│       ├── popularity_distribution.png
│       ├── danceability_vs_popularity.png
│       ├── energy_vs_loudness.png
│       ├── tempo_distribution.png
│       ├── valence_vs_energy.png
│       └── correlation_heatmap.png
│
├── Spotify.CSV
│   ├── spotify_train.xlsx
│   └── spotify_test.xlsx
│
├── Models
│   │
│   ├── M1_Linear_regression
│   │   ├── linear_regression_train.py
│   │   ├── linear_regression_test.py
│   │   ├── linear_regression_model.pkl
│   │   └── linear_regression_results.csv
│   │
│   ├── M2_Random_Forest
│   │   ├── random_forest_train.py
│   │   ├── random_forest_test.py
│   │   ├── random_forest_model.pkl
│   │   └── random_forest_results.csv
│   │
│   ├── M3_KNN
│   │   ├── knn_train.py
│   │   ├── knn_test.py
│   │   ├── knn_model.pkl
│   │   ├── scaler.pkl
│   │   └── knn_results.csv
│   │
│   ├── M4_SVR
│   │   ├── svr_train.py
│   │   ├── svr_test.py
│   │   ├── svr_model.pkl
│   │   ├── scaler.pkl
│   │   └── svr_results.csv
│   │
│   ├── M5_Gradient_Boosting
│   │   ├── gradient_boosting_train.py
│   │   ├── gradient_boosting_test.py
│   │   ├── gradient_boosting_model.pkl
│   │   └── gradient_boosting_results.csv
│   │
│   ├── M6_XGBoost
│   │   ├── xgboost_train.py
│   │   ├── xgboost_test.py
│   │   ├── xgboost_model.pkl
│   │   └── xgboost_results.csv
│   │
│   └── M7_Extra_Trees
│       ├── extra_trees_train.py
│       ├── extra_trees_test.py
│       ├── extra_trees_model.pkl
│       └── extra_trees_results.csv
│
└── requirements.txt   (optional)

---

## 📊 Dataset Description

- **Total records:** 50 Spotify tracks  
- **Training set:** 40 tracks  
- **Testing set:** 10 tracks  
- **Total features:** 16  

### 🎶 Features Used for Modeling
- Danceability  
- Energy  
- Loudness  
- Speechiness  
- Acousticness  
- Instrumentalness  
- Liveness  
- Valence  
- Tempo  

### 🎯 Target Variable
- **Popularity** (continuous value from 0 to 100)

The dataset is clean and contains no missing values.

---

## 🔍 Exploratory Data Analysis (EDA)

EDA was performed to understand feature distributions and relationships before model training.

### Visualizations Generated
- Popularity distribution  
- Danceability vs Popularity  
- Energy vs Loudness  
- Tempo distribution  
- Valence vs Energy  
- Correlation heatmap  

All plots are stored in the `EDA/plots` directory.

---

## 🤖 Machine Learning Models Implemented

Seven regression models were trained and evaluated:

| Model ID | Model Name |
|--------|-----------|
| M1 | Linear Regression |
| M2 | Random Forest Regressor |
| M3 | K-Nearest Neighbors (KNN) |
| M4 | Support Vector Regression (SVR) |
| M5 | Gradient Boosting Regressor |
| M6 | XGBoost Regressor |
| M7 | Extra Trees Regressor |

Each model includes:
- Separate training and testing scripts
- Saved trained model (`.pkl`)
- Automatically saved evaluation results (`.csv`)

---

## 📈 Evaluation Metrics

Since this is a **regression problem**, the following metrics were used:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

> A confusion matrix was not used because it applies only to classification problems.

---

## 🏆 Model Performance Comparison

| Model | MAE ↓ | RMSE ↓ | R² ↑ |
|------|------|-------|------|
| M1 – Linear Regression | 26.17 | 31.33 | 0.25 |
| M2 – Random Forest | 28.71 | 33.93 | 0.12 |
| M3 – KNN | 27.68 | 32.56 | 0.19 |
| M4 – SVR | **25.99** | 32.05 | 0.22 |
| M5 – Gradient Boosting | 28.90 | 34.40 | 0.10 |
| M6 – XGBoost | 27.95 | 33.29 | 0.16 |
| M7 – Extra Trees | 28.03 | 33.73 | 0.13 |

---

## ✅ Final Model Selection

### 🥇 Best Performing Model: Support Vector Regression (M4)
- Lowest MAE (best prediction accuracy)
- Handles non-linear relationships
- Suitable for small datasets

### 🥈 Strong Baseline Model: Linear Regression (M1)
- Highest R² score
- Simple and interpretable

---

## 🧠 Key Insights

- Spotify popularity is influenced by complex and non-linear factors
- Audio features alone explain limited variance
- Simpler models performed better due to small dataset size
- Complex ensemble models tended to overfit

---

## 🛠 Tools & Libraries Used

- Python  
- Pandas, NumPy  
- Matplotlib, Seaborn  
- Scikit-learn  
- XGBoost  
- Joblib  

---

## 🚀 Future Improvements

- Use a larger dataset
- Add genre and artist-level features
- Perform hyperparameter tuning
- Convert popularity into categories for classification
- Build a recommendation system or dashboard

---

## 📌 Conclusion

This project demonstrates a complete machine learning pipeline for predicting Spotify song popularity.  
Among all evaluated models, **Support Vector Regression (SVR)** achieved the best prediction accuracy, while **Linear Regression** served as a strong and interpretable baseline.

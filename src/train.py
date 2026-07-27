"""
Trains the AQI regression model.

Usage:
    python src/train.py

Reads data/aqi_data.csv (generate a demo one with data/generate_sample_data.py,
or drop in your own real dataset with the same column names).
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.features import add_time_features, add_lag_features, build_feature_matrix
from src.config import DATA_PATH, MODEL_PATH, SCALER_PATH, FEATURE_COLUMNS_PATH, MODEL_DIR


def load_and_engineer(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])

    df = add_time_features(df, "date")
    df = add_lag_features(df, group_col="city", target_col="pm2_5", lags=(1, 3, 7))

    # Drop rows where lag features are NaN (start of each city's series)
    df = df.dropna().reset_index(drop=True)
    return df


def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Run 'python data/generate_sample_data.py' first, "
            "or place your own dataset at data/aqi_data.csv"
        )

    os.makedirs(MODEL_DIR, exist_ok=True)

    print("Loading and engineering features...")
    df = load_and_engineer(DATA_PATH)

    # One-hot encode city so the model can learn city-specific baselines
    df = pd.get_dummies(df, columns=["city"], prefix="city")

    y = df["aqi"]
    X = build_feature_matrix(df)  # excludes date/city/aqi automatically

    feature_columns = list(X.columns)
    print(f"Using {len(feature_columns)} features: {feature_columns}")

    # Time-aware split: last 15% of rows (by date order) as test set
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, shuffle=False
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("\nTraining RandomForest baseline...")
    rf = RandomForestRegressor(n_estimators=300, max_depth=14, random_state=42, n_jobs=-1)
    rf.fit(X_train_scaled, y_train)
    rf_pred = rf.predict(X_test_scaled)
    print_metrics("RandomForest", y_test, rf_pred)

    print("\nTraining XGBoost...")
    xgb = XGBRegressor(
        n_estimators=400, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=42
    )
    xgb.fit(X_train_scaled, y_train)
    xgb_pred = xgb.predict(X_test_scaled)
    print_metrics("XGBoost", y_test, xgb_pred)

    # Pick the better model on RMSE
    rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))
    xgb_rmse = np.sqrt(mean_squared_error(y_test, xgb_pred))
    best_model, best_name = (xgb, "XGBoost") if xgb_rmse < rf_rmse else (rf, "RandomForest")
    print(f"\nBest model: {best_name}")

    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(feature_columns, FEATURE_COLUMNS_PATH)
    print(f"\nSaved model to {MODEL_PATH}")
    print(f"Saved scaler to {SCALER_PATH}")
    print(f"Saved feature list to {FEATURE_COLUMNS_PATH}")

    # Feature importance
    if hasattr(best_model, "feature_importances_"):
        importance = pd.Series(best_model.feature_importances_, index=feature_columns)
        importance = importance.sort_values(ascending=False).head(15)
        print("\nTop 15 features:")
        print(importance)


def print_metrics(name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    print(f"{name} -> MAE: {mae:.2f}  RMSE: {rmse:.2f}  R2: {r2:.3f}")


if __name__ == "__main__":
    main()

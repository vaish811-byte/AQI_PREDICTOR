r"""
Checks every subscription in data/subscriptions.json against the live
predicted AQI for that city, and sends an alert if it has crossed the
user's threshold.

Run manually:
    python src/alert_checker.py

Run automatically (recommended): schedule this to run every 30-60 minutes.

Windows (Task Scheduler):
    Create a Basic Task -> Trigger: Daily, repeat every 30 min ->
    Action: Start a program ->
    Program: C:\path\to\aqi-predictor\venv\Scripts\python.exe
    Arguments: src\alert_checker.py
    Start in: C:\path\to\aqi-predictor

Mac/Linux (cron):
    crontab -e
    */30 * * * * cd /path/to/aqi-predictor && venv/bin/python src/alert_checker.py
"""

import os
import sys
import json

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import joblib
import pandas as pd

from src.config import MODEL_PATH, SCALER_PATH, FEATURE_COLUMNS_PATH, SUBSCRIPTIONS_PATH
from src.features import add_time_features, build_feature_matrix, aqi_category
from src.fetch_live import geocode_city, get_current_pollution, get_current_weather
from src.alerts import send_telegram_alert, send_email_alert, build_alert_message


def load_subscriptions():
    if not os.path.exists(SUBSCRIPTIONS_PATH):
        return []
    with open(SUBSCRIPTIONS_PATH, "r") as f:
        return json.load(f)


def predict_for_city(city, model, scaler, feature_columns):
    lat, lon, resolved_name = geocode_city(city)
    pollutants = get_current_pollution(lat, lon)
    weather = get_current_weather(lat, lon)

    row = {**pollutants, **weather, "date": pd.Timestamp.now(), "city": city, "aqi": 0}
    df = pd.DataFrame([row])
    df = add_time_features(df, "date")
    for lag_col in ["pm2_5_lag_1", "pm2_5_lag_3", "pm2_5_lag_7",
                     "pm2_5_roll_mean_3", "pm2_5_roll_mean_7"]:
        df[lag_col] = df["pm2_5"]
    df = pd.get_dummies(df, columns=["city"], prefix="city")
    X = build_feature_matrix(df, feature_columns=feature_columns)

    X_scaled = scaler.transform(X)
    predicted_aqi = float(model.predict(X_scaled)[0])
    return predicted_aqi, resolved_name


def main():
    subs = load_subscriptions()
    if not subs:
        print("No subscriptions found in data/subscriptions.json. Nothing to check.")
        return

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    feature_columns = joblib.load(FEATURE_COLUMNS_PATH)

    for sub in subs:
        city = sub["city"]
        threshold = sub["threshold"]
        channel = sub["channel"]  # "telegram" or "email"
        target = sub.get("target", "")  # email address, ignored for telegram (uses .env chat id)

        try:
            aqi, resolved_name = predict_for_city(city, model, scaler, feature_columns)
            label, _, _ = aqi_category(aqi)
            print(f"{resolved_name}: predicted AQI = {aqi:.0f} ({label}), threshold = {threshold}")

            if aqi >= threshold:
                message = build_alert_message(resolved_name, aqi, label)
                if channel == "telegram":
                    sent = send_telegram_alert(message)
                elif channel == "email":
                    sent = send_email_alert(target, f"AQI Alert: {resolved_name}", message)
                else:
                    sent = False
                print(f"  -> Threshold crossed. Alert sent: {sent}")
            else:
                print("  -> Below threshold, no alert sent.")

        except Exception as e:
            print(f"  -> Failed to check {city}: {e}")


if __name__ == "__main__":
    main()

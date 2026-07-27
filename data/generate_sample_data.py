"""
Generates a synthetic (but realistic-shaped) historical AQI dataset so you
can run the full pipeline immediately.

IMPORTANT: This is DEMO data for testing the pipeline end-to-end.
For a real project, replace data/aqi_data.csv with a real dataset, e.g.
Kaggle: "Air Quality Data in India" (search on kaggle.com), keeping the
same column names used below: date, city, pm2_5, pm10, no2, so2, co, o3,
nh3, temp, humidity, wind_speed, pressure, aqi

Run:  python data/generate_sample_data.py
"""

import numpy as np
import pandas as pd

np.random.seed(42)

CITIES = ["Delhi", "Mumbai", "Bengaluru", "Kolkata", "Chennai",
          "Hyderabad", "Prayagraj", "Lucknow", "Jaipur", "Patna"]

N_DAYS = 730  # 2 years of daily data per city

rows = []
dates = pd.date_range(end=pd.Timestamp.today(), periods=N_DAYS, freq="D")

for city in CITIES:
    base_pollution = np.random.uniform(40, 120)  # each city has a different baseline
    pm25_prev = base_pollution

    for date in dates:
        month = date.month
        seasonal_factor = 1.6 if month in [11, 12, 1] else (0.7 if month in [7, 8] else 1.0)
        noise = np.random.normal(0, 12)

        pm2_5 = max(5, pm25_prev * 0.6 + base_pollution * seasonal_factor * 0.4 + noise)
        pm10 = max(10, pm2_5 * np.random.uniform(1.3, 1.8))
        no2 = max(2, pm2_5 * np.random.uniform(0.25, 0.4))
        so2 = max(1, pm2_5 * np.random.uniform(0.08, 0.15))
        co = max(0.1, pm2_5 * np.random.uniform(0.01, 0.02))
        o3 = max(5, np.random.uniform(20, 80) * (1.3 if month in [4, 5, 6] else 1.0))
        nh3 = max(1, pm2_5 * np.random.uniform(0.1, 0.2))

        temp = 25 + 10 * np.sin(2 * np.pi * (month - 4) / 12) + np.random.normal(0, 2)
        humidity = np.clip(60 + np.random.normal(0, 15), 10, 100)
        wind_speed = max(0.5, np.random.uniform(2, 15))
        pressure = np.random.normal(1013, 5)

        # Rough composite AQI formula (demo only, not the official CPCB formula)
        aqi = (
            pm2_5 * 1.5 + pm10 * 0.4 + no2 * 0.5 + so2 * 0.6 + co * 8
            + o3 * 0.3 - wind_speed * 2 + np.random.normal(0, 8)
        )
        aqi = float(np.clip(aqi, 5, 500))

        rows.append([date, city, pm2_5, pm10, no2, so2, co, o3, nh3,
                     temp, humidity, wind_speed, pressure, aqi])

        pm25_prev = pm2_5

df = pd.DataFrame(rows, columns=[
    "date", "city", "pm2_5", "pm10", "no2", "so2", "co", "o3", "nh3",
    "temp", "humidity", "wind_speed", "pressure", "aqi"
])

df.to_csv("data/aqi_data.csv", index=False)
print(f"Saved {len(df)} rows to data/aqi_data.csv")
print(df.head())

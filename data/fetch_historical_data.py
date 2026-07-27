"""
Fetches REAL historical pollutant data (OpenWeatherMap Air Pollution History API,
free tier, data available from 27 Nov 2020 onward) + real historical weather
(Open-Meteo Archive API, free, no key needed), computes AQI using the official
CPCB formula, and appends daily rows to data/aqi_data.csv.

Run this on YOUR machine (needs internet access to openweathermap.org and
open-meteo.com, which this sandbox can't reach).

Usage:
    python data/fetch_historical_data.py --city Delhi --start 2024-01-01 --end 2024-12-31
    python data/fetch_historical_data.py --city Delhi --city Mumbai --start 2024-06-01 --end 2024-12-31

Requires OWM_API_KEY in .env (see .env.example).
"""

import os
import sys
import argparse
import datetime
import time

import requests
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import OWM_API_KEY, DATA_PATH
from src.features import compute_aqi_cpcb
from src.fetch_live import geocode_city

OWM_HISTORY_URL = "http://api.openweathermap.org/data/2.5/air_pollution/history"
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

CHUNK_DAYS = 30  # fetch in 30-day windows to keep each request small


def fetch_pollution_history(lat, lon, start_dt, end_dt):
    """Returns a DataFrame of hourly pollutant concentrations."""
    all_rows = []
    cur = start_dt
    while cur < end_dt:
        chunk_end = min(cur + datetime.timedelta(days=CHUNK_DAYS), end_dt)
        params = {
            "lat": lat, "lon": lon,
            "start": int(cur.timestamp()), "end": int(chunk_end.timestamp()),
            "appid": OWM_API_KEY,
        }
        resp = requests.get(OWM_HISTORY_URL, params=params, timeout=20)
        resp.raise_for_status()
        for entry in resp.json().get("list", []):
            c = entry["components"]
            all_rows.append({
                "dt": pd.to_datetime(entry["dt"], unit="s"),
                "pm2_5": c.get("pm2_5"), "pm10": c.get("pm10"),
                "no2": c.get("no2"), "so2": c.get("so2"),
                "co": c.get("co", 0) / 1000,  # µg/m3 -> mg/m3
                "o3": c.get("o3"), "nh3": c.get("nh3"),
            })
        cur = chunk_end
        time.sleep(0.5)  # be polite to the API
    return pd.DataFrame(all_rows)


def fetch_weather_history(lat, lon, start_dt, end_dt):
    """Returns a DataFrame of hourly weather from Open-Meteo (free, no key)."""
    params = {
        "latitude": lat, "longitude": lon,
        "start_date": start_dt.strftime("%Y-%m-%d"),
        "end_date": end_dt.strftime("%Y-%m-%d"),
        "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,pressure_msl",
        "timezone": "auto",
    }
    resp = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=30)
    resp.raise_for_status()
    hourly = resp.json()["hourly"]
    df = pd.DataFrame({
        "dt": pd.to_datetime(hourly["time"]),
        "temp": hourly["temperature_2m"],
        "humidity": hourly["relative_humidity_2m"],
        "wind_speed": hourly["wind_speed_10m"],
        "pressure": hourly["pressure_msl"],
    })
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--city", action="append", required=True, help="City name (repeatable)")
    parser.add_argument("--start", required=True, help="YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="YYYY-MM-DD")
    parser.add_argument("--output", default=DATA_PATH)
    args = parser.parse_args()

    if not OWM_API_KEY:
        raise SystemExit("OWM_API_KEY not set. Add it to .env first.")

    start_dt = datetime.datetime.strptime(args.start, "%Y-%m-%d")
    end_dt = datetime.datetime.strptime(args.end, "%Y-%m-%d")

    all_daily = []

    for city in args.city:
        print(f"\n=== {city} ===")
        lat, lon, resolved = geocode_city(city)
        print(f"Resolved to {resolved} ({lat}, {lon})")

        print("Fetching pollution history from OpenWeatherMap...")
        pollution_df = fetch_pollution_history(lat, lon, start_dt, end_dt)
        if pollution_df.empty:
            print(f"No pollution data returned for {city} in this range. Skipping.")
            continue

        print("Fetching weather history from Open-Meteo...")
        weather_df = fetch_weather_history(lat, lon, start_dt, end_dt)

        pollution_df["dt_hour"] = pollution_df["dt"].dt.floor("h")
        weather_df["dt_hour"] = weather_df["dt"].dt.floor("h")

        merged = pd.merge(pollution_df, weather_df, on="dt_hour", how="inner")
        merged["date"] = merged["dt_hour"].dt.date

        daily = merged.groupby("date").agg({
            "pm2_5": "mean", "pm10": "mean", "no2": "mean", "so2": "mean",
            "co": "mean", "o3": "mean", "nh3": "mean",
            "temp": "mean", "humidity": "mean", "wind_speed": "mean", "pressure": "mean",
        }).reset_index()

        daily["aqi"] = daily.apply(
            lambda r: compute_aqi_cpcb({
                "pm2_5": r["pm2_5"], "pm10": r["pm10"], "no2": r["no2"],
                "so2": r["so2"], "co": r["co"], "o3": r["o3"], "nh3": r["nh3"],
            }), axis=1
        )
        daily["city"] = resolved
        daily["date"] = pd.to_datetime(daily["date"])

        all_daily.append(daily)
        print(f"Got {len(daily)} daily records for {resolved}")

    if not all_daily:
        raise SystemExit("No data collected. Check your date range and API key.")

    result = pd.concat(all_daily, ignore_index=True)
    cols = ["date", "city", "pm2_5", "pm10", "no2", "so2", "co", "o3", "nh3",
            "temp", "humidity", "wind_speed", "pressure", "aqi"]
    result = result[cols].dropna(subset=["aqi"])

    if os.path.exists(args.output):
        existing = pd.read_csv(args.output, parse_dates=["date"])
        combined = pd.concat([existing, result], ignore_index=True)
        combined = combined.drop_duplicates(subset=["date", "city"], keep="last")
        combined.to_csv(args.output, index=False)
        print(f"\nAppended {len(result)} rows. Total rows in {args.output}: {len(combined)}")
    else:
        result.to_csv(args.output, index=False)
        print(f"\nSaved {len(result)} rows to {args.output}")


if __name__ == "__main__":
    main()

"""
Fetches live pollutant + weather data from OpenWeatherMap using your API key.

Requires OWM_API_KEY set in a .env file (see .env.example).
Free tier of OpenWeatherMap covers: Geocoding API, Current Weather API,
and Air Pollution API (current + forecast) -- all used here.
"""

import requests
from src.config import OWM_API_KEY

GEO_URL = "http://api.openweathermap.org/geo/1.0/direct"
WEATHER_URL = "https://api.openweathermap.org/data/2.5/weather"
AIR_POLLUTION_URL = "https://api.openweathermap.org/data/2.5/air_pollution"
AIR_POLLUTION_FORECAST_URL = "https://api.openweathermap.org/data/2.5/air_pollution/forecast"


def _check_key():
    if not OWM_API_KEY:
        raise ValueError(
            "OWM_API_KEY not set. Copy .env.example to .env and paste your "
            "OpenWeatherMap API key in it."
        )


def geocode_city(city_name: str):
    """Returns (lat, lon, resolved_name) for a city name."""
    _check_key()
    resp = requests.get(GEO_URL, params={"q": city_name, "limit": 1, "appid": OWM_API_KEY}, timeout=10)
    resp.raise_for_status()
    data = resp.json()
    if not data:
        raise ValueError(f"City '{city_name}' not found.")
    return data[0]["lat"], data[0]["lon"], data[0].get("name", city_name)


def get_current_pollution(lat: float, lon: float) -> dict:
    """Returns current pollutant concentrations (µg/m³)."""
    _check_key()
    resp = requests.get(AIR_POLLUTION_URL, params={"lat": lat, "lon": lon, "appid": OWM_API_KEY}, timeout=10)
    resp.raise_for_status()
    components = resp.json()["list"][0]["components"]
    return {
        "pm2_5": components.get("pm2_5", 0),
        "pm10": components.get("pm10", 0),
        "no2": components.get("no2", 0),
        "so2": components.get("so2", 0),
        "co": components.get("co", 0) / 1000,  # OWM gives CO in µg/m3, scale down to roughly match training units
        "o3": components.get("o3", 0),
        "nh3": components.get("nh3", 0),
    }


def get_pollution_forecast(lat: float, lon: float, hours: int = 96) -> list:
    """Returns hourly pollutant forecast for the next `hours` hours (OWM gives ~4 days)."""
    _check_key()
    resp = requests.get(AIR_POLLUTION_FORECAST_URL, params={"lat": lat, "lon": lon, "appid": OWM_API_KEY}, timeout=10)
    resp.raise_for_status()
    entries = resp.json()["list"][:hours]
    return [
        {
            "dt": e["dt"],
            "pm2_5": e["components"].get("pm2_5", 0),
            "pm10": e["components"].get("pm10", 0),
            "no2": e["components"].get("no2", 0),
            "so2": e["components"].get("so2", 0),
            "co": e["components"].get("co", 0) / 1000,
            "o3": e["components"].get("o3", 0),
            "nh3": e["components"].get("nh3", 0),
        }
        for e in entries
    ]


def get_current_weather(lat: float, lon: float) -> dict:
    """Returns current temperature, humidity, wind speed, pressure."""
    _check_key()
    resp = requests.get(WEATHER_URL, params={"lat": lat, "lon": lon, "appid": OWM_API_KEY, "units": "metric"}, timeout=10)
    resp.raise_for_status()
    data = resp.json()
    return {
        "temp": data["main"]["temp"],
        "humidity": data["main"]["humidity"],
        "wind_speed": data["wind"]["speed"],
        "pressure": data["main"]["pressure"],
    }

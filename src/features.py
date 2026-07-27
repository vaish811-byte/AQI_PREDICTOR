"""
Feature engineering helpers.
Keeping these in one place means train.py and app.py always build
features the exact same way -- critical so live predictions match
what the model was trained on.
"""

import numpy as np
import pandas as pd

POLLUTANT_COLS = ["pm2_5", "pm10", "no2", "so2", "co", "o3", "nh3"]
WEATHER_COLS = ["temp", "humidity", "wind_speed", "pressure"]


def add_time_features(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """Add cyclical (sin/cos) time features so the model understands
    that hour 23 and hour 0 are close together, Dec and Jan are close, etc."""
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])

    df["hour"] = df[date_col].dt.hour
    df["month"] = df[date_col].dt.month
    df["day_of_week"] = df[date_col].dt.dayofweek

    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

    # Winter (Nov-Feb) + stubble burning season flag -- big driver in North India
    df["is_burning_season"] = df["month"].isin([10, 11, 12, 1]).astype(int)

    return df


def add_lag_features(df: pd.DataFrame, group_col: str = "city",
                      target_col: str = "pm2_5", lags=(1, 3, 7)) -> pd.DataFrame:
    """Add lag + rolling average features per city, sorted by date."""
    df = df.copy()
    df = df.sort_values([group_col, "date"])

    for lag in lags:
        df[f"{target_col}_lag_{lag}"] = (
            df.groupby(group_col)[target_col].shift(lag)
        )

    df[f"{target_col}_roll_mean_3"] = (
        df.groupby(group_col)[target_col]
        .transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    )
    df[f"{target_col}_roll_mean_7"] = (
        df.groupby(group_col)[target_col]
        .transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())
    )
    return df


def build_feature_matrix(df: pd.DataFrame, feature_columns=None) -> pd.DataFrame:
    """Select + order the final columns fed into the model.
    If feature_columns is provided (at inference time), missing columns
    are filled with 0 and extra columns dropped, so live data always
    lines up with what the model expects."""
    df = df.copy()

    if feature_columns is not None:
        for col in feature_columns:
            if col not in df.columns:
                df[col] = 0
        return df[feature_columns]

    exclude = {"date", "city", "aqi", "aqi_category"}
    cols = [c for c in df.columns if c not in exclude]
    return df[cols]


CPCB_BREAKPOINTS = {
    # pollutant: [(c_lo, c_hi, i_lo, i_hi), ...]  (concentration units: µg/m3, CO in mg/m3)
    "pm2_5": [(0, 30, 0, 50), (31, 60, 51, 100), (61, 90, 101, 200),
              (91, 120, 201, 300), (121, 250, 301, 400), (251, 500, 401, 500)],
    "pm10": [(0, 50, 0, 50), (51, 100, 51, 100), (101, 250, 101, 200),
             (251, 350, 201, 300), (351, 430, 301, 400), (431, 600, 401, 500)],
    "no2": [(0, 40, 0, 50), (41, 80, 51, 100), (81, 180, 101, 200),
            (181, 280, 201, 300), (281, 400, 301, 400), (401, 600, 401, 500)],
    "so2": [(0, 40, 0, 50), (41, 80, 51, 100), (81, 380, 101, 200),
            (381, 800, 201, 300), (801, 1600, 301, 400), (1601, 2100, 401, 500)],
    "co": [(0, 1.0, 0, 50), (1.1, 2.0, 51, 100), (2.1, 10, 101, 200),
           (10.1, 17, 201, 300), (17.1, 34, 301, 400), (34.1, 50, 401, 500)],
    "o3": [(0, 50, 0, 50), (51, 100, 51, 100), (101, 168, 101, 200),
           (169, 208, 201, 300), (209, 748, 301, 400), (749, 1000, 401, 500)],
    "nh3": [(0, 200, 0, 50), (201, 400, 51, 100), (401, 800, 101, 200),
            (801, 1200, 201, 300), (1201, 1800, 301, 400), (1801, 2400, 401, 500)],
}


def _sub_index(conc, breakpoints):
    if conc is None or np.isnan(conc):
        return None
    conc = max(conc, 0)
    for c_lo, c_hi, i_lo, i_hi in breakpoints:
        if c_lo <= conc <= c_hi:
            return ((i_hi - i_lo) / (c_hi - c_lo)) * (conc - c_lo) + i_lo
    c_lo, c_hi, i_lo, i_hi = breakpoints[-1]
    if conc > c_hi:
        return 500.0
    return i_lo


def compute_aqi_cpcb(pollutants: dict) -> float:
    """Official-style AQI: compute a sub-index per pollutant using CPCB
    breakpoints, then take the MAX sub-index (not the sum) -- this is how
    CPCB/EPA actually define the overall AQI."""
    sub_indices = []
    for pollutant, breakpoints in CPCB_BREAKPOINTS.items():
        conc = pollutants.get(pollutant)
        idx = _sub_index(conc, breakpoints)
        if idx is not None:
            sub_indices.append(idx)
    if not sub_indices:
        return np.nan
    return round(max(sub_indices), 1)


def aqi_category(aqi: float):
    """Map a numeric AQI value to (label, color, health message) using
    CPCB-style breakpoints (0-500 scale)."""
    if aqi <= 50:
        return "Good", "#2ecc71", "Air quality is satisfactory. Enjoy outdoor activities."
    elif aqi <= 100:
        return "Satisfactory", "#a3d977", "Minor breathing discomfort possible for sensitive people."
    elif aqi <= 200:
        return "Moderate", "#f1c40f", "Breathing discomfort for people with lung/heart disease, children, elderly."
    elif aqi <= 300:
        return "Poor", "#e67e22", "Breathing discomfort for most people on prolonged exposure."
    elif aqi <= 400:
        return "Very Poor", "#e74c3c", "Respiratory illness on prolonged exposure. Avoid outdoor exertion."
    else:
        return "Severe", "#8e44ad", "Affects healthy people; seriously impacts those with existing disease."


POLLUTANT_REFERENCE = [
    {"category": "Good",         "aqi_range": "0–50",    "pm2_5": "0–30",     "pm10": "0–50",    "no2": "0–40",   "so2": "0–40",    "co_mg_m3": "0–1.0",  "o3": "0–50"},
    {"category": "Satisfactory", "aqi_range": "51–100",  "pm2_5": "31–60",    "pm10": "51–100",  "no2": "41–80",  "so2": "41–80",   "co_mg_m3": "1.1–2.0", "o3": "51–100"},
    {"category": "Moderate",     "aqi_range": "101–200", "pm2_5": "61–90",    "pm10": "101–250", "no2": "81–180", "so2": "81–380",  "co_mg_m3": "2.1–10",  "o3": "101–168"},
    {"category": "Poor",         "aqi_range": "201–300", "pm2_5": "91–120",   "pm10": "251–350", "no2": "181–280","so2": "381–800", "co_mg_m3": "10–17",   "o3": "169–208"},
    {"category": "Very Poor",    "aqi_range": "301–400", "pm2_5": "121–250",  "pm10": "351–430", "no2": "281–400","so2": "801–1600","co_mg_m3": "17–34",   "o3": "209–748"},
    {"category": "Severe",       "aqi_range": "401–500", "pm2_5": "250+",     "pm10": "430+",    "no2": "400+",   "so2": "1600+",   "co_mg_m3": "34+",     "o3": "748+"},
]
# Units: PM2.5, PM10, NO2, SO2, O3 in µg/m³ (24h avg, except O3 which is 8h avg); CO in mg/m³ (8h avg)
# Source basis: CPCB (India) National AQI breakpoints


def get_recommendations(aqi: float) -> dict:
    """Returns personal + community-level action recommendations based on
    current predicted AQI -- personal actions to reduce exposure right now,
    and community/systemic actions relevant to that pollution level."""
    label, _, _ = aqi_category(aqi)

    personal_by_label = {
        "Good": ["Great day to be outdoors -- no precautions needed.",
                 "Good day to walk/cycle instead of driving -- helps keep it this way."],
        "Satisfactory": ["Outdoor activity is fine for most people.",
                          "Sensitive individuals can keep an eye on symptoms."],
        "Moderate": ["Limit prolonged outdoor exertion.",
                      "Keep windows closed during early morning/late evening peak hours.",
                      "Sensitive groups should reduce time spent outdoors."],
        "Poor": ["Wear an N95 mask outdoors.",
                  "Avoid outdoor exercise; move workouts indoors.",
                  "Run an air purifier indoors if available.",
                  "Keep windows closed."],
        "Very Poor": ["Minimize all outdoor activity.",
                       "N95/N99 mask mandatory if you must go out.",
                       "Use an air purifier indoors.",
                       "Keep children and elderly indoors."],
        "Severe": ["Stay indoors as much as possible.",
                    "Avoid all outdoor exertion.",
                    "Use air purifiers; seal windows/doors.",
                    "Seek medical advice if experiencing breathing difficulty."],
    }

    community_by_label = {
        "Good": ["Maintain current low-emission habits (public transport, no open burning).",
                  "Continue city green-cover and monitoring programs."],
        "Satisfactory": ["Keep enforcing vehicle emission norms.",
                          "Continue construction dust control measures."],
        "Moderate": ["Encourage carpooling/public transport over private vehicles.",
                      "Water-sprinkling at construction/dust-prone sites.",
                      "Avoid open waste burning."],
        "Poor": ["Stricter enforcement of construction dust control.",
                  "Push public transport use; discourage unnecessary vehicle trips.",
                  "Halt open burning of waste/crop residue in the region."],
        "Very Poor": ["Consider odd-even vehicle schemes if sustained.",
                       "Pause non-essential construction activity.",
                       "Public advisories for vulnerable groups."],
        "Severe": ["Emergency measures: construction bans, industrial shutdowns as per local authority guidance.",
                    "School outdoor activities suspended.",
                    "Public health advisories issued."],
    }

    return {
        "category": label,
        "personal": personal_by_label.get(label, []),
        "community": community_by_label.get(label, []),
    }


def health_advice(aqi: float, profile: str) -> str:
    """Personalized recommendation -- the differentiating feature vs a
    plain 'here is the number' AQI app."""
    label, _, base_msg = aqi_category(aqi)

    tips = {
        "General / Healthy adult": {
            "Good": "Great day for outdoor exercise.",
            "Satisfactory": "Outdoor activity is fine.",
            "Moderate": "Limit prolonged outdoor exertion if you feel discomfort.",
            "Poor": "Reduce outdoor exercise; prefer indoor workouts today.",
            "Very Poor": "Avoid outdoor exertion. Consider a mask outdoors (N95).",
            "Severe": "Stay indoors as much as possible. Use an air purifier if available.",
        },
        "Child": {
            "Good": "Safe for outdoor play.",
            "Satisfactory": "Outdoor play is fine.",
            "Moderate": "Shorter outdoor play sessions recommended.",
            "Poor": "Keep outdoor play brief; watch for coughing.",
            "Very Poor": "Keep children indoors, especially during school breaks.",
            "Severe": "Keep children indoors at all times.",
        },
        "Elderly": {
            "Good": "Safe for a morning walk.",
            "Satisfactory": "Walks are fine.",
            "Moderate": "Shorten outdoor walks, avoid busy roads.",
            "Poor": "Avoid outdoor walks; monitor for breathlessness.",
            "Very Poor": "Stay indoors, keep medication handy.",
            "Severe": "Stay indoors. Seek medical advice if symptoms appear.",
        },
        "Asthma / Respiratory condition": {
            "Good": "Low risk today.",
            "Satisfactory": "Keep inhaler handy as usual.",
            "Moderate": "Keep rescue inhaler nearby; avoid heavy exertion outdoors.",
            "Poor": "High risk of symptoms -- avoid outdoor activity.",
            "Very Poor": "Stay indoors, use air purifier, keep medication accessible.",
            "Severe": "Medical-grade risk. Stay indoors, consult a doctor if symptoms occur.",
        },
        "Athlete / Outdoor trainer": {
            "Good": "Ideal conditions for high-intensity training.",
            "Satisfactory": "Good for training, stay hydrated.",
            "Moderate": "Reduce high-intensity outdoor training intervals.",
            "Poor": "Move training indoors; outdoor cardio not recommended.",
            "Very Poor": "Indoor training only.",
            "Severe": "Rest day or indoor training only. Outdoor training strongly discouraged.",
        },
    }

    specific = tips.get(profile, {}).get(label, base_msg)
    return f"{specific} ({base_msg})"

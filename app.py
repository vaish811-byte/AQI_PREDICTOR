import os
import sys
import json
import datetime

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from src.config import MODEL_PATH, SCALER_PATH, FEATURE_COLUMNS_PATH, DEFAULT_CITIES, OWM_API_KEY, SUBSCRIPTIONS_PATH
from src.features import add_time_features, build_feature_matrix, aqi_category, health_advice, get_recommendations, POLLUTANT_REFERENCE
from src.fetch_live import geocode_city, get_current_pollution, get_pollution_forecast, get_current_weather

st.set_page_config(page_title="AQI Predictor", page_icon="🌫️", layout="wide")


@st.cache_resource
def load_model():
    if not (os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH) and os.path.exists(FEATURE_COLUMNS_PATH)):
        return None, None, None
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    feature_columns = joblib.load(FEATURE_COLUMNS_PATH)
    return model, scaler, feature_columns


def build_input_row(city: str, pollutants: dict, weather: dict, feature_columns: list) -> pd.DataFrame:
    row = {**pollutants, **weather, "date": pd.Timestamp.now(), "city": city, "aqi": 0}
    df = pd.DataFrame([row])
    df = add_time_features(df, "date")

    # lag/rolling features aren't available for a single live reading -- use current pm2_5 as a stand-in
    for lag_col in ["pm2_5_lag_1", "pm2_5_lag_3", "pm2_5_lag_7",
                     "pm2_5_roll_mean_3", "pm2_5_roll_mean_7"]:
        df[lag_col] = df["pm2_5"]

    df = pd.get_dummies(df, columns=["city"], prefix="city")
    X = build_feature_matrix(df, feature_columns=feature_columns)
    return X


def predict_aqi(model, scaler, X):
    X_scaled = scaler.transform(X)
    return float(model.predict(X_scaled)[0])


# ---------------- Sidebar ----------------
st.sidebar.title("🌫️ AQI Predictor")
st.sidebar.caption("ML-powered air quality prediction with live data")

if not OWM_API_KEY:
    st.sidebar.error("No OWM_API_KEY found. Add it to a .env file (see .env.example) to enable live data.")

city_input = st.sidebar.text_input("City", value="Delhi")
profile = st.sidebar.selectbox(
    "Who is this for?",
    ["General / Healthy adult", "Child", "Elderly", "Asthma / Respiratory condition", "Athlete / Outdoor trainer"],
)
fetch_btn = st.sidebar.button("🔍 Predict live AQI", use_container_width=True)

st.sidebar.divider()
st.sidebar.caption("Model status")
model, scaler, feature_columns = load_model()
if model is None:
    st.sidebar.warning("No trained model found. Run:\n\n`python data/generate_sample_data.py`\n`python src/train.py`")
else:
    st.sidebar.success("Model loaded ✅")

st.title("Air Quality Index Predictor")
st.caption("Live pollutant + weather data → ML model → predicted AQI, health advice, and forecast")

tab1, tab2, tab3, tab4 = st.tabs(["🔮 Prediction", "🗺️ City Comparison", "🔔 Alerts", "📖 AQI Reference"])

# ---------------- Tab 1: Prediction ----------------
with tab1:
    if fetch_btn:
        if model is None:
            st.error("Train the model first (see sidebar instructions).")
        elif not OWM_API_KEY:
            st.error("Add your OpenWeatherMap API key to .env first.")
        else:
            try:
                with st.spinner(f"Fetching live data for {city_input}..."):
                    lat, lon, resolved_name = geocode_city(city_input)
                    pollutants = get_current_pollution(lat, lon)
                    weather = get_current_weather(lat, lon)

                X = build_input_row(city_input, pollutants, weather, feature_columns)
                predicted_aqi = predict_aqi(model, scaler, X)
                label, color, base_msg = aqi_category(predicted_aqi)

                col1, col2 = st.columns([1, 2])

                with col1:
                    st.metric("Predicted AQI", f"{predicted_aqi:.0f}")
                    st.markdown(
                        f"<div style='background-color:{color};padding:12px;border-radius:8px;"
                        f"text-align:center;color:white;font-weight:bold;font-size:20px;'>{label}</div>",
                        unsafe_allow_html=True,
                    )
                    st.caption(f"📍 {resolved_name}  •  {datetime.datetime.now().strftime('%d %b %Y, %H:%M')}")

                with col2:
                    st.subheader("Health advice")
                    st.info(health_advice(predicted_aqi, profile))

                    with st.expander("Pollutant breakdown (µg/m³)"):
                        st.dataframe(pd.DataFrame([pollutants]).T.rename(columns={0: "value"}))
                    with st.expander("Weather conditions"):
                        st.dataframe(pd.DataFrame([weather]).T.rename(columns={0: "value"}))

                # Recommendations
                st.subheader("Recommendations")
                rec = get_recommendations(predicted_aqi)
                rcol1, rcol2 = st.columns(2)
                with rcol1:
                    st.markdown("**🙋 What you can do right now**")
                    for tip in rec["personal"]:
                        st.markdown(f"- {tip}")
                with rcol2:
                    st.markdown("**🏙️ Community / systemic actions**")
                    for tip in rec["community"]:
                        st.markdown(f"- {tip}")

                # Feature importance / explainability
                st.subheader("Why this prediction?")
                if hasattr(model, "feature_importances_"):
                    importances = pd.Series(model.feature_importances_, index=feature_columns)
                    top = importances.sort_values(ascending=False).head(10)
                    fig = px.bar(top[::-1], orientation="h",
                                 labels={"value": "Importance", "index": "Feature"},
                                 title="Top factors driving AQI predictions (model-level)")
                    st.plotly_chart(fig, use_container_width=True)
                    st.caption("This shows overall model feature importance. For a per-prediction SHAP "
                               "explanation, install `shap` and see the commented code in app.py.")

                # 4-day forecast
                st.subheader("Next few days forecast")
                with st.spinner("Fetching forecast..."):
                    forecast = get_pollution_forecast(lat, lon, hours=96)

                fc_rows = []
                for entry in forecast[::8]:  # sample every 8 hours to keep chart readable
                    ts = pd.to_datetime(entry["dt"], unit="s")
                    fc_weather = weather  # reuse current weather as an approximation for forecast points
                    X_fc = build_input_row(city_input, entry, fc_weather, feature_columns)
                    pred = predict_aqi(model, scaler, X_fc)
                    fc_rows.append({"time": ts, "predicted_aqi": pred})

                fc_df = pd.DataFrame(fc_rows)
                fig2 = go.Figure()
                fig2.add_trace(go.Scatter(x=fc_df["time"], y=fc_df["predicted_aqi"],
                                           mode="lines+markers", line=dict(color="#3498db")))
                fig2.update_layout(title="Predicted AQI - next ~4 days", xaxis_title="Time", yaxis_title="AQI")
                st.plotly_chart(fig2, use_container_width=True)

            except Exception as e:
                st.error(f"Something went wrong: {e}")
    else:
        st.info("Enter a city and click **Predict live AQI** in the sidebar to get started.")

# ---------------- Tab 2: City comparison ----------------
with tab2:
    st.subheader("Compare AQI across cities")
    if st.button("Fetch comparison"):
        if model is None:
            st.error("Train the model first.")
        elif not OWM_API_KEY:
            st.error("Add your OpenWeatherMap API key to .env first.")
        else:
            results = []
            progress = st.progress(0)
            for i, c in enumerate(DEFAULT_CITIES):
                try:
                    lat, lon, name = geocode_city(c)
                    pollutants = get_current_pollution(lat, lon)
                    weather = get_current_weather(lat, lon)
                    X = build_input_row(c, pollutants, weather, feature_columns)
                    pred = predict_aqi(model, scaler, X)
                    label, color, _ = aqi_category(pred)
                    results.append({"city": name, "lat": lat, "lon": lon, "aqi": pred, "category": label})
                except Exception:
                    pass
                progress.progress((i + 1) / len(DEFAULT_CITIES))

            if results:
                res_df = pd.DataFrame(results)
                fig = px.scatter_mapbox(
                    res_df, lat="lat", lon="lon", size="aqi", color="aqi",
                    hover_name="city", hover_data={"category": True, "aqi": ":.0f", "lat": False, "lon": False},
                    color_continuous_scale="RdYlGn_r", zoom=3.5, height=550,
                )
                fig.update_layout(mapbox_style="open-street-map", margin=dict(l=0, r=0, t=0, b=0))
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(res_df[["city", "aqi", "category"]].sort_values("aqi", ascending=False),
                             use_container_width=True)
            else:
                st.warning("Couldn't fetch any city data.")

# ---------------- Tab 3: Alerts ----------------
with tab3:
    st.subheader("Get notified when AQI crosses a threshold")
    st.caption(
        "Subscribe here, then schedule `src/alert_checker.py` to run every 30-60 min "
        "(Task Scheduler on Windows, cron on Mac/Linux) — see README for setup."
    )

    def load_subs():
        if os.path.exists(SUBSCRIPTIONS_PATH):
            with open(SUBSCRIPTIONS_PATH, "r") as f:
                return json.load(f)
        return []

    def save_subs(subs):
        os.makedirs(os.path.dirname(SUBSCRIPTIONS_PATH), exist_ok=True)
        with open(SUBSCRIPTIONS_PATH, "w") as f:
            json.dump(subs, f, indent=2)

    with st.form("subscribe_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            sub_city = st.text_input("City", value="Delhi", key="sub_city")
        with col2:
            sub_threshold = st.number_input("Alert when AQI ≥", min_value=0, max_value=500, value=200)
        with col3:
            sub_channel = st.selectbox("Notify via", ["telegram", "email"])

        sub_target = ""
        if sub_channel == "email":
            sub_target = st.text_input("Email address to notify")

        submitted = st.form_submit_button("Subscribe")
        if submitted:
            subs = load_subs()
            subs.append({
                "city": sub_city,
                "threshold": sub_threshold,
                "channel": sub_channel,
                "target": sub_target,
            })
            save_subs(subs)
            st.success(f"Subscribed! You'll be alerted when {sub_city}'s AQI reaches {sub_threshold}.")

    st.divider()
    st.subheader("Current subscriptions")
    subs = load_subs()
    if subs:
        subs_df = pd.DataFrame(subs)
        st.dataframe(subs_df, use_container_width=True)
        if st.button("Clear all subscriptions"):
            save_subs([])
            st.rerun()
    else:
        st.info("No subscriptions yet.")

    st.caption(
        "Telegram not configured yet? Add TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID "
        "to your .env — instructions are in src/alerts.py and the README."
    )

# ---------------- Tab 4: AQI Reference ----------------
with tab4:
    st.subheader("What counts as good, moderate, or bad?")
    st.caption(
        "CPCB (India) National AQI breakpoints. PM2.5/PM10/NO2/SO2/O3 in µg/m³ "
        "(24h average, O3 is 8h); CO in mg/m³ (8h average)."
    )

    ref_df = pd.DataFrame(POLLUTANT_REFERENCE).rename(columns={
        "category": "Category", "aqi_range": "AQI", "pm2_5": "PM2.5",
        "pm10": "PM10", "no2": "NO2", "so2": "SO2", "co_mg_m3": "CO (mg/m³)", "o3": "O3",
    })

    def highlight_row(row):
        colors = {
            "Good": "background-color: #2ecc71; color: white;",
            "Satisfactory": "background-color: #a3d977;",
            "Moderate": "background-color: #f1c40f;",
            "Poor": "background-color: #e67e22; color: white;",
            "Very Poor": "background-color: #e74c3c; color: white;",
            "Severe": "background-color: #8e44ad; color: white;",
        }
        return [colors.get(row["Category"], "")] * len(row)

    st.dataframe(ref_df.style.apply(highlight_row, axis=1), use_container_width=True, hide_index=True)

    st.markdown("""
**Reading this table:** each pollutant has its own concentration range for each
AQI category. The overall AQI is the **worst (maximum)** sub-index across all
pollutants — so a single spiking pollutant (usually PM2.5) can push the whole
AQI into a bad category even if everything else is fine.

**Quick meaning of each category:**
- **Good (0–50):** No health impact for anyone.
- **Satisfactory (51–100):** Minor discomfort possible for sensitive people.
- **Moderate (101–200):** Breathing discomfort for people with lung/heart disease, children, elderly.
- **Poor (201–300):** Discomfort for most people on prolonged exposure.
- **Very Poor (301–400):** Respiratory illness on prolonged exposure — avoid outdoor exertion.
- **Severe (401–500):** Affects even healthy people; serious risk for those with existing disease.
    """)

st.divider()
st.caption("Built with scikit-learn / XGBoost + Streamlit + OpenWeatherMap API")

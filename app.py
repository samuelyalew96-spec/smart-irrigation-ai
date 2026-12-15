import sqlite3
from datetime import datetime
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
from agent_engine import (
    HybridSmartIrrigationAgent,
    LiveWeatherTool,
    FieldPercept,
    CROP_PROFILES,
    SOIL_RETENTION,
    analyze_soil_photo,
)

st.set_page_config(page_title="Debre Tabor Smart Irrigation AI", page_icon="🌱", layout="wide")

# SQLite Setup
conn = sqlite3.connect("debre_tabor_smart_irrigation.db", check_same_thread=False)
c = conn.cursor()
c.execute("""
    CREATE TABLE IF NOT EXISTS farmers (
        phone TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        pin TEXT NOT NULL,
        farming_type TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
""")
c.execute("""
    CREATE TABLE IF NOT EXISTS advisory_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        farmer_label TEXT NOT NULL,
        farming_type TEXT NOT NULL,
        soil_type TEXT NOT NULL,
        moisture_status TEXT NOT NULL,
        crop_advice TEXT NOT NULL,
        hazard_alert TEXT NOT NULL,
        fertilizer_advice TEXT NOT NULL,
        action_decision TEXT NOT NULL,
        timestamp TEXT NOT NULL
    )
""")
conn.commit()

if "lang" not in st.session_state:
    st.session_state.lang = "both"
if "user" not in st.session_state:
    st.session_state.user = None

def bi(en_text: str, am_text: str) -> str:
    if st.session_state.lang == "en":
        return en_text
    if st.session_state.lang == "am":
        return am_text
    return f"{en_text}\n\n*{am_text}*"

# Top Bar
top1, top2 = st.columns([3, 1])
with top1:
    st.title("🌱 Debre Tabor & Fogera Smart Irrigation AI Agent")
    st.caption("Hybrid Vision + Machine Learning + Utility-Based Autonomous Agent (ITec4121)")
with top2:
    lang_choice = st.selectbox("Language / ቋንቋ", ["Both (En + አማ)", "አማርኛ ብቻ", "English Only"])
    st.session_state.lang = "both" if "Both" in lang_choice else ("am" if "አማርኛ" in lang_choice else "en")

# Navigation Tabs
tab_farmer, tab_admin = st.tabs(["👨‍🌾 Farmer AI Advisory / የገበሬ ምክር", "📊 Agronomist / Admin Dashboard"])

with tab_farmer:
    if st.session_state.user is None:
        st.subheader(bi("Farmer Access (Login, Register, or Guest)", "የገበሬ መግቢያ (ይግቡ፣ ይመዝገቡ ወይም በእንግዳ ይቀጥሉ)"))
        auth_mode = st.radio("Access Mode", ["Guest Mode (No Registration)", "Farmer Login", "New Farmer Sign Up"], horizontal=True)

        if auth_mode == "Guest Mode (No Registration)":
            f_mode = st.selectbox("Farming Mode / የእርሻ ዓይነት", ["Irrigated", "Rainfed"])
            if st.button("Continue as Guest / በእንግዳ ይቀጥሉ"):
                st.session_state.user = {"name": "Guest Farmer", "phone": "guest", "farming_type": f_mode}
                st.rerun()

        elif auth_mode == "Farmer Login":
            phone = st.text_input("Phone Number / ስልክ ቁጥር")
            pin = st.text_input("4-Digit PIN / ሚስጥር ቁጥር", type="password")
            if st.button("Login / ግባ"):
                row = c.execute("SELECT name, phone, farming_type FROM farmers WHERE phone=? AND pin=?", (phone, pin)).fetchone()
                if row:
                    st.session_state.user = {"name": row[0], "phone": row[1], "farming_type": row[2]}
                    st.rerun()
                else:
                    st.error("Invalid phone or PIN / የተሳሳተ ስልክ ወይም ሚስጥር ቁጥር")

        else:
            name = st.text_input("Full Name / ሙሉ ስም")
            phone = st.text_input("Phone Number / ስልክ ቁጥር")
            pin = st.text_input("Create 4-Digit PIN / ባለ 4-አሃዝ ሚስጥር ቁጥር", max_chars=4)
            f_mode = st.selectbox("Farming Mode / የእርሻ ዓይነት", ["Irrigated", "Rainfed"])
            if st.button("Register / ተመዝገብ"):
                if name and phone and len(pin) == 4:
                    try:
                        c.execute("INSERT INTO farmers VALUES (?, ?, ?, ?, ?)", (phone, name, pin, f_mode, datetime.now().isoformat()))
                        conn.commit()
                        st.success("Registered! Please log in. / ተመዝግበዋል፣ አሁን ይግቡ።")
                    except sqlite3.IntegrityError:
                        st.error("Phone already registered / ይህ ስልክ ቀድሞ ተመዝግቧል።")
                else:
                    st.warning("Fill all fields with a 4-digit PIN.")
    else:
        u = st.session_state.user
        c_head1, c_head2 = st.columns([4, 1])
        c_head1.success(f"Welcome / እንኳን ደህና መጡ: **{u['name']}** ({u['farming_type']})")
        if c_head2.button("Logout / ውጣ"):
            st.session_state.user = None
            st.rerun()

        agent = HybridSmartIrrigationAgent()

        col_left, col_right = st.columns([1, 1])
        with col_left:
            st.subheader(bi("1. Soil Sensing (Camera Photo or Manual)", "1. የአፈር ምርመራ (በካሜራ ፎቶ ወይም በእጅ)"))
            farming_mode = st.selectbox("Farming System / የእርሻ ዘዴ", ["Irrigated", "Rainfed"], index=0 if u["farming_type"] == "Irrigated" else 1)
            crop = st.selectbox("Crop / ሰብል", list(CROP_PROFILES.keys()))
            stage = st.selectbox("Growth Stage / የእድገት ደረጃ", ["Initial", "Development", "Mid-Season", "Late-Season"], index=2)

            img_file = st.file_uploader("Upload or Capture Soil Photo / የአፈር ፎቶ ያስገቡ", type=["jpg", "jpeg", "png"])
            if img_file is not None:
                image = Image.open(img_file)
                st.image(image, caption="Uploaded Soil Sample", width=260)
                vis = analyze_soil_photo(image)
                soil_key = vis["soil_key"]
                soil_moisture = vis["est_moisture"]
                st.info(bi(f"Detected Soil: {vis['soil_en']} | Status: {vis['moist_en']}", f"የተለየው አፈር፦ {vis['soil_am']} | ሁኔታ፦ {vis['moist_am']}"))
                st.write(bi(f"Recommended Crops: {vis['crops_en']}", f"ተስማሚ ሰብሎች፦ {vis['crops_am']}"))

                if vis["uncertain"]:
                    st.warning(bi("Human-in-the-Loop Confirmation Needed (Moderate Brightness)", "የገበሬ ማረጋገጫ ያስፈልጋል (መካከለኛ ብርሃን)"))
                    feel = st.radio("How does the soil feel? / አፈሩ ሲነካ ምን ይመስላል?", ["Dry & dusty / ደረቅ", "Slightly moist / ለስላሳ እርጥብ", "Muddy/wet / ጭቃማ"])
                    if "Dry" in feel:
                        soil_moisture = 24.0
                    elif "Slightly" in feel:
                        soil_moisture = 37.0
                    else:
                        soil_moisture = 50.0
            else:
                soil_key = st.selectbox("Soil Type (Manual) / የአፈር ዓይነት", list(SOIL_RETENTION.keys()), format_func=lambda k: SOIL_RETENTION[k]["label_en"])
                soil_moisture = st.slider("Soil Moisture (%) / የአፈር እርጥበት", 10.0, 75.0, 31.0, 0.5)

        with col_right:
            st.subheader(bi("2. Debre Tabor / Fogera Weather Tool", "2. የደብረ ታቦር / ፎገራ የአየር ሁኔታ"))
            use_live = st.checkbox("Use Live Open-Meteo API / የቀጥታ የአየር ትንበያ ተጠቀም", value=True)
            if use_live:
                w = LiveWeatherTool.fetch_forecast(11.85, 38.01)
                st.caption(f"Source: {w['source']}")
                temp_c, hum_pct, wind_ms = w["temp_c"], w["humidity_pct"], w["wind_ms"]
                rain_mm, rain_prob, rain_5d = w["rain_forecast_mm"], w["rain_prob_pct"], w["rain_5d_mm"]
                min_t, max_t = w["min_temp_c"], w["max_temp_c"]
            else:
                temp_c = st.slider("Temperature (°C)", 10.0, 35.0, 24.0)
                hum_pct = st.slider("Humidity (%)", 20.0, 95.0, 52.0)
                wind_ms = st.slider("Wind Speed (m/s)", 0.5, 6.0, 2.1)
                rain_mm = st.slider("24h Rain Forecast (mm)", 0.0, 30.0, 10.0)
                rain_prob = st.slider("Rain Probability (%)", 0.0, 100.0, 75.0)
                rain_5d = st.slider("5-Day Rain Total (mm)", 0.0, 100.0, 25.0)
                min_t = st.slider("Min Night Temp (°C)", 0.0, 18.0, 7.0)
                max_t = st.slider("Max Day Temp (°C)", 15.0, 36.0, 25.0)

            st.write(f"🌡️ Temp: **{temp_c}°C** (Min {min_t}°C / Max {max_t}°C) | 🌧️ 24h Rain: **{rain_mm} mm** ({rain_prob}%) | 5-Day: **{rain_5d} mm**")

        percept = FieldPercept(soil_moisture, temp_c, hum_pct, wind_ms, rain_mm, rain_prob, rain_5d, min_t, max_t, crop, stage, soil_key, farming_mode)
        best_action, df_eval, xai = agent.decide(percept)

        st.divider()
        st.subheader(bi("3. Autonomous AI Agent Decision & XAI Trace", "3. የAI Agent ውሳኔ እና ማብራሪያ"))
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Agent Decision", best_action)
        m2.metric("Water Dispatch", f"{df_eval.iloc[0]['Water (L/m²)']} L/m²")
        m3.metric("ML Predicted ET Loss", f"-{xai['et_drop']}%")
        m4.metric("Projected Moisture", f"{df_eval.iloc[0]['Next Moisture (%)']}%")

        st.info(bi(f"**Reasoning:** {xai['en']}", f"**ማብራሪያ፦** {xai['am']}"))
        st.warning(bi(f"**Weather Hazard Alert:** {xai['hazards_en']}", f"**የአየር አደጋ ማስጠንቀቂያ፦** {xai['hazards_am']}"))
        st.success(bi(f"**Fertilizer Guidance:** {xai['fert_en']}", f"**የማዳበሪያ ምክር፦** {xai['fert_am']}"))

        if st.button("Save Decision to Database / ውሳኔውን መዝግብ"):
            c.execute(
                "INSERT INTO advisory_logs (farmer_label, farming_type, soil_type, moisture_status, crop_advice, hazard_alert, fertilizer_advice, action_decision, timestamp) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (u["name"], farming_mode, SOIL_RETENTION[soil_key]["label_en"], f"{soil_moisture}%", crop, xai["hazards_en"], xai["fert_en"], best_action, datetime.now().strftime("%Y-%m-%d %H:%M"))
            )
            conn.commit()
            st.toast("Saved to SQLite database!")

        with st.expander("📊 View Multi-Objective Utility Matrix U(s, a)"):
            st.dataframe(df_eval, use_container_width=True)

with tab_admin:
    st.subheader("📊 Agronomist & Extension Worker Monitoring Dashboard")
    logs_df = pd.read_sql_query("SELECT * FROM advisory_logs ORDER BY id DESC", conn)
    farmers_df = pd.read_sql_query("SELECT phone, name, farming_type, created_at FROM farmers", conn)
    c1, c2 = st.columns(2)
    c1.metric("Registered Farmers", len(farmers_df))
    c2.metric("Total AI Advisories Logged", len(logs_df))
    st.write("### Recent Field Advisories")
    st.dataframe(logs_df, use_container_width=True)

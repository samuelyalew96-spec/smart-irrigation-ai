import sqlite3
from datetime import datetime
import streamlit as st
import pandas as pd
import numpy as np
from PIL import Image

from agent_engine import (
    analyze_soil_image,
    AgroWorldModel,
    LiveWeatherTool,
    SmartIrrigationAgent,
    get_hazards_and_fertilizer,
)

st.set_page_config(
    page_title="Debre Tabor Smart Irrigation AI",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Custom Mobile-First + Adaptive CSS
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1rem;
        padding-bottom: 2rem;
        max-width: 1100px;
    }
    .stButton > button {
        width: 100%;
        border-radius: 12px;
        min-height: 48px;
        font-weight: 600;
        font-size: 16px;
    }
    .app-banner {
        background: linear-gradient(135deg, #1b5e20, #2e7d32);
        color: white;
        padding: 16px 20px;
        border-radius: 14px;
        margin-bottom: 14px;
    }
    .app-banner h2 {
        margin: 0;
        font-size: 1.4rem;
    }
    .app-banner p {
        margin: 4px 0 0 0;
        font-size: 0.9rem;
        opacity: 0.92;
    }
    .card-box {
        background-color: #f8faf8;
        border: 1px solid #dcedc8;
        border-radius: 12px;
        padding: 14px;
        margin-bottom: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

DB_PATH = "irrigation_agent.db"


def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        """
        CREATE TABLE IF NOT EXISTS farmers (
            phone TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            pin TEXT NOT NULL,
            farming_type TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    c.execute(
        """
        CREATE TABLE IF NOT EXISTS advisory_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            farmer_label TEXT,
            farming_type TEXT,
            soil_type TEXT,
            moisture_status TEXT,
            crop_advice TEXT,
            hazard_alert TEXT,
            fertilizer_advice TEXT,
            action_decision TEXT,
            timestamp TEXT
        )
        """
    )
    conn.commit()
    conn.close()


def log_advisory(
    farmer_label,
    farming_type,
    soil_type,
    moisture_status,
    crop_advice,
    hazard_alert,
    fertilizer_advice,
    action_decision,
):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        """
        INSERT INTO advisory_logs (
            farmer_label, farming_type, soil_type, moisture_status,
            crop_advice, hazard_alert, fertilizer_advice, action_decision, timestamp
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            farmer_label,
            farming_type,
            soil_type,
            moisture_status,
            crop_advice,
            hazard_alert,
            fertilizer_advice,
            action_decision,
            datetime.now().strftime("%Y-%m-%d %H:%M"),
        ),
    )
    conn.commit()
    conn.close()


def is_soil_image(pil_img: Image.Image):
    """
    የተነሳው ፎቶ አፈር መሆኑን በቀለም ስብጥር (HSV) ያረጋግጣል።
    (ለጥቁር ዋልካ፣ ቀይ አፈር እና ቡናማ አፈር የተስተካከለ)
    """
    img_rgb = pil_img.convert("RGB").resize((160, 160))
    hsv_arr = np.array(img_rgb.convert("HSV"), dtype=np.float32)

    h = hsv_arr[:, :, 0] * (360.0 / 255.0)  # Hue: 0 - 360
    s = hsv_arr[:, :, 1] / 255.0            # Saturation: 0 - 1
    v = hsv_arr[:, :, 2] / 255.0            # Value (Brightness): 0 - 1

    # 1. አረንጓዴ ቅጠል ወይም ሳር (Green vegetation)
    green_mask = (h >= 65) & (h <= 165) & (s > 0.22) & (v > 0.15)
    # 2. ሰማያዊ ሰማይ ወይም ውሃ (Blue sky/water)
    blue_mask = (h >= 170) & (h <= 260) & (s > 0.20)
    # 3. በጣም ደማቅ ወይም ሰው ሰራሽ ቀለም (Artificial / Neon colors)
    neon_mask = (s > 0.78) & (v > 0.45)
    # 4. በጣም ነጭ ወይም ብርሃን የበዛበት (Overexposed / White paper/wall)
    white_mask = (s < 0.12) & (v > 0.85)

    non_soil_ratio = np.mean(green_mask | blue_mask | neon_mask | white_mask)

    # የአፈር ቀለም ክልል (ቀይ፣ ቡናማ፣ ቢጫማ አፈር ወይም ጥቁር ዋልካ)
    earthy_hue = ((h <= 55) | (h >= 340)) & (s <= 0.78) & (v >= 0.08) & (v <= 0.88)
    dark_walka = (v < 0.35) & (s < 0.45)  # ጥቁር ዋልካ አፈር
    soil_ratio = np.mean(earthy_hue | dark_walka)

    if non_soil_ratio > 0.35 or soil_ratio < 0.50:
        return False, soil_ratio
    return True, soil_ratio


init_db()


@st.cache_resource
def load_ai_core():
    wm = AgroWorldModel()
    agent = SmartIrrigationAgent(wm)
    weather_tool = LiveWeatherTool()
    return wm, agent, weather_tool


world_model, ai_agent, weather_tool = load_ai_core()

if "current_user" not in st.session_state:
    st.session_state.current_user = {"name": "Guest Farmer / እንግዳ ገበሬ", "phone": "Guest"}

# Header + Top Language Selector
top_col1, top_col2 = st.columns([3, 1])
with top_col1:
    st.markdown(
        """
        <div class="app-banner">
            <h2>🌱 Debre Tabor & Fogera Smart Irrigation AI</h2>
            <p>የደብረ ታቦር እና ፎገራ ብልህ የመስኖና የግብርና አማካሪ (Camera + Weather + Utility AI)</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with top_col2:
    lang_mode = st.selectbox(
        "ቋንቋ / Language",
        ["Bilingual (አማርኛ + English)", "አማርኛ ብቻ (Amharic)", "English Only"],
        index=0,
    )

# Fetch Live Weather Automatically
weather_data = weather_tool.fetch_debre_tabor_weather()

# Adaptive Mode Selector: Mobile App First, Full Dashboard & Admin on demand
tab_mobile, tab_dashboard, tab_account = st.tabs([
    "📱 Mobile App (ፈጣን አገልግሎት)",
    "📊 Full Dashboard (ሙሉ ዳሽቦርድ)",
    "👤 Account & Admin (ምዝገባና ባለሙያ)",
])

# ==============================================================================
# TAB 1: MOBILE APP MODE (Direct Access, Touch-Friendly, Camera + AI Advice)
# ==============================================================================
with tab_mobile:
    st.info("📲 **በስልክዎ ልክ እንደ App ለመጠቀም፦** የብራውዘሩን ሦስት ነጥቦች (`⋮`) ነክተው **'Add to Home screen'** ይምረጡ።")

    # Quick Live Weather Strip
    w1, w2, w3 = st.columns(3)
    w1.metric("🌡️ ሙቀት / Temp", f"{weather_data['temp_c']} °C")
    w2.metric("🌧️ የዛሬ ዝናብ / Rain", f"{weather_data['rain_24h_mm']} mm")
    w3.metric("🌦️ የ5 ቀን ዝናብ / 5-Day", f"{weather_data['rain_5d_mm']} mm")

    st.markdown("### 1️⃣ የእርሻ ሁኔታ ይምረጡ (Select Farm Details)")
    m_col1, m_col2, m_col3 = st.columns(3)
    with m_col1:
        farming_type = st.radio(
            "የእርሻ ዓይነት / Farming Type",
            ["Irrigated (መስኖ)", "Rainfed (በዝናብ የሚለማ)"],
            horizontal=False,
        )
    with m_col2:
        crop = st.selectbox(
            "ሰብል / Crop",
            [
                "Onion (ቀይ ሽንኩርት)",
                "Tomato (ቲማቲም)",
                "Potato (ድንች)",
                "Teff (ጤፍ)",
                "Barley (ገብስ)",
                "Maize (በቆሎ)",
                "Rice (ሩዝ)",
                "Chickpea (ሽምብራ)",
            ],
        )
    with m_col3:
        stage = st.selectbox(
            "የእድገት ደረጃ / Growth Stage",
            ["Initial (መጀመሪያ)", "Development (እድገት)", "Mid-Season (አበባ/ፍሬ)", "Late (መድረሻ)"],
            index=2,
        )

    crop_clean = crop.split(" (")[0]
    stage_clean = stage.split(" (")[0]
    is_irrigated = farming_type.startswith("Irrigated")

    st.markdown("### 2️⃣ የአፈር ፎቶ ያንሱ ወይም ይምረጡ (Soil Photo / Manual)")
    input_method = st.radio(
        "መረጃ መስጫ መንገድ / Input Method",
        ["📷 ካሜራ / ፎቶ አንሳ (Camera/Upload)", "🎚️ ያለ ፎቶ በእጅ መሙላት (Manual Quick Input)"],
        horizontal=True,
    )

    soil_type = "Black Vertisol (Walka)"
    est_moisture = 32.0
    retention_factor = 1.15
    uncertain_photo = False

    if input_method.startswith("📷"):
        cam_tab, up_tab = st.tabs(["📸 በስልክ ካሜራ አንሳ (Take Photo)", "🖼️ ከጋለሪ ምረጥ (Upload Image)"])
        img_file = None
        with cam_tab:
            c_img = st.camera_input("የአፈሩን ፎቶ በቅርበት ያንሱ")
            if c_img:
                img_file = c_img
        with up_tab:
            u_img = st.file_uploader("የአፈር ፎቶ ይምረጡ", type=["jpg", "jpeg", "png"])
            if u_img:
                img_file = u_img

        if img_file is not None:
            pil_img = Image.open(img_file)
            st.image(pil_img, caption="የተነሳው የአፈር ፎቶ / Captured Soil Image", width=260)

            valid_soil, soil_conf = is_soil_image(pil_img)

            if not valid_soil:
                st.error(
                    "🚫 **የተሳሳተ ፎቶ (Not a Soil Image):** ያስገቡት ፎቶ አፈር አይመስልም (ቅጠል፣ ሰማይ ወይም ሌላ ነገር ሊሆን ይችላል)። "
                    "እባክዎ የእርሻውን አፈር ብቻ በቅርበት አንስተው እንደገና ይሞክሩ።\n\n"
                    "**Invalid Image:** Please upload a clear close-up photo of bare soil."
                )
                st.stop()

            vision_res = analyze_soil_image(pil_img)
            soil_type = vision_res["soil_type"]
            est_moisture = vision_res["estimated_moisture"]
            retention_factor = vision_res["retention_factor"]
            uncertain_photo = vision_res["uncertain"]

            st.success(f"🔍 **የተለየ የአፈር ዓይነት:** {soil_type} | **የእርጥበት ግምት:** {est_moisture:.0f}%")

            if uncertain_photo:
                st.warning("🤔 **ተጨማሪ ማረጋገጫ (Human-in-the-Loop):** የፎቶው ብርሃን መካከለኛ ስለሆነ እባክዎ ይህንን ይመልሱ፦")
                feel = st.radio(
                    "አፈሩን በእጅዎ ሲነኩት ምን ይመስላል? / How does the soil feel?",
                    [
                        "Dry & Crumbly (ደረቅና የሚፈረፈር)",
                        "Slightly Moist (መካከለኛ እርጥብ)",
                        "Wet & Sticky (በጣም እርጥብና የሚያጣብቅ)",
                    ],
                    horizontal=True,
                )
                if feel.startswith("Dry"):
                    est_moisture = 22.0
                elif feel.startswith("Slightly"):
                    est_moisture = 36.0
                else:
                    est_moisture = 52.0
        else:
            st.caption("ℹ️ ፎቶ ካላነሱ ሲስተሙ ነባሪ የፎገራ ዋልካ አፈር መረጃ ይጠቀማል ወይም ከላይ 'ያለ ፎቶ በእጅ መሙላት' የሚለውን ይምረጡ።")
    else:
        q1, q2 = st.columns(2)
        with q1:
            soil_choice = st.selectbox(
                "የአፈር ዓይነት / Soil Type",
                ["Black Vertisol (Walka / ጥቁር ዋልካ)", "Red Nitisol (ቀይ አፈር)", "Brown Sandy-Loam (ቡናማ አፈር)"],
            )
            if "Black" in soil_choice:
                soil_type, retention_factor = "Black Vertisol (Walka)", 1.15
            elif "Red" in soil_choice:
                soil_type, retention_factor = "Red Nitisol (Loam)", 1.00
            else:
                soil_type, retention_factor = "Brown Sandy-Loam", 0.85
        with q2:
            est_moisture = st.slider("የአፈር እርጥበት መጠን (%) / Soil Moisture %", 10, 65, 28)

    if st.button("🚀 የAI ውሳኔ እና ምክር አግኝ (Get AI Recommendation)", type="primary"):
        state = {
            "moisture": est_moisture,
            "crop": crop_clean,
            "stage": stage_clean,
            "soil_type": soil_type,
            "retention_factor": retention_factor,
            "temp_c": weather_data["temp_c"],
            "humidity": weather_data["humidity"],
            "wind_kmh": weather_data["wind_kmh"],
            "rain_24h_mm": weather_data["rain_24h_mm"],
        }
        decision = ai_agent.decide(state)
        hazards, fert_advice, crop_rec = get_hazards_and_fertilizer(
            soil_type, weather_data["temp_min_c"], weather_data["rain_24h_mm"], weather_data["rain_5d_mm"]
        )

        st.markdown("---")
        st.subheader("✅ የAI ውሳኔ እና ምክር (AI Decision & Advisory)")

        if is_irrigated:
            d1, d2, d3 = st.columns(3)
            d1.metric("💧 ውሳኔ / Action", decision["action"])
            d2.metric("🚿 የውሃ መጠን / Water", f"{decision['water_liters_m2']} L/m²")
            d3.metric("⏱️ የፓምፕ ሰዓት / Duration", f"{decision['pump_minutes']} ደቂቃ / min")
            action_summary = f"{decision['action']} ({decision['water_liters_m2']} L/m²)"
        else:
            if weather_data["rain_5d_mm"] >= 15:
                rainfed_msg = "🌧️ በሚቀጥሉት 5 ቀናት በቂ ዝናብ ስላለ ለመዝራት ተስማሚ ጊዜ ነው።"
                action_summary = "RAINFED: Good Sowing Window"
            else:
                rainfed_msg = "☀️ በሚቀጥሉት 5 ቀናት ዝናቡ አነስተኛ ስለሆነ እርጥበት ጠብቀው ይዝሩ ወይም የውሃ ማቆሪያ ይጠቀሙ።"
                action_summary = "RAINFED: Conserve Moisture / Wait"
            st.success(rainfed_msg)

        # Bilingual Explanation Box
        if lang_mode == "Bilingual (አማርኛ + English)":
            st.info(
                f"**🇪🇹 አማርኛ ማብራሪያ:** {decision['explanation_am']}\n\n"
                f"**🇬🇧 English Explanation:** {decision['explanation_en']}"
            )
        elif lang_mode == "አማርኛ ብቻ (Amharic)":
            st.info(f"**🇪🇹 አማርኛ ማብራሪያ:** {decision['explanation_am']}")
        else:
            st.info(f"**🇬🇧 English Explanation:** {decision['explanation_en']}")

        # Agronomy, Hazards & Fertilizer
        a1, a2, a3 = st.columns(3)
        with a1:
            st.markdown(f"<div class='card-box'><b>🌾 ተስማሚ ሰብሎች (Suitable Crops):</b><br>{crop_rec}</div>", unsafe_allow_html=True)
        with a2:
            st.markdown(f"<div class='card-box'><b>⚠️ የአየር ሁኔታ ማስጠንቀቂያ (Hazards):</b><br>{hazards}</div>", unsafe_allow_html=True)
        with a3:
            st.markdown(f"<div class='card-box'><b>🧪 የማዳበሪያ ምክር (Fertilizer Timing):</b><br>{fert_advice}</div>", unsafe_allow_html=True)

        log_advisory(
            st.session_state.current_user["name"],
            "Irrigated" if is_irrigated else "Rainfed",
            soil_type,
            f"{est_moisture:.0f}%",
            crop_rec,
            hazards,
            fert_advice,
            action_summary,
        )

# ==============================================================================
# TAB 2: FULL DASHBOARD MODE (7-Day Simulation, Utility Comparison, World Model)
# ==============================================================================
with tab_dashboard:
    st.subheader("📊 Full Analytical Dashboard & 7-Day Closed-Loop Simulation")
    st.caption("የRandom Forest ትንበያ እና የUtility Function $U(s,a)$ የ7 ቀን ንጽጽር (AI Agent vs. Static Rule vs. Fixed Timer)")

    sim_col1, sim_col2, sim_col3 = st.columns(3)
    with sim_col1:
        sim_crop = st.selectbox("Simulation Crop", ["Onion", "Tomato", "Potato", "Teff", "Maize", "Rice"], key="sim_crop")
    with sim_col2:
        sim_soil = st.selectbox("Simulation Soil", ["Black Vertisol (Walka)", "Red Nitisol (Loam)", "Brown Sandy-Loam"], key="sim_soil")
    with sim_col3:
        init_m = st.slider("Initial Soil Moisture (%)", 15, 50, 30, key="sim_init_m")

    ret_map = {"Black Vertisol (Walka)": 1.15, "Red Nitisol (Loam)": 1.00, "Brown Sandy-Loam": 0.85}
    ret_val = ret_map[sim_soil]

    # Run 7-day simulation comparing AI Agent, Static Rule, and Fixed Timer
    days = [f"Day {i}" for i in range(1, 8)]
    rain_forecast = [0.0, 0.0, 12.0, 0.0, 0.0, 9.0, 0.0]
    temps = [23.0, 24.5, 19.0, 22.0, 24.0, 20.0, 23.5]

    m_ai, m_rule, m_timer = float(init_m), float(init_m), float(init_m)
    w_ai_list, w_rule_list, w_timer_list = [], [], []
    m_ai_hist, m_rule_hist, m_timer_hist = [], [], []
    action_log = []

    for d_idx in range(7):
        r_mm = rain_forecast[d_idx]
        t_c = temps[d_idx]
        state_d = {
            "moisture": m_ai,
            "crop": sim_crop,
            "stage": "Mid-Season",
            "soil_type": sim_soil,
            "retention_factor": ret_val,
            "temp_c": t_c,
            "humidity": 58.0,
            "wind_kmh": 11.0,
            "rain_24h_mm": r_mm,
        }
        dec = ai_agent.decide(state_d)
        w_ai = dec["water_liters_m2"]
        w_rule = 10.0 if m_rule < 35.0 else 0.0
        w_timer = 12.0 if d_idx % 2 == 0 else 0.0

        et_loss = world_model.predict_et(t_c, 58.0, 11.0, sim_crop, "Mid-Season", ret_val)
        m_ai = max(10.0, min(65.0, m_ai + (w_ai * 0.8) + (r_mm * 0.75) - et_loss))
        m_rule = max(10.0, min(65.0, m_rule + (w_rule * 0.8) + (r_mm * 0.75) - et_loss))
        m_timer = max(10.0, min(65.0, m_timer + (w_timer * 0.8) + (r_mm * 0.75) - et_loss))

        w_ai_list.append(w_ai)
        w_rule_list.append(w_rule)
        w_timer_list.append(w_timer)
        m_ai_hist.append(round(m_ai, 1))
        m_rule_hist.append(round(m_rule, 1))
        m_timer_hist.append(round(m_timer, 1))
        action_log.append({
            "Day": days[d_idx],
            "Temp (°C)": t_c,
            "Rain (mm)": r_mm,
            "AI Action": dec["action"],
            "AI Water (L/m²)": w_ai,
            "Rule Water (L/m²)": w_rule,
            "Timer Water (L/m²)": w_timer,
            "AI Moisture (%)": round(m_ai, 1),
        })

    tot_ai = sum(w_ai_list) * 100
    tot_rule = sum(w_rule_list) * 100
    tot_timer = sum(w_timer_list) * 100
    saved_vs_rule = ((tot_rule - tot_ai) / tot_rule * 100) if tot_rule > 0 else 0.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("🤖 AI Agent Water (100m²)", f"{tot_ai:.0f} L")
    k2.metric("📏 Static Rule Water", f"{tot_rule:.0f} L")
    k3.metric("⏱️ Fixed Timer Water", f"{tot_timer:.0f} L")
    k4.metric("💧 Water Saved vs. Rule", f"{saved_vs_rule:.1f}%")

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("**Soil Moisture Trajectory (%) Over 7 Days**")
        df_m = pd.DataFrame({
            "Day": days,
            "AI Agent (%)": m_ai_hist,
            "Static Rule (%)": m_rule_hist,
            "Fixed Timer (%)": m_timer_hist,
        }).set_index("Day")
        st.line_chart(df_m)
    with c_right:
        st.markdown("**Daily Water Applied (L/m²)**")
        df_w = pd.DataFrame({
            "Day": days,
            "AI Agent": w_ai_list,
            "Static Rule": w_rule_list,
            "Fixed Timer": w_timer_list,
        }).set_index("Day")
        st.bar_chart(df_w)

    st.markdown("**Detailed 7-Day Decision Table**")
    st.dataframe(pd.DataFrame(action_log), use_container_width=True)

# ==============================================================================
# TAB 3: OPTIONAL ACCOUNT & AGRONOMIST ADMIN DASHBOARD
# ==============================================================================
with tab_account:
    acc_col1, acc_col2 = st.columns(2)

    with acc_col1:
        st.subheader("👨‍🌾 Optional Farmer Registration / Login")
        st.caption(f"አሁን የገቡት በ፦ **{st.session_state.current_user['name']}**")
        auth_mode = st.radio("ምርጫ / Mode", ["Login (መግቢያ)", "Sign Up (አዲስ ምዝገባ)"], horizontal=True)

        if auth_mode.startswith("Sign Up"):
            new_name = st.text_input("ሙሉ ስም / Full Name")
            new_phone = st.text_input("ስልክ ቁጥር / Phone Number")
            new_pin = st.text_input("ባለ 4-አሃዝ ሚስጥር ቁጥር / 4-Digit PIN", type="password", max_chars=4)
            new_ftype = st.selectbox("የእርሻ ዓይነት / Farming Type", ["Irrigated", "Rainfed"])
            if st.button("መዝግብ / Register"):
                if new_name and new_phone and len(new_pin) == 4:
                    conn = sqlite3.connect(DB_PATH)
                    c = conn.cursor()
                    try:
                        c.execute(
                            "INSERT INTO farmers VALUES (?, ?, ?, ?, ?)",
                            (new_phone, new_name, new_pin, new_ftype, datetime.now().strftime("%Y-%m-%d")),
                        )
                        conn.commit()
                        st.session_state.current_user = {"name": new_name, "phone": new_phone}
                        st.success(f"እንኳን ደህና መጡ {new_name}! ምዝገባው ተሳክቷል።")
                    except sqlite3.IntegrityError:
                        st.error("ይህ ስልክ ቁጥር ቀድሞ ተመዝግቧል።")
                    finally:
                        conn.close()
                else:
                    st.warning("እባክዎ ስም፣ ስልክ እና ባለ 4-አሃዝ PIN በትክክል ያስገቡ።")
        else:
            log_phone = st.text_input("ስልክ ቁጥር / Phone")
            log_pin = st.text_input("PIN", type="password", max_chars=4)
            if st.button("ግባ / Login"):
                conn = sqlite3.connect(DB_PATH)
                c = conn.cursor()
                c.execute("SELECT name, phone FROM farmers WHERE phone=? AND pin=?", (log_phone, log_pin))
                row = c.fetchone()
                conn.close()
                if row:
                    st.session_state.current_user = {"name": row[0], "phone": row[1]}
                    st.success(f"እንኳን ደህና መጡ {row[0]}!")
                else:
                    st.error("የተሳሳተ ስልክ ቁጥር ወይም PIN።")

    with acc_col2:
        st.subheader("🛡️ Agronomist / Admin Monitoring Dashboard")
        admin_pass = st.text_input("Admin Password (ነባሪ: admin123)", type="password")
        if admin_pass == "admin123":
            conn = sqlite3.connect(DB_PATH)
            df_logs = pd.read_sql_query("SELECT * FROM advisory_logs ORDER BY id DESC LIMIT 50", conn)
            df_farmers = pd.read_sql_query("SELECT phone, name, farming_type, created_at FROM farmers", conn)
            conn.close()

            st.markdown("**Recent AI Advisory Logs (የውሳኔ ታሪክ)**")
            st.dataframe(df_logs, use_container_width=True)
            st.markdown("**Registered Farmers (የተመዘገቡ ገበሬዎች)**")
            st.dataframe(df_farmers, use_container_width=True)
        elif admin_pass:
            st.error("የተሳሳተ የAdmin ይለፍ ቃል።")

import numpy as np
import pandas as pd
import requests
from PIL import Image
from dataclasses import dataclass
from typing import Dict, Tuple
from sklearn.ensemble import RandomForestRegressor

CROP_PROFILES = {
    "Onion (Fogera Dry-Season)": {"kc": {"Initial": 0.70, "Development": 0.90, "Mid-Season": 1.05, "Late-Season": 0.85}, "theta_min": 28.0, "theta_opt": 38.0, "theta_max": 48.0},
    "Tomato (Irrigated Plot)":   {"kc": {"Initial": 0.60, "Development": 0.85, "Mid-Season": 1.15, "Late-Season": 0.80}, "theta_min": 30.0, "theta_opt": 40.0, "theta_max": 50.0},
    "Rice (Lowland Paddy)":      {"kc": {"Initial": 1.05, "Development": 1.10, "Mid-Season": 1.20, "Late-Season": 0.90}, "theta_min": 45.0, "theta_opt": 58.0, "theta_max": 70.0},
    "Maize (Highland)":          {"kc": {"Initial": 0.55, "Development": 0.85, "Mid-Season": 1.15, "Late-Season": 0.70}, "theta_min": 26.0, "theta_opt": 36.0, "theta_max": 46.0},
    "Teff / Barley (Highland)":  {"kc": {"Initial": 0.50, "Development": 0.80, "Mid-Season": 1.05, "Late-Season": 0.65}, "theta_min": 25.0, "theta_opt": 35.0, "theta_max": 45.0},
    "Potato (Debre Tabor)":      {"kc": {"Initial": 0.50, "Development": 0.85, "Mid-Season": 1.15, "Late-Season": 0.75}, "theta_min": 30.0, "theta_opt": 42.0, "theta_max": 52.0},
}

SOIL_RETENTION = {
    "black": {"label_en": "Black / Vertisol Soil (Walka / Clay)", "label_am": "ጥቁር / ዋልካ አፈር (Vertisol)", "factor": 1.15},
    "red":   {"label_en": "Red Soil (Nitisol / Loam)", "label_am": "ቀይ አፈር (Nitisol / ለም)", "factor": 1.00},
    "brown": {"label_en": "Brown / Sandy-Loam Soil", "label_am": "ቡናማ / አሸዋማ-ለም አፈር", "factor": 0.85},
}

ACTIONS = {
    "NO_IRRIGATE (0 min)": 0.0,
    "DELAY_RAIN_EXPECTED (0 min)": 0.0,
    "LIGHT_IRRIGATE (5 L/m² | 10 min)": 5.0,
    "MODERATE_IRRIGATE (12 L/m² | 20 min)": 12.0,
    "DEEP_IRRIGATE (20 L/m² | 30 min)": 20.0,
}

@dataclass
class FieldPercept:
    soil_moisture: float
    temp_c: float
    humidity_pct: float
    wind_ms: float
    rain_forecast_mm: float
    rain_prob_pct: float
    rain_5d_mm: float
    min_temp_c: float
    max_temp_c: float
    crop: str
    stage: str
    soil_key: str
    farming_mode: str

def analyze_soil_photo(img: Image.Image) -> Dict:
    small = img.resize((120, 120)).convert("RGB")
    arr = np.array(small, dtype=float)
    r, g, b = arr[:, :, 0].mean(), arr[:, :, 1].mean(), arr[:, :, 2].mean()
    brightness = (r + g + b) / 3.0

    if r > g + 14 and r > b + 18:
        soil_key = "red"
        crops_en = "Maize, Potato, Barley, Wheat, Onion, Cabbage"
        crops_am = "በቆሎ፣ ድንች፣ ገብስ፣ ስንዴ፣ ሽንኩርት፣ ጥቅል ጎመን"
    elif brightness < 95:
        soil_key = "black"
        crops_en = "Teff, Chickpea, Durum Wheat, Lentil, Rice"
        crops_am = "ጤፍ፣ ሽምብራ፣ ስንዴ፣ ምስር፣ ሩዝ"
    else:
        soil_key = "brown"
        crops_en = "Teff, Barley, Garlic, Carrot, Field Pea"
        crops_am = "ጤፍ፣ ገብስ፣ ነጭ ሽንኩርት፣ ካሮት፣ አተር"

    if brightness < 72:
        moist_en, moist_am, est_moisture, uncertain = "Moist / Wet", "እርጥብ (Wet)", 50.0, False
    elif brightness > 148:
        moist_en, moist_am, est_moisture, uncertain = "Dry", "ደረቅ (Dry)", 24.0, False
    else:
        moist_en, moist_am, est_moisture, uncertain = "Moderate / Needs Confirmation", "መካከለኛ / ማረጋገጫ ያስፈልገዋል", 34.0, True

    return {
        "soil_key": soil_key,
        "soil_en": SOIL_RETENTION[soil_key]["label_en"],
        "soil_am": SOIL_RETENTION[soil_key]["label_am"],
        "crops_en": crops_en,
        "crops_am": crops_am,
        "moist_en": moist_en,
        "moist_am": moist_am,
        "est_moisture": est_moisture,
        "uncertain": uncertain,
        "brightness": round(brightness, 1),
    }

class AgroWorldModel:
    """Random Forest World Model predicting 24h evapotranspiration moisture loss."""
    def __init__(self):
        self.model = RandomForestRegressor(n_estimators=80, random_state=42)
        self._train()

    def _train(self):
        rng = np.random.default_rng(42)
        n = 1200
        temp = rng.uniform(10.0, 34.0, n)
        hum = rng.uniform(25.0, 92.0, n)
        wind = rng.uniform(0.5, 5.5, n)
        kc = rng.uniform(0.50, 1.20, n)
        soil_f = rng.choice([0.85, 1.00, 1.15], n)
        et_drop = ((0.22 * temp - 0.05 * hum + 0.45 * wind) * kc) / soil_f
        et_drop = np.clip(et_drop + rng.normal(0, 0.35, n), 0.8, 12.0)
        X = np.column_stack([temp, hum, wind, kc, soil_f])
        self.model.fit(X, et_drop)

    def predict_depletion(self, p: FieldPercept) -> float:
        kc = CROP_PROFILES[p.crop]["kc"][p.stage]
        soil_f = SOIL_RETENTION[p.soil_key]["factor"]
        X = np.array([[p.temp_c, p.humidity_pct, p.wind_ms, kc, soil_f]])
        return float(self.model.predict(X)[0])

class LiveWeatherTool:
    """Open-Meteo REST API Sensor for Debre Tabor & Fogera (11.85°N, 38.01°E)."""
    @staticmethod
    def fetch_forecast(lat: float = 11.85, lon: float = 38.01) -> Dict:
        url = (
            f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
            "&current=temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation"
            "&daily=precipitation_sum,precipitation_probability_max,temperature_2m_min,temperature_2m_max"
            "&forecast_days=5&timezone=auto"
        )
        try:
            data = requests.get(url, timeout=5).json()
            curr = data["current"]
            daily = data["daily"]
            return {
                "source": "Open-Meteo Live API (Debre Tabor / Fogera)",
                "temp_c": float(curr["temperature_2m"]),
                "humidity_pct": float(curr["relative_humidity_2m"]),
                "wind_ms": round(float(curr["wind_speed_10m"]) / 3.6, 2),
                "rain_now_mm": float(curr.get("precipitation", 0.0)),
                "rain_forecast_mm": float(daily["precipitation_sum"][0]),
                "rain_prob_pct": float(daily["precipitation_probability_max"][0]),
                "rain_5d_mm": round(float(sum(daily["precipitation_sum"])), 1),
                "min_temp_c": float(min(daily["temperature_2m_min"])),
                "max_temp_c": float(max(daily["temperature_2m_max"])),
            }
        except Exception:
            return {
                "source": "Offline Baseline Telemetry (Debre Tabor)",
                "temp_c": 19.5,
                "humidity_pct": 62.0,
                "wind_ms": 2.0,
                "rain_now_mm": 0.0,
                "rain_forecast_mm": 0.0,
                "rain_prob_pct": 15.0,
                "rain_5d_mm": 12.0,
                "min_temp_c": 6.5,
                "max_temp_c": 23.0,
            }

class HybridSmartIrrigationAgent:
    """Autonomous Model-Based & Utility-Based Rational AI Agent."""
    def __init__(self):
        self.world_model = AgroWorldModel()

    def decide(self, p: FieldPercept) -> Tuple[str, pd.DataFrame, Dict]:
        profile = CROP_PROFILES[p.crop]
        t_min, t_opt, t_max = profile["theta_min"], profile["theta_opt"], profile["theta_max"]
        et_drop = self.world_model.predict_depletion(p)
        eff_rain = p.rain_forecast_mm * (p.rain_prob_pct / 100.0) * 0.75

        rows = []
        for act_name, liters in ACTIONS.items():
            if act_name.startswith("DELAY_RAIN") and (p.rain_forecast_mm < 4.0 or p.rain_prob_pct < 50.0):
                continue
            if act_name.startswith("NO_IRRIGATE") and (p.rain_forecast_mm >= 4.0 and p.rain_prob_pct >= 50.0 and p.soil_moisture < t_opt):
                continue

            theta_next = np.clip(p.soil_moisture + (liters * 0.65) + eff_rain - et_drop, 5.0, 80.0)
            health = 100.0 - 3.2 * abs(theta_next - t_opt)
            water_cost = 1.15 * liters
            rain_pen = 3.5 * liters * (p.rain_prob_pct / 100.0) if (p.rain_forecast_mm >= 4.0 and liters > 0) else 0.0
            stress_pen = 6.5 * max(0.0, t_min - theta_next) ** 1.4
            log_pen = 4.0 * max(0.0, theta_next - t_max)
            utility = round(health - water_cost - rain_pen - stress_pen - log_pen, 2)

            rows.append({
                "Action": act_name,
                "Water (L/m²)": liters,
                "Next Moisture (%)": round(theta_next, 1),
                "Health Score": round(health, 1),
                "Rain Penalty": round(rain_pen, 1),
                "Stress Penalty": round(stress_pen, 1),
                "Utility U(s,a)": utility,
            })

        df_eval = pd.DataFrame(rows).sort_values(by="Utility U(s,a)", ascending=False).reset_index(drop=True)
        best_action = df_eval.iloc[0]["Action"]
        liters = df_eval.iloc[0]["Water (L/m²)"]
        next_m = df_eval.iloc[0]["Next Moisture (%)"]

        hazards_en, hazards_am, fert_en, fert_am = self._hazards_and_fertilizer(p)

        if p.farming_mode == "Rainfed":
            if p.rain_5d_mm >= 20.0 and p.soil_moisture >= t_min:
                best_action = "RAINFED: OPTIMAL SOWING WINDOW"
                en = f"Rainfed Mode: Soil moisture ({p.soil_moisture:.1f}%) and 5-day rain ({p.rain_5d_mm} mm) support immediate sowing with drainage furrows."
                am = f"የዝናብ እርሻ፦ የአፈር እርጥበት ({p.soil_moisture:.1f}%) እና የ5 ቀን ዝናብ ({p.rain_5d_mm} ሚ.ሜ) ለመዝራት ተስማሚ ነው፤ የውሃ ማፋሰሻ ቦይ ያዘጋጁ።"
            elif p.rain_5d_mm < 10.0 and p.soil_moisture < t_min:
                best_action = "RAINFED: DELAY SOWING / HARVEST WATER"
                en = f"Rainfed Mode: Soil is dry ({p.soil_moisture:.1f}%) and 5-day rain is low ({p.rain_5d_mm} mm). Delay planting and conserve moisture with mulch."
                am = f"የዝናብ እርሻ፦ አፈሩ ደረቅ ስለሆነ ({p.soil_moisture:.1f}%) እና በቂ ዝናብ ስለሌለ ({p.rain_5d_mm} ሚ.ሜ) መዝራት ያዘግዩ፤ ጉዝጓዝ ያድርጉ።"
            else:
                best_action = "RAINFED: MONITOR & CONSERVE MOISTURE"
                en = f"Rainfed Mode: Moderate moisture ({p.soil_moisture:.1f}%) with {p.rain_5d_mm} mm 5-day rain forecast. Maintain soil cover and weed control."
                am = f"የዝናብ እርሻ፦ መካከለኛ እርጥበት ({p.soil_moisture:.1f}%) እና {p.rain_5d_mm} ሚ.ሜ የ5 ቀን ዝናብ ይጠበቃል፤ አረም ይንቀሉ።"
        else:
            if best_action.startswith("DELAY_RAIN"):
                en = f"Moisture ({p.soil_moisture:.1f}%) is below optimal ({t_opt:.0f}%), but {p.rain_forecast_mm:.1f} mm rain ({p.rain_prob_pct:.0f}% prob) is expected. Agent delays irrigation to save water (projected {next_m:.1f}%)."
                am = f"የአፈር እርጥበት ({p.soil_moisture:.1f}%) ዝቅተኛ ቢሆንም {p.rain_forecast_mm:.1f} ሚ.ሜ ዝናብ ({p.rain_prob_pct:.0f}% ዕድል) ስለሚጠበቅ ውሃ ላለማባከን መስኖ ዘግይቷል (የነገ ትንበያ: {next_m:.1f}%)።"
            elif liters > 0:
                en = f"With {et_drop:.1f}% predicted ET loss and low rain chance ({p.rain_prob_pct:.0f}%), Agent selects {best_action} to restore moisture to {next_m:.1f}%."
                am = f"በትነት ({et_drop:.1f}%) ምክንያት እርጥበት እንዳይቀንስና በቂ ዝናብ ስለሌለ፣ Agent-ኡ {best_action} እንዲተገበር ወስኗል (የነገ ትንበያ: {next_m:.1f}%)።"
            else:
                en = f"Soil moisture ({p.soil_moisture:.1f}%) stays safe even after {et_drop:.1f}% predicted ET loss. Agent chooses NO_IRRIGATE to conserve 100% water."
                am = f"የአፈር እርጥበት ({p.soil_moisture:.1f}%) የነገውን ትነት ({et_drop:.1f}%) ከቀነስን በኋላም በቂ ስለሆነ ምንም ውሃ ማጠጣት አያስፈልግም።"

        xai = {
            "en": en,
            "am": am,
            "et_drop": round(et_drop, 2),
            "hazards_en": hazards_en,
            "hazards_am": hazards_am,
            "fert_en": fert_en,
            "fert_am": fert_am,
        }
        return best_action, df_eval, xai

    def _hazards_and_fertilizer(self, p: FieldPercept) -> Tuple[str, str, str, str]:
        h_en, h_am = [], []
        if p.min_temp_c <= 4.0:
            h_en.append(f"Frost Risk (Min {p.min_temp_c}°C): Mulch seedlings/potatoes or water lightly in the evening.")
            h_am.append(f"የውርጭ ስጋት ({p.min_temp_c}°C)፦ ችግኞችን/ድንችን በጭድ ይሸፍኑ።")
        if p.rain_forecast_mm >= 15.0 or p.rain_5d_mm >= 60.0:
            h_en.append(f"Heavy Rain / Waterlogging Risk (5-day {p.rain_5d_mm} mm): Clear drainage channels.")
            h_am.append(f"የከባድ ዝናብ/ጎርፍ ስጋት ({p.rain_5d_mm} ሚ.ሜ)፦ የውሃ ማፋሰሻ ቦይ ይጥረጉ።")
        if p.max_temp_c >= 28.0 and p.rain_5d_mm < 5.0:
            h_en.append(f"Heat / Dry Spell Alert (Max {p.max_temp_c}°C): Apply mulch and irrigate early morning/evening.")
            h_am.append(f"የሙቀት/ድርቅ ስጋት ({p.max_temp_c}°C)፦ ጉዝጓዝ ያድርጉ፤ ጠዋት ወይም ማታ ያጠጡ።")
        if not h_en:
            h_en.append("No severe weather hazard detected.")
            h_am.append("ምንም ከባድ የተፈጥሮ አደጋ አልተተነበየም።")

        if p.rain_forecast_mm >= 5.0 or p.rain_5d_mm >= 45.0:
            f_en = "Delay UREA top-dressing until heavy rain passes to prevent nutrient runoff."
            f_am = "ከባድ ዝናብ ስለሚጠበቅ ዩሪያ (UREA) ማዳበሪያ ታጥቦ እንዳይሄድ መጨመርን ያዘግዩ።"
        elif p.soil_moisture < 28.0 and p.farming_mode == "Rainfed":
            f_en = "Soil is dry under rainfed mode: wait for rainfall before applying fertilizer."
            f_am = "አፈሩ ደረቅ ስለሆነ ማዳበሪያ ከመጨመርዎ በፊት ዝናብ ይጠብቁ።"
        else:
            f_en = "Apply fertilizer in split doses while soil is moderately moist."
            f_am = "አፈሩ መካከለኛ እርጥበት ሲኖረው ማዳበሪያን ከፋፍለው ይስጡ።"

        if p.soil_key == "red":
            f_en += " Red Nitisol may be acidic—add agricultural lime and compost."
            f_am += " ቀይ አፈር ኮምጣጣ ሊሆን ስለሚችል ኖራ እና ፍግ ይጠቀሙ።"
        elif p.soil_key == "black":
            f_en += " Black Vertisol holds water—ensure proper drainage."
            f_am += " ዋልካ አፈር ውሃ ስለሚይዝ ቦይ ያውጡ።"

        return " | ".join(h_en), " | ".join(h_am), f_en, f_am

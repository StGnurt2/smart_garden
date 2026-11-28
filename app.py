import json
import os
import threading
import unicodedata
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "plants_data.json")
state_lock = threading.Lock()


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFD", text or "")
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.replace("đ", "d").replace("Đ", "D")
    return " ".join(text.lower().strip().split())


def safe_int(value, default: int) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def safe_float(value, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def load_plants_data() -> dict:
    if not os.path.exists(DATA_FILE):
        return {}
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
        return data if isinstance(data, dict) else {}


def save_plants_data(data: dict) -> None:
    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def infer_plant_thresholds(raw_name: str, plants_db: dict) -> dict:
    clean_name = " ".join((raw_name or "").strip().split())
    norm_input = normalize_text(clean_name)

    for key, item in plants_db.items():
        norm_key = normalize_text(key)
        norm_disp = normalize_text(item.get("display_name", ""))
        if norm_input and (
            norm_input == norm_key
            or norm_input == norm_disp
            or (len(norm_key) >= 3 and norm_key in norm_input)
            or (len(norm_input) >= 3 and norm_input in norm_key)
            or (len(norm_input) >= 3 and norm_input in norm_disp)
        ):
            return {
                "plant_name": item.get("display_name", clean_name),
                "category": item.get("category", "Đã có trong file"),
                "min_soil": safe_int(item.get("min_soil"), 40),
                "target_soil": safe_int(item.get("target_soil"), 60),
                "max_temp": safe_float(item.get("max_temp"), 30.0),
                "target_temp": safe_float(item.get("target_temp"), 27.0),
                "note": item.get("note", "Lấy trực tiếp từ bộ dữ liệu cây trồng."),
            }

    if any(w in norm_input for w in ["sen da", "xuong rong", "nha dam", "sa mac", "thach ngoc"]):
        return {
            "plant_name": clean_name or "Cây chịu hạn",
            "category": "AI suy luận (Chịu hạn)",
            "min_soil": 18,
            "target_soil": 28,
            "max_temp": 34.0,
            "target_temp": 30.0,
            "note": "Suy luận tự động cho nhóm cây chịu hạn/mọng nước.",
        }

    if any(w in norm_input for w in ["rau", "xa lach", "mong toi", "ngop", "cai", "rau ma"]):
        return {
            "plant_name": clean_name or "Rau ăn lá",
            "category": "AI suy luận (Rau ăn lá)",
            "min_soil": 55,
            "target_soil": 75,
            "max_temp": 29.0,
            "target_temp": 26.0,
            "note": "Suy luận tự động cho nhóm rau xanh cần ẩm và mát.",
        }

    if any(w in norm_input for w in ["hoa", "lan", "hong", "cuc", "cam tu cau", "mai"]):
        return {
            "plant_name": clean_name or "Cây hoa",
            "category": "AI suy luận (Cây hoa)",
            "min_soil": 45,
            "target_soil": 65,
            "max_temp": 28.0,
            "target_temp": 25.0,
            "note": "Suy luận tự động cho nhóm cây hoa cảnh.",
        }

    return {
        "plant_name": clean_name or "Cây tổng hợp",
        "category": "AI suy luận (Mặc định)",
        "min_soil": 40,
        "target_soil": 60,
        "max_temp": 30.0,
        "target_temp": 27.0,
        "note": "Ngưỡng cân bằng mặc định cho cây chưa có trong file.",
    }


with state_lock:
    plants_db = load_plants_data()
    current_config = {
        "plant_name": "Húng quế / Rau thơm",
        "category": "Rau thơm",
        "min_soil": 45,
        "target_soil": 65,
        "max_temp": 30.0,
        "target_temp": 27.0,
        "note": "Giữ ẩm vừa phải, thoáng khí.",
    }
    latest_telemetry = {
        "soil_pct": 0.0,
        "temp_c": 0.0,
        "pump_on": False,
        "fan_on": False,
    }


@app.get("/")
def index():
    with state_lock:
        return render_template(
            "index.html",
            plants=dict(plants_db),
            cfg=dict(current_config),
            tel=dict(latest_telemetry),
        )


@app.post("/select-plant")
def select_plant():
    global current_config
    plant_name = request.form.get("plant_name", "")
    with state_lock:
        current_config = infer_plant_thresholds(plant_name, plants_db)
        return render_template(
            "index.html",
            plants=dict(plants_db),
            cfg=dict(current_config),
            tel=dict(latest_telemetry),
        )


@app.post("/save-custom")
def save_custom():
    global current_config
    with state_lock:
        min_soil = safe_int(request.form.get("min_soil"), current_config["min_soil"])
        target_soil = safe_int(request.form.get("target_soil"), current_config["target_soil"])
        max_temp = safe_float(request.form.get("max_temp"), current_config["max_temp"])
        target_temp = safe_float(request.form.get("target_temp"), current_config["target_temp"])

        min_soil = max(0, min(95, min_soil))
        target_soil = max(0, min(100, target_soil))
        if target_soil <= min_soil:
            target_soil = min(100, min_soil + 10)
        if target_temp >= max_temp:
            target_temp = round(max_temp - 2.0, 1)

        current_config["min_soil"] = min_soil
        current_config["target_soil"] = target_soil
        current_config["max_temp"] = max_temp
        current_config["target_temp"] = target_temp
        current_config["note"] = "Đã chỉnh ngưỡng thủ công trên giao diện."

        key = normalize_text(current_config["plant_name"]) or "cay_tuy_chinh"
        plants_db[key] = {
            "display_name": current_config["plant_name"],
            "category": current_config["category"],
            "min_soil": min_soil,
            "target_soil": target_soil,
            "max_temp": max_temp,
            "target_temp": target_temp,
            "note": current_config["note"],
        }
        save_plants_data(plants_db)

        return render_template(
            "index.html",
            plants=dict(plants_db),
            cfg=dict(current_config),
            tel=dict(latest_telemetry),
        )


@app.get("/api/config")
def api_config():
    with state_lock:
        return jsonify(dict(current_config))


@app.post("/api/telemetry")
def api_telemetry():
    global latest_telemetry
    data = request.get_json(silent=True) or {}
    with state_lock:
        latest_telemetry = {
            "soil_pct": round(safe_float(data.get("soil_pct"), latest_telemetry["soil_pct"]), 1),
            "temp_c": round(safe_float(data.get("temp_c"), latest_telemetry["temp_c"]), 1),
            "pump_on": bool(data.get("pump_on", latest_telemetry["pump_on"])),
            "fan_on": bool(data.get("fan_on", latest_telemetry["fan_on"])),
        }
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
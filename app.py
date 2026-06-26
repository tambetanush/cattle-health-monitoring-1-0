import base64
import csv
import math
import os
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

# Reconfigure stdout/stderr to use UTF-8 to prevent encoding crashes on Windows consoles
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass
if sys.stderr and hasattr(sys.stderr, 'reconfigure'):
    try:
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

import requests as http_requests
from flask import (Flask, flash, jsonify, redirect, render_template, request,
                   url_for)
from flask_apscheduler import APScheduler
from flask_cors import CORS

from models import DashboardSnapshot, PredictionHistory, RawCattleData, db

# =====================================================
# ✅ APP + CONFIG
# =====================================================
app = Flask(__name__)
app.secret_key = "super-secret-cattle-key"
CORS(app, resources={r"/*": {"origins": "*"}})

app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///db.sqlite3"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.config["SCHEDULER_API_ENABLED"] = True
app.config["MAX_CONTENT_LENGTH"] = 500 * \
    1024 * 1024  # 500 MB (for video uploads)

db.init_app(app)

scheduler = APScheduler()
scheduler.init_app(app)
scheduler.start()

# =====================================================
# ✅ DIRECTORIES
# =====================================================
MODELS_DIR = Path("models")
VIDEOS_DIR = Path("videos")
UPLOADS_DIR = Path("uploads") / "images"

VIDEOS_DIR.mkdir(exist_ok=True)
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

# =====================================================
# ✅ GOOGLE SHEET CONFIG
# =====================================================
# Set your deployed AppScript Web App URL here or via env variable.
# The AppScript should accept ?cowId=XXX and return a JSON array of readings.
GOOGLE_SHEET_URL = os.environ.get(
    "GOOGLE_SHEET_URL",
    "https://script.google.com/macros/s/AKfycbxRr256sXYJRX2ga1QDdA1OYkq2VEQ2GoEMRZ-QWTtx8iCbQPWd6qNSbMp8z-HTk9MD/exec",
).strip()

# =====================================================
# ✅ ML MODEL LOADING
# =====================================================

# --- Google Colab Configuration & Connection helpers ---
COLAB_URL_FILE = Path("instance/colab_url.txt")


def get_colab_url():
    if COLAB_URL_FILE.exists():
        try:
            return COLAB_URL_FILE.read_text(encoding="utf-8").strip()
        except Exception:
            pass
    return os.environ.get(
        "COLAB_YOLO_URL", "https://unable-embargo-aspire.ngrok-free.dev"
    ).strip().rstrip("/")


def check_colab_health(url):
    try:
        resp = http_requests.get(
            f"{url}/",
            headers={"ngrok-skip-browser-warning": "any"},
            timeout=5
        )
        if resp.status_code == 200:
            return resp.json()
    except Exception as e:
        print(f"⚠️ Colab health check failed for {url}: {e}")
    return None


# Since ML is offloaded to Colab, we treat them as available by default
YOLO_AVAILABLE = True
MODEL_AVAILABLE = True

IMAGE_COLS_CALF = ["mouth", "hoof", "udder", "body"]
IMAGE_COLS_COW = ["eye", "body", "hoof", "udder", "mouth"]

# =====================================================
# ✅ AUTO CSV IMPORT (ONLY IF RAW TABLE IS EMPTY)
# =====================================================


def auto_import_csv_if_empty():
    with app.app_context():
        # Clear existing data if it's outdated or old
        total_count = RawCattleData.query.count()
        if total_count >= 20000:
            print(
                "✅ Raw data with separate calf/cow CSVs already exists. Skipping CSV import.")
            return

        print("⚡ Resetting raw data tables for new CSV imports...")
        try:
            # Delete old records to force fresh import with separate CSVs
            db.session.query(RawCattleData).delete()
            db.session.query(DashboardSnapshot).delete()
            db.session.commit()
        except Exception as delete_err:
            db.session.rollback()
            print("⚠️ Delete failed (perhaps tables do not exist yet):", delete_err)

        print(
            "⚡ Importing calf_health_readings.csv & synthetic_cattle_health_sensor.csv...")
        records = []

        # Helper to parse fields that could be empty / none
        def safe_float(val):
            if val is None or val.strip() == "":
                return None
            try:
                return float(val)
            except ValueError:
                return None

        # 1. Import Calf Data
        if os.path.exists("calf_health_readings.csv"):
            try:
                with open("calf_health_readings.csv", "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        records.append(RawCattleData(
                            timestamp=datetime.strptime(
                                row["Timestamp"], "%Y-%m-%d %H:%M:%S"),
                            cow_id=row["Calf_ID"],
                            animal_type="calf",
                            temperature=float(row["Temperature (Celcius)"]),
                            heart_rate=float(row["Heart_rate (BPM)"]),
                            x_acc=safe_float(
                                row.get("X_acceleration (M/s^2)")),
                            y_acc=safe_float(
                                row.get("Y_acceleration (M/s^2)")),
                            z_acc=safe_float(
                                row.get("Z_acceleration (M/s^2)")),
                            spo2=safe_float(row.get("SpO2 (%)")),
                            health_condition=row["Health Condition"],
                        ))
            except Exception as e:
                print("❌ CALF CSV IMPORT FAILED:", e)
        else:
            print("⚠️ calf_health_readings.csv not found")

        # 2. Import Cow Data
        if os.path.exists("synthetic_cattle_health_sensor.csv"):
            try:
                with open("synthetic_cattle_health_sensor.csv", "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        records.append(RawCattleData(
                            timestamp=datetime.strptime(
                                row["Timestamp"], "%Y-%m-%d %H:%M:%S"),
                            cow_id=row["Cow_ID"],
                            animal_type="cow",
                            temperature=float(row["Temperature (Celcius)"]),
                            heart_rate=float(row["Heart_rate (BPM)"]),
                            x_acc=safe_float(
                                row.get("X_acceleration (M/s^2)")),
                            y_acc=safe_float(
                                row.get("Y_acceleration (M/s^2)")),
                            z_acc=safe_float(
                                row.get("Z_acceleration (M/s^2)")),
                            spo2=safe_float(row.get("SpO2 (%)")),
                            health_condition=row["Health Condition"],
                        ))
            except Exception as e:
                print("❌ COW CSV IMPORT FAILED:", e)
        else:
            print("⚠️ synthetic_cattle_health_sensor.csv not found")

        # Bulk save
        if records:
            try:
                db.session.bulk_save_objects(records)
                db.session.commit()
                print(f"✅ Imported {len(records)} records successfully")
            except Exception as e:
                db.session.rollback()
                print("❌ BULK INSERT FAILED:", e)

# =====================================================
# ✅ SNAPSHOT BUILDER
# =====================================================


def build_dashboard_snapshot():
    with app.app_context():
        records = RawCattleData.query.all()
        if not records:
            print("⚠️ No raw data found. Snapshot not built.")
            return None

        for a_type in ["cow", "calf"]:
            a_records = [r for r in records if r.animal_type == a_type]
            if not a_records:
                continue

            # Get the latest reading for each cow_id to determine current health status
            cow_stats = {}
            sorted_records = sorted(a_records, key=lambda r: r.timestamp)
            for r in sorted_records:
                cow_stats[r.cow_id] = r.health_condition

            healthy_cows = sum(1 for cond in cow_stats.values()
                               if cond.lower() == "healthy")
            unhealthy_cows = sum(
                1 for cond in cow_stats.values() if cond.lower() != "healthy")
            total_cows = healthy_cows + unhealthy_cows

            monthly_health = defaultdict(
                lambda: {"total": 0, "healthy": 0, "unhealthy": 0})
            monthly_vitals_temp = defaultdict(list)
            monthly_vitals_hr = defaultdict(list)
            monthly_activity_values = defaultdict(list)

            for r in a_records:
                mk = r.timestamp.strftime("%Y-%m")
                monthly_health[mk]["total"] += 1
                if r.health_condition.lower() == "healthy":
                    monthly_health[mk]["healthy"] += 1
                else:
                    monthly_health[mk]["unhealthy"] += 1

                monthly_vitals_temp[mk].append(r.temperature)
                monthly_vitals_hr[mk].append(r.heart_rate)

                ax = r.x_acc or 0.0
                ay = r.y_acc or 0.0
                az = r.z_acc or 0.0
                monthly_activity_values[mk].append(
                    math.sqrt(ax**2 + ay**2 + az**2))

            monthly_health_json = [
                {"month": m, **monthly_health[m]}
                for m in sorted(monthly_health)
            ]

            monthly_vitals_json = []
            for m in sorted(monthly_vitals_temp):
                monthly_vitals_json.append({
                    "month": m,
                    "avg_temp": round(sum(monthly_vitals_temp[m]) / len(monthly_vitals_temp[m]), 2),
                    "avg_heart_rate": round(sum(monthly_vitals_hr[m]) / len(monthly_vitals_hr[m]), 2),
                })

            monthly_activity_json = []
            for m in sorted(monthly_activity_values):
                vals = monthly_activity_values[m]
                monthly_activity_json.append({
                    "month": m,
                    "avg_activity": round(sum(vals) / len(vals), 4),
                    "min_activity": round(min(vals), 4),
                    "max_activity": round(max(vals), 4),
                })

            snapshot = DashboardSnapshot(
                animal_type=a_type,
                total_cows=total_cows,
                healthy_cows=healthy_cows,
                unhealthy_cows=unhealthy_cows,
                monthly_health=monthly_health_json,
                monthly_activity=monthly_activity_json,
                monthly_vitals=monthly_vitals_json,
            )
            db.session.add(snapshot)

        db.session.commit()
        print("✅ Dashboard snapshots rebuilt")
        return True

# =====================================================
# ✅ STARTUP
# =====================================================


def startup_tasks():
    auto_import_csv_if_empty()
    build_dashboard_snapshot()


startup_tasks()

# =====================================================
# ✅ SCHEDULED SNAPSHOT REBUILD (EVERY 10 MIN)
# =====================================================


@scheduler.task("interval", id="snapshot_job", minutes=10)
def scheduled_snapshot_job():
    print("⏳ Running scheduled snapshot rebuild...")
    build_dashboard_snapshot()

# =====================================================
# ✅ LIVE IOT INGEST
# =====================================================


@app.route("/api/ingest-raw", methods=["POST"])
def ingest_raw_row():
    data = request.get_json()
    try:
        record = RawCattleData(
            timestamp=datetime.fromisoformat(data["timestamp"]),
            cow_id=data["cow_id"],
            animal_type=data.get("animal_type", "calf"),
            temperature=data["temperature"],
            heart_rate=data["heart_rate"],
            x_acc=data.get("x_acc"),
            y_acc=data.get("y_acc"),
            z_acc=data.get("z_acc"),
            spo2=data.get("spo2"),
            health_condition=data["health_condition"],
        )
        db.session.add(record)
        db.session.commit()
        return jsonify({"status": "success"}), 201
    except Exception as e:
        db.session.rollback()
        return jsonify({"error": str(e)}), 500

# =====================================================
# ✅ DASHBOARD APIs
# =====================================================


@app.route("/api/dashboard-latest", methods=["GET"])
def get_latest_dashboard():
    a_type = request.args.get("type", "calf")
    latest = DashboardSnapshot.query.filter_by(animal_type=a_type).order_by(
        DashboardSnapshot.created_at.desc()
    ).first()
    if not latest:
        return jsonify({"message": f"No snapshot yet for {a_type}"}), 404
    return jsonify(latest.to_dict()), 200


@app.route("/api/raw-logs", methods=["GET"])
def get_raw_logs():
    a_type = request.args.get("type", "calf")
    logs = RawCattleData.query.filter_by(animal_type=a_type).order_by(
        RawCattleData.timestamp.desc()).all()
    return jsonify([r.to_dict() for r in logs])

# =====================================================
# ✅ COLAB URL MANAGEMENT
# =====================================================


@app.route("/api/colab/status", methods=["GET"])
def colab_status():
    url = get_colab_url()
    if not url:
        return jsonify({"status": "offline", "error": "Colab URL is not configured."}), 200

    health_info = check_colab_health(url)
    if health_info:
        return jsonify({
            "status": "online",
            "url": url,
            "yolo_loaded": health_info.get("yolo_loaded", False),
            "calf_classifier_loaded": health_info.get("calf_classifier_loaded", False),
            "cow_classifier_loaded": health_info.get("cow_classifier_loaded", False)
        }), 200
    else:
        return jsonify({
            "status": "offline",
            "url": url,
            "error": "Colab server is unreachable or offline."
        }), 200


@app.route("/api/colab/update", methods=["POST"])
def colab_update():
    data = request.get_json() or {}
    new_url = data.get("url", "").strip().rstrip("/")
    if not new_url:
        return jsonify({"error": "URL parameter is required"}), 400

    # Test connection first
    health_info = check_colab_health(new_url)
    if not health_info:
        return jsonify({
            "success": False,
            "error": "Could not connect to Google Colab server. Please check the URL and make sure your Colab tunnel is running."
        }), 400

    # Write to local file for persistence
    try:
        Path("instance").mkdir(exist_ok=True)
        Path("instance/colab_url.txt").write_text(new_url, encoding="utf-8")
    except Exception as e:
        print("⚠️ Failed to persist Colab URL to file:", e)

    return jsonify({
        "success": True,
        "status": "online",
        "url": new_url,
        "yolo_loaded": health_info.get("yolo_loaded", False),
        "calf_classifier_loaded": health_info.get("calf_classifier_loaded", False),
        "cow_classifier_loaded": health_info.get("cow_classifier_loaded", False)
    }), 200


# =====================================================
# ✅ PREDICTION PAGE
# =====================================================


@app.route("/predict")
def predict_page():
    videos = sorted([
        f.name for f in VIDEOS_DIR.glob("*")
        if f.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    ])
    return render_template(
        "predict.html",
        videos=videos,
        yolo_available=YOLO_AVAILABLE,
        model_available=MODEL_AVAILABLE,
        colab_url=get_colab_url(),
        animal_type=request.args.get("type", "calf")
    )

# =====================================================
# ✅ GOOGLE SHEET FETCH
# =====================================================


@app.route("/api/fetch-readings", methods=["GET"])
def fetch_readings():
    """
    Fetch sensor readings for a Cow/Calf ID from the local database RawCattleData,
    with a fallback to the Google Sheet AppScript endpoint if no local records exist.
    Only returns the latest 10 unhealthy readings.
    """
    cow_id = request.args.get("cow_id", "").strip()
    if not cow_id:
        return jsonify({"error": "cow_id parameter is required"}), 400

    # 1. Try local database first
    local_records = RawCattleData.query.filter_by(cow_id=cow_id).order_by(RawCattleData.timestamp.desc()).all()
    # Filter only unhealthy readings
    unhealthy_records = [r for r in local_records if r.health_condition.strip().lower() != "healthy"][:10]

    if unhealthy_records:
        readings = []
        for r in unhealthy_records:
            readings.append({
                "timestamp": r.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                "temperature": r.temperature,
                "heart_rate": r.heart_rate,
                "acc_x": r.x_acc,
                "acc_y": r.y_acc,
                "acc_z": r.z_acc,
                "spo2": r.spo2,
                "health": r.health_condition
            })
        return jsonify({"readings": readings}), 200

    # 2. Fallback to Google Sheets
    if not GOOGLE_SHEET_URL:
        return jsonify({
            "error": f"No local readings found for ID: {cow_id}, and GOOGLE_SHEET_URL is not configured."
        }), 404

    try:
        resp = http_requests.get(
            GOOGLE_SHEET_URL,
            params={"cowId": cow_id},
            timeout=10,
        )
        resp.raise_for_status()
        sheet_data = resp.json()
        
        # Filter and limit to 10 unhealthy readings from Google Sheets
        raw_readings = sheet_data.get("readings", [])
        filtered_readings = []
        for r in raw_readings:
            health_status = str(r.get("health", r.get("health_condition", ""))).strip().lower()
            if health_status and health_status != "healthy":
                filtered_readings.append(r)
                
        # Sort by timestamp descending
        try:
            filtered_readings.sort(key=lambda x: x.get("timestamp", ""), reverse=True)
        except Exception:
            pass
            
        sheet_data["readings"] = filtered_readings[:10]
        return jsonify(sheet_data)
    except http_requests.exceptions.Timeout:
        return jsonify({"error": "Request to Google Sheet timed out"}), 504
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# =====================================================
# ✅ VIDEO MANAGEMENT
# =====================================================


@app.route("/api/videos", methods=["GET"])
def list_videos():
    videos = sorted([
        f.name for f in VIDEOS_DIR.glob("*")
        if f.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    ])
    return jsonify(videos)


@app.route("/api/upload-video", methods=["POST"])
def upload_video():
    if "video" not in request.files:
        return jsonify({"error": "No video file provided"}), 400
    file = request.files["video"]
    if not file.filename:
        return jsonify({"error": "Empty filename"}), 400

    filename = Path(file.filename).name
    filepath = VIDEOS_DIR / filename
    file.save(str(filepath))
    return jsonify({"filename": filename, "message": f"'{filename}' uploaded successfully"}), 200

# =====================================================
# ✅ MAIN PREDICTION ENDPOINT
# =====================================================


@app.route("/api/predict", methods=["POST"])
def run_prediction():
    colab_url = get_colab_url()
    if not colab_url:
        return jsonify({"error": "Google Colab server URL is not configured. Please enter the Colab URL in Connection Settings."}), 503

    animal_type = request.form.get("animal_type", "calf")

    # 1. Prepare form data parameters
    data = {
        "animal_type": animal_type,
        "temperature": request.form.get("temperature"),
        "heart_rate": request.form.get("heart_rate"),
        "x_acc": request.form.get("x_acc"),
        "y_acc": request.form.get("y_acc"),
        "z_acc": request.form.get("z_acc"),
        "spo2": request.form.get("spo2"),
    }

    # 2. Gather uploaded manual images and video
    files = {}
    video_filename = request.form.get("video_filename", "").strip()
    if video_filename:
        vpath = VIDEOS_DIR / video_filename
        if vpath.exists():
            files["video"] = (video_filename, open(vpath, "rb"), "video/mp4")
        else:
            print(f"⚠️ Video not found: {vpath}")

    # Manual image inputs fallback
    active_cols = IMAGE_COLS_COW if animal_type == "cow" else IMAGE_COLS_CALF
    for col in active_cols:
        uploaded = request.files.get(col)
        if uploaded and uploaded.filename:
            files[col] = (uploaded.filename, uploaded.read(),
                          uploaded.content_type)

    # 3. Post to Colab prediction API
    try:
        resp = http_requests.post(
            f"{colab_url}/predict_cattle",
            data=data,
            files=files,
            headers={"ngrok-skip-browser-warning": "any"},
            timeout=180,  # 3 minutes timeout for video processing
        )
        resp.raise_for_status()
        result = resp.json()
    except Exception as e:
        return jsonify({
            "error": "Google Colab server is disconnected or unreachable. Please make sure your Colab notebook is running and update the URL in Connection Settings."
        }), 500

    # 4. Log to database
    try:
        ph = PredictionHistory(
            animal_type=animal_type,
            predicted_disease=result.get("predicted_label", "Unknown"),
            confidence=result.get("confidence", 0.0),
            video_names=video_filename
        )
        db.session.add(ph)
        db.session.commit()
    except Exception as log_err:
        print(f"⚠️ Failed to log prediction history: {log_err}")

    # 5. Return JSON response matching original frontend expectation
    return jsonify({
        "predicted_label": result.get("predicted_label"),
        "confidence": result.get("confidence"),
        "class_probabilities": result.get("class_probabilities"),
        "body_part_images": result.get("body_part_images"),
        "input_summary": {
            "temperature": float(data["temperature"]),
            "heart_rate": float(data["heart_rate"]),
            "x_acc": float(data["x_acc"]),
            "y_acc": float(data["y_acc"]),
            "z_acc": float(data["z_acc"]),
            "spo2": float(data["spo2"]),
            "acc_mag": round(math.sqrt(float(data["x_acc"])**2 + float(data["y_acc"])**2 + float(data["z_acc"])**2), 4),
        },
        "yolo_detected_parts": result.get("yolo_detected_parts", []),
    })

# =====================================================
# ✅ UI ROUTES
# =====================================================


@app.route("/")
def index():
    return redirect(url_for('dashboard', type='cow'))


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html", animal_type=request.args.get("type", "calf"))


@app.route("/login", methods=["GET", "POST"])
def login():
    return redirect(url_for('index'))


@app.route("/logout")
def logout():
    return redirect(url_for('index'))


@app.route("/history")
def history():
    records = PredictionHistory.query.order_by(
        PredictionHistory.timestamp.desc()).all()
    return render_template("history.html", records=records)


@app.route("/health")
def health():
    return {"status": "Flask backend running ✅"}


# =====================================================
# ✅ RUN
# =====================================================
if __name__ == "__main__":
    app.run(debug=True)

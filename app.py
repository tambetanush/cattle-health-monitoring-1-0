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

import cv2
import joblib
import numpy as np
import requests as http_requests
from flask import (Flask, flash, jsonify, redirect, render_template, request,
                   url_for)
from flask_apscheduler import APScheduler
from flask_cors import CORS
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from models import (DashboardSnapshot, PredictionHistory, RawCattleData, db)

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

# --- Stacking Model & Label Encoder ---
try:
    calf_model = joblib.load(MODELS_DIR / "BovisCalfNet.joblib")
    calf_label_encoder = joblib.load(MODELS_DIR / "calf_labelencoder.joblib")
    
    cow_model = joblib.load(MODELS_DIR / "BovisTechNet.joblib")
    cow_label_encoder = joblib.load(MODELS_DIR / "cow_LabelEncoder.joblib")
    MODEL_AVAILABLE = True
    print("✅ BovisCalfNet, BovisTechNet and LabelEncoders loaded")
except Exception as e:
    calf_model = None
    calf_label_encoder = None
    cow_model = None
    cow_label_encoder = None
    MODEL_AVAILABLE = False
    print(f"⚠️  Model loading failed: {e}")

# --- YOLO OBB — offloaded to Colab remote API ---
# Paste the public URL printed by your Colab tunnel here, or set the env var.
# Example:
#   export COLAB_YOLO_URL="https://xxxxx.trycloudflare.com"
#   or
#   export COLAB_YOLO_URL="https://xxxxx.ngrok-free.app"
COLAB_YOLO_URL = os.environ.get(
    "COLAB_YOLO_URL", "https://disposal-angled-selective.ngrok-free.dev").strip().rstrip("/")

YOLO_AVAILABLE = bool(COLAB_YOLO_URL)
if COLAB_YOLO_URL:
    try:
        ping = http_requests.get(f"{COLAB_YOLO_URL}/", timeout=8)
        if ping.status_code == 200:
            print(f"✅ Remote Colab YOLO reachable: {COLAB_YOLO_URL}")
            YOLO_AVAILABLE = True
        else:
            print(
                f"⚠️  Remote Colab YOLO health check returned {ping.status_code}: {COLAB_YOLO_URL}"
            )
            YOLO_AVAILABLE = True  # keep enabled; the tunnel/model may still be warming up
    except Exception as ping_err:
        # Colab/tunnel may still be starting; keep enabled and let request-time retry happen.
        YOLO_AVAILABLE = True
        print(f"⚠️  Remote Colab YOLO ping failed (cold start?): {ping_err}")
else:
    YOLO_AVAILABLE = False
    print("⚠️  COLAB_YOLO_URL not set — YOLO/video pipeline disabled")

# ⚠️  Adjust class IDs to match your YOLOv8 OBB training labels
BODY_PART_LABELS = {
    "eye": "Eye",
    "body": "Body",
    "hoof": "Leg / Hoof",
    "udder": "Udder / Teat",
    "mouth": "Mouth",
}
IMAGE_COLS_CALF = ["mouth", "hoof", "udder", "body"]
IMAGE_COLS_COW = ["eye", "body", "hoof", "udder", "mouth"]

# --- ResNet18 CNN Feature Extractor ---
# Offloaded to remote Colab server to keep this application lightweight and fast.
print("✅ ResNet18 CNN feature extractor configured for remote Colab API offloading")

# =====================================================
# ✅ DB INIT
# =====================================================
with app.app_context():
    db.create_all()

# =====================================================
# ✅ HELPERS: CNN + IMAGE UTILS
# =====================================================


def extract_cnn_features(img_bgr: np.ndarray) -> np.ndarray:
    """Extract 512-dim ResNet18 feature vector remotely via Colab API."""
    if not COLAB_YOLO_URL:
        # Fallback to zero features if URL is not configured
        return np.zeros(512, dtype=float)

    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        print("⚠️  Failed to encode image as JPEG for remote CNN features")
        return np.zeros(512, dtype=float)

    try:
        resp = http_requests.post(
            f"{COLAB_YOLO_URL}/extract_features",
            files={"file": ("image.jpg", buf.tobytes(), "image/jpeg")},
            timeout=15,
        )
        resp.raise_for_status()
        payload = resp.json()
        features = payload.get("features", [])
        if len(features) == 512:
            return np.array(features, dtype=float)
        else:
            print(f"⚠️  Remote CNN returned unexpected feature length: {len(features)}")
            return np.zeros(512, dtype=float)
    except Exception as e:
        print(f"⚠️  Remote CNN feature extraction request failed: {e}")
        return np.zeros(512, dtype=float)


def img_to_base64(img_bgr: np.ndarray) -> str:
    """Encode a BGR numpy image as a base64 JPEG string."""
    ok, buf = cv2.imencode(".jpg", img_bgr)
    if not ok:
        return ""
    return base64.b64encode(buf).decode("utf-8")

# =====================================================
# ✅ HELPER: REMOTE YOLO VIDEO PROCESSING  (via Colab API)
# =====================================================


def _call_colab_yolo(frame_bgr: np.ndarray) -> list[dict]:
    """
    POST a single BGR frame to the Colab YOLO endpoint.
    Returns list of detection dicts:
      [{"class_id": int, "part_key": str, "conf": float, "bbox_xyxy": [x1,y1,x2,y2]}, ...]
    Raises on network / server errors so callers can skip the frame gracefully.
    """
    if not COLAB_YOLO_URL:
        return []

    ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("Failed to encode frame as JPEG")

    resp = http_requests.post(
        f"{COLAB_YOLO_URL}/predict",
        files={"file": ("frame.jpg", buf.tobytes(), "image/jpeg")},
        # CPU/GPU inference can be slow
        timeout=int(os.environ.get("YOLO_REQUEST_TIMEOUT", "90")),
    )
    resp.raise_for_status()
    payload = resp.json()
    return payload.get("detections", [])


def process_video_with_yolo(video_path: Path, top_k: int = 5) -> dict:
    """
    1. Sample one frame per second from the video locally.
    2. Send each sampled frame to the Colab YOLO API for OBB detection.
    3. Extract crops and annotated frames locally from returned bboxes.
    4. Return top_k highest-confidence detections per body part.

    Return structure:
        {
          part_key: {
            "top_detections": [(conf, crop_bgr, annotated_frame_bgr), ...],
            "best_frame":     annotated_frame_bgr
          }
        }
    Falls back gracefully to {} on any error.
    """
    if not YOLO_AVAILABLE:
        return {}

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"❌ Cannot open video: {video_path}")
        return {}

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or fps > 240:
        fps = 30

    sample_interval = max(1, int(round(fps)))  # 1 frame per second

    raw_detections: dict[str, list] = defaultdict(list)
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % sample_interval == 0:
            try:
                dets = _call_colab_yolo(frame)
            except Exception as req_err:
                print(
                    f"⚠️  Colab YOLO request failed on frame {frame_idx}: {req_err}")
                frame_idx += 1
                continue

            for det in dets:
                part_key = det.get("part_key", "")
                if part_key not in BODY_PART_LABELS:
                    continue

                conf = float(det["conf"])
                x1, y1, x2, y2 = det["bbox_xyxy"]

                h, w = frame.shape[:2]
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(w, x2)
                y2 = min(h, y2)

                crop = frame[y1:y2, x1:x2].copy()
                if crop.size == 0:
                    continue

                annotated = frame.copy()
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 210, 90), 3)
                label_txt = f"{BODY_PART_LABELS.get(part_key, part_key)}  {conf:.2f}"
                cv2.putText(
                    annotated,
                    label_txt,
                    (x1, max(y1 - 12, 20)),
                    cv2.FONT_HERSHEY_DUPLEX,
                    0.75,
                    (0, 210, 90),
                    2,
                    cv2.LINE_AA,
                )

                raw_detections[part_key].append((conf, crop, annotated))

        frame_idx += 1

    cap.release()

    out = {}
    for part_key, det_list in raw_detections.items():
        det_list.sort(key=lambda d: d[0], reverse=True)
        top = det_list[:top_k]
        out[part_key] = {
            "top_detections": top,
            "best_frame": top[0][2],
        }

    print(f"✅ YOLO detected: {list(out.keys())}")
    return out

# =====================================================
# ✅ AUTO CSV IMPORT (ONLY IF RAW TABLE IS EMPTY)
# =====================================================


def auto_import_csv_if_empty():
    with app.app_context():
        # Clear existing data if it's outdated or old
        total_count = RawCattleData.query.count()
        if total_count >= 20000:
            print("✅ Raw data with separate calf/cow CSVs already exists. Skipping CSV import.")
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

        print("⚡ Importing calf_health_readings.csv & synthetic_cattle_health_sensor.csv...")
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
                            timestamp=datetime.strptime(row["Timestamp"], "%Y-%m-%d %H:%M:%S"),
                            cow_id=row["Calf_ID"],
                            animal_type="calf",
                            temperature=float(row["Temperature (Celcius)"]),
                            heart_rate=float(row["Heart_rate (BPM)"]),
                            x_acc=safe_float(row.get("X_acceleration (M/s^2)")),
                            y_acc=safe_float(row.get("Y_acceleration (M/s^2)")),
                            z_acc=safe_float(row.get("Z_acceleration (M/s^2)")),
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
                            timestamp=datetime.strptime(row["Timestamp"], "%Y-%m-%d %H:%M:%S"),
                            cow_id=row["Cow_ID"],
                            animal_type="cow",
                            temperature=float(row["Temperature (Celcius)"]),
                            heart_rate=float(row["Heart_rate (BPM)"]),
                            x_acc=safe_float(row.get("X_acceleration (M/s^2)")),
                            y_acc=safe_float(row.get("Y_acceleration (M/s^2)")),
                            z_acc=safe_float(row.get("Z_acceleration (M/s^2)")),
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

            healthy_cows = sum(1 for cond in cow_stats.values() if cond.lower() == "healthy")
            unhealthy_cows = sum(1 for cond in cow_stats.values() if cond.lower() != "healthy")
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
    logs = RawCattleData.query.filter_by(animal_type=a_type).order_by(RawCattleData.timestamp.desc()).all()
    return jsonify([r.to_dict() for r in logs])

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
    """
    cow_id = request.args.get("cow_id", "").strip()
    if not cow_id:
        return jsonify({"error": "cow_id parameter is required"}), 400

    # 1. Try local database first
    local_records = RawCattleData.query.filter_by(cow_id=cow_id).order_by(RawCattleData.timestamp.desc()).all()
    if local_records:
        readings = []
        for r in local_records:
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
        return jsonify(resp.json())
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
    if not MODEL_AVAILABLE:
        return jsonify({"error": "Prediction model is not loaded. Check /models directory."}), 503

    animal_type = request.form.get("animal_type", "calf")
    if animal_type == "cow":
        active_model = cow_model
        active_le = cow_label_encoder
        active_cols = IMAGE_COLS_COW
    else:
        active_model = calf_model
        active_le = calf_label_encoder
        active_cols = IMAGE_COLS_CALF
        
    if not active_model or not active_le:
        return jsonify({"error": f"Model for {animal_type} is not loaded."}), 503

    # --------------------------------------------------
    # 1. SENSOR READINGS
    # --------------------------------------------------
    try:
        temperature = float(request.form["temperature"])
        heart_rate = float(request.form["heart_rate"])
        x_acc = float(request.form["x_acc"])
        y_acc = float(request.form["y_acc"])
        z_acc = float(request.form["z_acc"])
        spo2 = float(request.form["spo2"])
    except (KeyError, ValueError) as err:
        return jsonify({"error": f"Invalid or missing sensor field: {err}"}), 400

    acc_mag = math.sqrt(x_acc**2 + y_acc**2 + z_acc**2)
    tabular = np.array(
        [[temperature, heart_rate, x_acc, y_acc, z_acc, spo2, acc_mag]],
        dtype=float
    )  # shape (1, 7)

    # --------------------------------------------------
    # 2. YOLO VIDEO PROCESSING (optional)
    # --------------------------------------------------
    yolo_crops = {}
    video_filename = request.form.get("video_filename", "").strip()

    if video_filename:
        if not YOLO_AVAILABLE:
            print("⚠️  Video selected but YOLO model not available — skipping.")
        else:
            vpath = VIDEOS_DIR / video_filename
            if vpath.exists():
                yolo_crops = process_video_with_yolo(vpath)
            else:
                print(f"⚠️  Video not found on server: {vpath}")

    # --------------------------------------------------
    # 3. CNN FEATURES (YOLO crop → manual upload → zeros)
    # --------------------------------------------------
    cnn_features = []
    body_part_display = {}

    for col in active_cols:
        feat = None
        display_entry = {"source": "missing", "image": None}

        # 3a. YOLO crop: average CNN features of top-k crops
        if col in yolo_crops:
            det_list = yolo_crops[col]["top_detections"]
            part_feats = []
            for _, crop, _ in det_list:
                if crop.size > 0:
                    try:
                        part_feats.append(extract_cnn_features(crop))
                    except Exception as cnn_err:
                        print(f"⚠️  CNN error on YOLO crop ({col}): {cnn_err}")

            if part_feats:
                feat = np.mean(part_feats, axis=0)
                display_entry = {
                    "source": "yolo",
                    "image": img_to_base64(yolo_crops[col]["best_frame"]),
                }

        # 3b. Manual upload fallback
        if feat is None:
            uploaded = request.files.get(col)
            if uploaded and uploaded.filename:
                try:
                    img_bytes = np.frombuffer(uploaded.read(), np.uint8)
                    img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
                    if img is not None:
                        feat = extract_cnn_features(img)
                        display_entry = {
                            "source": "manual",
                            "image": img_to_base64(img),
                        }
                except Exception as img_err:
                    print(f"⚠️  Manual image error ({col}): {img_err}")

        # 3c. Zero vector as last resort
        if feat is None:
            feat = np.zeros(512, dtype=float)
            display_entry = {"source": "missing", "image": None}

        cnn_features.append(feat)
        body_part_display[col] = display_entry

    # --------------------------------------------------
    # 4. ASSEMBLE FEATURE VECTOR & PREDICT
    # --------------------------------------------------
    X_img = np.hstack(cnn_features).reshape(1, -1)
    X = np.hstack([tabular, X_img])

    try:
        if hasattr(active_model, "predict_proba"):
            proba = active_model.predict_proba(X)[0]
            pred_idx = int(np.argmax(proba))
            confidence = float(proba[pred_idx])
            pred_label = active_le.inverse_transform([pred_idx])[0]
            all_classes = active_le.inverse_transform(
                list(range(len(proba))))
            class_probs = {
                str(cls): round(float(p) * 100, 2)
                for cls, p in zip(all_classes, proba)
            }
        else:
            pred_encoded = int(active_model.predict(X)[0])
            pred_label = active_le.inverse_transform([pred_encoded])[0]
            confidence = 1.0
            class_probs = {str(pred_label): 100.0}

    except Exception as pred_err:
        return jsonify({"error": f"Prediction failed (feature shape mismatch?): {pred_err}"}), 500

    try:
        ph = PredictionHistory(
            animal_type=animal_type,
            predicted_disease=str(pred_label),
            confidence=round(confidence * 100, 2),
            video_names=video_filename
        )
        db.session.add(ph)
        db.session.commit()
    except Exception as log_err:
        print(f"⚠️ Failed to log prediction history: {log_err}")

    return jsonify({
        "predicted_label": str(pred_label),
        "confidence": round(confidence * 100, 2),
        "class_probabilities": class_probs,
        "body_part_images": body_part_display,
        "input_summary": {
            "temperature": temperature,
            "heart_rate": heart_rate,
            "x_acc": x_acc,
            "y_acc": y_acc,
            "z_acc": z_acc,
            "spo2": spo2,
            "acc_mag": round(acc_mag, 4),
        },
        "yolo_detected_parts": list(yolo_crops.keys()),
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
    records = PredictionHistory.query.order_by(PredictionHistory.timestamp.desc()).all()
    return render_template("history.html", records=records)


@app.route("/health")
def health():
    return {"status": "Flask backend running ✅"}


# =====================================================
# ✅ RUN
# =====================================================
if __name__ == "__main__":
    app.run(debug=True)

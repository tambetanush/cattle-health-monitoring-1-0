# ============================================================
# Colab: Cattle Health YOLO OBB & CNN & Tabular ML Classifier API
# GPU Recommended for fast video/image processing
# ============================================================

# 1. Install all required dependencies
# !pip -q install ultralytics opencv-python-headless fastapi uvicorn[standard] pyngrok gdown torchvision python-multipart joblib scikit-learn lightgbm xgboost

import base64
import json
import math
import os
import re
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Optional

import cv2
import gdown
import joblib
import numpy as np
import torch
import torchvision.transforms as T
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pyngrok import ngrok
from torchvision import models as tv_models
from ultralytics import YOLO

# ------------------------------------------------------------
# 1) Device Detection
# ------------------------------------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("DEVICE:", DEVICE)

# ------------------------------------------------------------
# 2) Model Downloads (YOLO, joblibs, and label encoders)
#    Upload them to your Google Drive and replace the IDs below,
#    or upload the files manually into the Colab file explorer.
# ------------------------------------------------------------
MODELS = {
    "best.pt": "1tib-6O1Fx9JyWqTAhG7TtBSy-wpy-DiW",  # YOLO OBB
    # LightGBM Classifier for Calves
    "BovisCalfNet.joblib": "1MEVkpyhIHEUHOCzcmrnX44BNpVXjKpCE",
    # Label Encoder for Calves
    "calf_labelencoder.joblib": "1E0yd9d9mWR-hsU1OJtdZnp7Sc34cFWa6",
    # XGBoost Classifier for Cows
    "BovisTechNet.joblib": "1kPKMA1chW60Rf4Itx0QGJBDXY3oSNPI2",
    # Label Encoder for Cows
    "cow_labelencoder.joblib": "1-45vlZRlQeoIKBevjFvq5m0AI8po8mJC",
}

# Download any missing models automatically if IDs are provided
for filename, file_id in MODELS.items():
    path = Path(filename)
    if not path.exists():
        if "DRIVE_ID" in file_id:
            print(
                f"⚠️  {filename} not found. Please upload it manually to Colab or configure the Google Drive ID.")
            continue
        print(f"📥 Downloading {filename} from Google Drive...")
        url = f"https://drive.google.com/uc?id={file_id}"
        try:
            gdown.download(url, str(path), quiet=False)
        except Exception as e:
            print(f"❌ Failed to download {filename}: {e}")

# ------------------------------------------------------------
# 3) Model Loading & Validation
# ------------------------------------------------------------
CLASS_MAP = {0: "eye", 1: "body", 2: "hoof", 3: "udder", 4: "mouth"}
IMAGE_COLS_CALF = ["mouth", "hoof", "udder", "body"]
IMAGE_COLS_COW = ["eye", "body", "hoof", "udder", "mouth"]

yolo_model = None
if Path("best.pt").exists():
    print("Loading YOLO OBB model...")
    yolo_model = YOLO("best.pt", task="obb")
    print("YOLO OBB model loaded.")
else:
    print("⚠️  YOLO OBB model (best.pt) is missing!")

# Load Tabular Classifiers
calf_model, calf_le = None, None
if Path("BovisCalfNet.joblib").exists() and Path("calf_labelencoder.joblib").exists():
    try:
        calf_model = joblib.load("BovisCalfNet.joblib")
        calf_le = joblib.load("calf_labelencoder.joblib")
        print("✅ Calf ensemble classifier & label encoder loaded.")
    except Exception as e:
        print(f"❌ Failed to load Calf classification models: {e}")

cow_model, cow_le = None, None
if Path("BovisTechNet.joblib").exists() and Path("cow_labelencoder.joblib").exists():
    try:
        cow_model = joblib.load("BovisTechNet.joblib")
        cow_le = joblib.load("cow_labelencoder.joblib")
        print("✅ Cow ensemble classifier & label encoder loaded.")
    except Exception as e:
        print(f"❌ Failed to load Cow classification models: {e}")

# Load ResNet18 CNN Feature Extractor
print("Loading ResNet18 CNN feature extractor...")
resnet_base = tv_models.resnet18(
    weights=tv_models.ResNet18_Weights.IMAGENET1K_V1)
resnet_features = torch.nn.Sequential(
    *list(resnet_base.children())[:-1])  # remove FC layer
resnet_features.eval().to(DEVICE)
print(f"ResNet18 CNN loaded on {DEVICE}.")

cnn_transform = T.Compose([
    T.ToPILImage(),
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# ------------------------------------------------------------
# 4) Helper Functions
# ------------------------------------------------------------


def extract_cnn_features(img_bgr: np.ndarray) -> np.ndarray:
    """Extract 512-dim ResNet18 feature vector from a BGR numpy image."""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    x = cnn_transform(img_rgb).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        feat = resnet_features(x).squeeze().cpu().numpy()
    return feat


def img_to_base64(img_bgr: np.ndarray) -> str:
    """Encode a BGR numpy image as a base64 JPEG string."""
    ok, buf = cv2.imencode(".jpg", img_bgr)
    if not ok:
        return ""
    return base64.b64encode(buf).decode("utf-8")


def process_video_with_yolo(video_path: str, top_k: int = 5) -> dict:
    """Sample frames, run YOLO OBB, crop, and return top bounding boxes."""
    if not yolo_model:
        return {}

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Cannot open video: {video_path}")
        return {}

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or fps > 240:
        fps = 30
    sample_interval = max(1, int(round(fps)))  # 1 frame per second

    raw_detections = defaultdict(list)
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % sample_interval == 0:
            try:
                results = yolo_model.predict(
                    source=frame,
                    device=0 if DEVICE == "cuda" else "cpu",
                    verbose=False,
                )
                for result in results:
                    if result.obb is None:
                        continue
                    obb = result.obb
                    for i in range(len(obb)):
                        cls_id = int(obb.cls[i].item())
                        part_key = CLASS_MAP.get(cls_id, "")
                        if part_key not in CLASS_MAP.values():
                            continue

                        conf = float(obb.conf[i].item())
                        xyxy = obb.xyxy[i].cpu().numpy().tolist()
                        x1, y1, x2, y2 = [int(v) for v in xyxy]

                        h, w = frame.shape[:2]
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(w, x2), min(h, y2)

                        crop = frame[y1:y2, x1:x2].copy()
                        if crop.size == 0:
                            continue

                        annotated = frame.copy()
                        cv2.rectangle(annotated, (x1, y1),
                                      (x2, y2), (0, 210, 90), 3)
                        label_txt = f"{part_key.capitalize()} {conf:.2f}"
                        cv2.putText(
                            annotated, label_txt, (x1, max(y1 - 12, 20)),
                            cv2.FONT_HERSHEY_DUPLEX, 0.75, (
                                0, 210, 90), 2, cv2.LINE_AA
                        )
                        raw_detections[part_key].append(
                            (conf, crop, annotated))
            except Exception as e:
                print(f"⚠️ YOLO error on frame {frame_idx}: {e}")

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
    return out


# ------------------------------------------------------------
# 5) FastAPI Server & Prediction Route
# ------------------------------------------------------------
api = FastAPI(
    title="BovisCalfNet YOLO OBB & CNN & Tabular ML Classifier API",
    version="1.2.0",
)


@api.get("/")
def health():
    return {
        "status": "ok",
        "device": DEVICE,
        "yolo_loaded": yolo_model is not None,
        "calf_classifier_loaded": calf_model is not None,
        "cow_classifier_loaded": cow_model is not None,
    }


@api.post("/predict_cattle")
async def predict_cattle(
    animal_type: str = Form(...),
    temperature: float = Form(...),
    heart_rate: float = Form(...),
    x_acc: float = Form(...),
    y_acc: float = Form(...),
    z_acc: float = Form(...),
    spo2: float = Form(...),
    video: Optional[UploadFile] = File(None),
    eye: Optional[UploadFile] = File(None),
    body: Optional[UploadFile] = File(None),
    hoof: Optional[UploadFile] = File(None),
    udder: Optional[UploadFile] = File(None),
    mouth: Optional[UploadFile] = File(None),
):
    # 1. Load active models
    if animal_type == "cow":
        active_model = cow_model
        active_le = cow_le
        active_cols = IMAGE_COLS_COW
    else:
        active_model = calf_model
        active_le = calf_le
        active_cols = IMAGE_COLS_CALF

    if not active_model or not active_le:
        raise HTTPException(
            status_code=503,
            detail=f"Classification model or label encoder for {animal_type} is not loaded on Colab."
        )

    # Calculate Tabular Vitals
    acc_mag = math.sqrt(x_acc**2 + y_acc**2 + z_acc**2)
    tabular = np.array(
        [[temperature, heart_rate, x_acc, y_acc, z_acc, spo2, acc_mag]], dtype=float)

    # 2. Process Video with YOLO
    yolo_crops = {}
    if video:
        temp_video_path = "temp_uploaded_video.mp4"
        try:
            with open(temp_video_path, "wb") as buffer:
                buffer.write(await video.read())
            yolo_crops = process_video_with_yolo(temp_video_path)
        except Exception as e:
            print(f"⚠️ Video processing error: {e}")
        finally:
            if os.path.exists(temp_video_path):
                os.remove(temp_video_path)

    # 3. CNN Feature Extraction (YOLO crop -> Manual upload fallback -> Zeros)
    cnn_features = []
    body_part_display = {}
    manual_files = {"eye": eye, "body": body,
                    "hoof": hoof, "udder": udder, "mouth": mouth}

    for col in active_cols:
        feat = None
        display_entry = {"source": "missing", "image": None}

        # 3a. Check YOLO crop
        if col in yolo_crops:
            det_list = yolo_crops[col]["top_detections"]
            part_feats = []
            for _, crop, _ in det_list:
                if crop.size > 0:
                    try:
                        part_feats.append(extract_cnn_features(crop))
                    except Exception as cnn_err:
                        print(f"⚠️ CNN error on YOLO crop ({col}): {cnn_err}")
            if part_feats:
                feat = np.mean(part_feats, axis=0)
                display_entry = {
                    "source": "yolo",
                    "image": img_to_base64(yolo_crops[col]["best_frame"]),
                }

        # 3b. Manual Upload Fallback
        if feat is None and manual_files.get(col) is not None:
            uploaded_file = manual_files[col]
            file_bytes = await uploaded_file.read()
            if file_bytes:
                try:
                    np_arr = np.frombuffer(file_bytes, np.uint8)
                    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
                    if img is not None:
                        feat = extract_cnn_features(img)
                        display_entry = {
                            "source": "manual",
                            "image": img_to_base64(img),
                        }
                except Exception as img_err:
                    print(f"⚠️ Manual image error ({col}): {img_err}")

        # 3c. Zero Vector Fallback
        if feat is None:
            feat = np.zeros(512, dtype=float)
            display_entry = {"source": "missing", "image": None}

        cnn_features.append(feat)
        body_part_display[col] = display_entry

    # 4. Assemble Stacked Feature Vector & Classify
    X_img = np.hstack(cnn_features).reshape(1, -1)
    X = np.hstack([tabular, X_img])

    try:
        if hasattr(active_model, "predict_proba"):
            proba = active_model.predict_proba(X)[0]
            pred_idx = int(np.argmax(proba))
            confidence = float(proba[pred_idx])
            pred_label = active_le.inverse_transform([pred_idx])[0]
            all_classes = active_le.inverse_transform(list(range(len(proba))))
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
        raise HTTPException(
            status_code=500,
            detail=f"Prediction classification failed: {pred_err}"
        )

    return {
        "predicted_label": str(pred_label),
        "confidence": round(confidence * 100, 2),
        "class_probabilities": class_probs,
        "body_part_images": body_part_display,
        "yolo_detected_parts": list(yolo_crops.keys()),
    }

# Clear any previous Uvicorn processes
os.system("pkill -f uvicorn")

# Start Uvicorn in background thread


def start_uvicorn():
    uvicorn.run(api, host="0.0.0.0", port=8000, log_level="info")


threading.Thread(target=start_uvicorn, daemon=True).start()
time.sleep(3)

# ------------------------------------------------------------
# 6) Ngrok Expose Server URL
# ------------------------------------------------------------

# Expose local port 8000 using pyngrok (make sure you set NGROK_AUTH_TOKEN prior if needed)
ngrok.set_auth_token("")
ngrok.kill()
public_url = ngrok.connect(8000).public_url
print("\n" + "="*50)
print(f"🚀 PUBLIC REMOTE CLASSIFICATION API URL:\n👉 {public_url} 👈")
print("="*50 + "\n")

# Cattle Health Monitoring & Diagnostics Dashboard

### _Production-Grade Lightweight Web Service with Fully Offloaded Multi-Modal ML Pipeline_

This repository contains a high-performance, lightweight Flask web application designed for Render Free Tier deployment. By offloading the entire machine learning pipeline—including **YOLOv8-OBB** object segmenter, **ResNet18 CNN** feature extractor, and **LightGBM / XGBoost** classification ensembles—to a remote Google Colab GPU server, this application maintains an incredibly small memory footprint (~25MB RAM) while delivering state-of-the-art diagnostics capabilities.

---

## 🌟 Key Features

- **Zero-Local ML footprint**: Offloads YOLOv8-OBB, ResNet18 CNN, and tabular classifiers to Colab to stay well within Render's Free Tier 512MB RAM limit.
- **Dual Portal Diagnostics**: Separate dashboards and metrics aggregate views for adult cows (`BovisTechNet` — XGBoost) and calves (`BovisCalfNet` — LightGBM).
- **Public Demo Mode**: Direct dashboard access on launch (removes user login walls and authentication decorators).
- **Dynamic Connection Manager**: Live setting card on the Diagnostics page to configure, test, and update the Colab Ngrok tunnel URL in real-time.
- **Dynamic Vitals Fetching**: Pulls and auto-formats records from SQLite or a Google Sheets AppScript fallback, displaying only the **latest 10 unhealthy readings** for diagnostics.
- **Bulk CSV Data Ingestion**: Auto-imports 23,074 rows from separate Calf and Cow databases on first launch.
- **Robust Eye Image Toggling**: Fully dynamic, client-side toggle for the manual Eye crop upload card and visual results placeholder when switching diagnostics modes, removing page refresh bugs.

---

## 🛠️ System Architecture

```mermaid
graph TD
    A[IoT Telemetry Form / Google Sheet] -->|7 vitals features| G(Proxy Form Data)
    B[Video Upload / Manual Image Crops] -->|Raw media| G
    G -->|Forwarded POST request| C[Remote Google Colab GPU Server]
    
    subgraph Google Colab Server API (FastAPI)
        C -->|Frames sampled| D[YOLOv8-OBB Body Part Scanner]
        D -->|Crops: Eye, Body, Hoof, Udder, Mouth| E[ResNet18 CNN Feature Extractor]
        E -->|512-dim Embeddings| F[Stacked Feature Assembly]
        F -->|Tabular + CNN Embeddings shape [1, 2567]| H[Tabular Classifier Ensemble]
    end

    H -->|Cow: XGBoost / Calf: LightGBM| I[Classification & Confidence %]
    I -->|JSON Response| G
    G --> J[(SQLite — Prediction History)]
    G --> K[Interactive UI Results Display]
```

### Inference Pipeline Steps:
1. **Data Gathering**: Vitals (Temperature, Heart Rate, X/Y/Z Acceleration, SpO₂), manual body-part crops, or video input are collected from the UI.
2. **Dynamic Proxy**: Flask `/api/predict` acts as a proxy, forwarding raw inputs directly to the remote FastAPI Colab server.
3. **Colab Processing (FastAPI)**:
    - **YOLOv8-OBB**: Detects and crops body parts from video frames.
    - **ResNet18 CNN**: Converts crops into 512-dim embedding vectors.
    - **Stacked Vitals**: Merges tabular vitals and derived acceleration magnitude `√(x²+y²+z²)` with CNN crops.
    - **Ensemble Classifier**: Executes LightGBM (`BovisCalfNet` - 5 classes) or XGBoost (`BovisTechNet` - 11 classes) depending on animal type.
4. **Log & Render**: Returns predictions and cropped images back to the Flask dashboard which persists logs in SQLite.

---

## 📁 Project Directory Structure

```text
├── instance/
│   └── db.sqlite3                      # SQLite database (auto-created)
├── models/
│   └── models.py                       # SQLAlchemy ORM schemas
├── static/                             # Tailwind styles, scripts, and media
├── templates/
│   ├── base.html                       # Global navigation shell
│   ├── dashboard.html                  # Aggregate statistics and raw logs
│   └── predict.html                    # ML Diagnostics and settings portal
├── .python-version                     # Pins python-3.10.14 for Render compatibility
├── app.py                              # Core Flask controller & prediction proxy
├── Colab_Server.py                     # Multi-modal FastAPI script to run on Colab
├── datagen.py                          # Synthetic vitals generator script
├── render.yaml                         # Render blueprint specification
├── requirements.txt                    # Minimal deployment requirements
├── calf_health_readings.csv            # 13,500+ records dataset (calf baseline)
└── synthetic_cattle_health_sensor.csv  # 9,500+ records dataset (cow baseline)
```

---

## 🔌 API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/dashboard-latest?type=cow\|calf` | Retrieves latest aggregate snapshot logs. |
| `GET` | `/api/raw-logs?type=cow\|calf` | Retrieves raw database readings list. |
| `GET` | `/api/colab/status` | Queries the Colab API connection health. |
| `POST` | `/api/colab/update` | Tests connection and saves a new Colab URL. |
| `GET` | `/api/fetch-readings?cow_id=XXX` | Returns the **latest 10 unhealthy readings** for a specific ID. |
| `POST` | `/api/predict` | Forwards vitals and crops proxy payload to Colab. |
| `GET` | `/health` | Flask backend live checker. |

---

## 🚀 Setup & Startup Guide

### Google Colab Server Setup
1. Launch a GPU-powered Google Colab session.
2. Upload the `Colab_Server.py` script.
3. Replace the Drive file IDs in `MODELS` if you wish to link custom classifier weights, or let the auto-downloader fetch them.
4. Run the Colab notebook. Once initialized, copy the generated public Ngrok URL (e.g. `https://xxxx.ngrok-free.dev`).

### Local Development Setup
1. Clone the repository and install the minimal dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Start the Flask application:
   ```bash
   python app.py
   ```
3. Navigate to `http://127.0.0.1:5000/predict`. Paste the Colab URL in **Google Colab Connection Settings** and click **Update Connection** to verify link status.

---

## ☁️ Deploying on Render Free Tier

This repository contains a [render.yaml](file:///e:/Projects/Cattle%20Disease%20Prediction/Cattle%20Dashboard/render.yaml) blueprint config. To deploy:
1. Connect your GitHub repository to Render.
2. Select **New Web Service** and bind to the repository.
3. Render automatically picks up `render.yaml`, configures Python `3.10.14` via `.python-version`, runs `pip install -r requirements.txt`, and boots the server using:
   ```bash
   gunicorn --timeout 120 app:app
   ```
4. Set the `COLAB_YOLO_URL` environment variable to your Colab Ngrok link (can also be updated dynamically on the live site).

---

© 2026 Cattle Health Systems. Developed for high-performance precision livestock monitoring.

# Thesis Methodology: Bovis Cattle Health Monitoring and Diagnostic Platform

## Table of Contents

- **1. System Architecture and Design Overview**
    - 1.1. Multi-tier Architectural Model
        - 1.1.1. Core Architectural Topology (MVC & Client-Server)
        - 1.1.2. In-Depth Diagram Explanations
        - 1.1.3. Pipeline A: Ingestion & Analytics Data Flow
        - 1.1.4. Pipeline B: Multi-Modal Diagnostics Data Flow
    - 1.2. Tech Stack and Development Environment
        - 1.2.1. Web Server and Authentication Core
        - 1.2.2. Relational Database Mapping
        - 1.2.3. Analytics, CSS Rendering, and Visual Canvas Engine
        - 1.2.4. Machine Learning & Vision Libraries
        - 1.2.5. Dependency Mapping Manifest
- **2. Database Schema and Persistence Layer**
    - 2.1. Relational Database Modeling
        - 2.1.1. ORM Design Principles and Security Constraints
        - 2.1.2. Analytical Caching & De-normalization Rationale
    - 2.2. Table Schemas and Attributes
        - 2.2.1. Schema: RawCattleData
        - 2.2.2. Schema: DashboardSnapshot
        - 2.2.3. Schema: User
        - 2.2.4. Schema: PredictionHistory
- **3. Data Ingestion, Simulation, and Integration Pipelines**
    - 3.1. Real-time IoT Ingest API Gateway
    - 3.2. Google Sheets Cloud Integration
    - 3.3. Cold-Start Database Hydration
- **4. Multi-modal Computer Vision and Feature Extraction Pipeline**
    - 4.1. Remote YOLO OBB Object Detection Pipeline
        - 4.1.1. Tunneling Architectures and GPU Offloading
        - 4.1.2. API Client Communications
    - 4.2. Spatiotemporal Frame Sampling
    - 4.3. Region of Interest (ROI) Localization & Extraction
    - 4.4. Deep Feature Extraction via Transfer Learning
- **5. Machine Learning Diagnostic Engine**
    - 5.1. Feature Engineering & Multi-modal Integration
    - 5.2. Species-Specific Stacking Classifiers
    - 5.3. Prediction Inference and Audit Logging
- **6. Background Analytical Aggregation & Scheduling Engine**
    - 6.1. Daemon Scheduler Configuration
    - 6.2. Analytical Analytics Pipeline
- **7. Web Application Views & User Interfaces**
    - 7.1. Global Styling & Foundation
    - 7.2. Main Gateway Portal
    - 7.3. Health Analytics Dashboard
    - 7.4. Diagnostic Control Panel
    - 7.5. Historic Predictions Archive
- **8. Development Verification and Test Data Engineering**
    - 8.1. Synthetic Snapshot Generation Utility
    - 8.2. Stochastic Mathematical Formulations

---

## 1. System Architecture and Design Overview

### 1.1. Multi-tier Architectural Model

#### 1.1.1. Core Architectural Topology (MVC & Client-Server)

The Bovis Cattle Health Monitoring and Diagnostic Platform is designed using a decoupled, multi-tier client-server structure based on the **Model-View-Controller (MVC)** pattern. The design divides the user interface, business logic, and database operations into separate layers. This separation ensures that changing one layer (such as the database engine) does not affect the frontend interface or visual dashboard logic.

```mermaid
graph TD
    subgraph Client Tier (Frontend)
        UI[Jinja2 HTML5 Templates / Tailwind CSS]
        JS[Vanilla JS / Chart.js Engine]
    end

    subgraph Application Tier (Controller / Logic)
        FlaskApp[Flask Web Controller app.py]
        BcryptSec[Flask-Bcrypt / Flask-Login Security]
        APISch[Flask-APScheduler Snapshots Task]
        DL_Engine[PyTorch / ResNet18 Feature Extractor]
    end

    subgraph Database Tier (Model / Storage)
        SQLAlchemy[SQLAlchemy ORM]
        DB[(SQLite File db.sqlite3)]
    end

    subgraph External Services
        Colab[Remote YOLOv8 API Server via ngrok]
        GSheet[Google Sheets API via Apps Script]
        Collar[IoT Wearable Collars Simulation]
    end

    %% Client Interactions
    UI -->|Rendered View| JS
    JS -->|HTTP Requests| FlaskApp
    FlaskApp -->|Jinja Templates| UI

    %% App Logic Interactions
    FlaskApp -->|Auth / Session Checks| BcryptSec
    FlaskApp -->|10-min interval execution| APISch
    FlaskApp -->|ROI Image Vectors| DL_Engine

    %% Database Operations
    FlaskApp -->|ORM CRUD Operations| SQLAlchemy
    SQLAlchemy -->|Read / Write SQL| DB

    %% External Connections
    Collar -->|HTTP POST JSON| FlaskApp
    GSheet -->|JSON Vitals Response| FlaskApp
    FlaskApp -->|HTTP POST Frame Bytes| Colab
```

#### 1.1.2. In-Depth Diagram Explanations

The architecture diagram illustrates the separation of concerns across three system layers and external integrations:

- **Client Tier:** Serves HTML5 pages styled with Tailwind CSS. Vanilla JavaScript coordinates user events and runs the Chart.js engine to render metrics in the browser.
- **Application Tier:** The core control hub, built on Python and Flask. It coordinates background aggregation tasks, manages secure password verification, preprocesses visual inputs, and runs inference models.
- **Database Tier:** Abstracts SQL commands using the SQLAlchemy ORM, saving records in a transactional SQLite database file.
- **External Integration Layer:** Connects the system to the physical world and external computing resources. It ingests collar readings, queries Google Sheets API endpoints, and streams frame buffers to a remote YOLOv8 Oriented Bounding Box (OBB) GPU server.

#### 1.1.3. Pipeline A: Ingestion & Analytics Data Flow

The real-time telemetry ingestion and background analytics pipeline uses a structured sequence to process incoming data:

```mermaid
sequenceDiagram
    autonumber
    participant Collar as IoT Wearable Collar
    participant Ingest as /api/ingest-raw Endpoint
    participant DB as SQLite Database
    participant Scheduler as Flask-APScheduler Job
    participant UI as Client Dashboard UI

    Collar->>Ingest: HTTP POST JSON (Vitals + Accelerometer)
    Note over Ingest: Validate fields & convert schema
    Ingest->>DB: Insert record into RawCattleData
    DB-->>Ingest: Commit Success
    Ingest-->>Collar: HTTP 201 Created

    loop Every 10 Minutes
        Scheduler->>DB: Query raw logs for last N months
        Note over Scheduler: Aggregate temp, HR, activity, health ratios
        Scheduler->>DB: Write snapshot to DashboardSnapshot table
    end

    UI->>Ingest: HTTP GET /api/dashboard-latest?type=calf
    DB-->>UI: Return latest DashboardSnapshot record
    Note over UI: Bind metrics to cards & Chart.js instances
```

1.  **Collar Ingestion:** Wearable IoT collars post sensor records to `/api/ingest-raw`.
2.  **Telemetry Validation:** The API endpoint parses the JSON structure, checks the data type formats, converts the timestamp string into a timezone-aware python datetime, and inserts the record into the database table `raw_cattle_data`.
3.  **Analytical Snapshotting:** A background scheduling job runs every 10 minutes. It processes the raw logs table, calculates monthly averages (temperature, heart rate, activity, and health status ratios), and saves the results in `dashboard_snapshots`.
4.  **Client Dashboard Update:** When a user visits the dashboard page, client-side JavaScript fetches the latest snapshot data via HTTP GET requests. The JSON response is parsed and passed to the Chart.js canvas elements to update the charts.

#### 1.1.4. Pipeline B: Multi-Modal Diagnostics Data Flow

The multi-modal diagnostic pipeline coordinates sensor inputs, video object detection, deep feature extraction, and ensemble stacking classifiers:

```mermaid
sequenceDiagram
    autonumber
    participant UI as Client Diagnostic UI
    participant App as Flask Backend (app.py)
    participant Colab as Remote YOLOv8 OBB
    participant CNN as ResNet18 Backbone
    participant Model as Classifier (Calf/Cow Net)
    participant DB as SQLite Database

    UI->>App: HTTP POST /api/predict (Vitals form, selected Video filename, or manual files)
    Note over App: Parse vitals & calculate L2 acceleration magnitude
    alt Video filename is provided
        App->>App: Sample video frame-by-frame locally (1 FPS)
        loop For each sampled frame
            App->>Colab: POST frame bytes to /predict
            Colab-->>App: Return bboxes (Coordinates & class keys)
        end
        Note over App: Crop ROIs from frame buffer locally
    else Manual files uploaded
        Note over App: Read manual file streams directly
    end

    loop For each required body part
        alt Image source exists (YOLO Crop or Manual Upload)
            App->>CNN: Pass BGR image crop
            Note over CNN: Convert BGR to RGB, resize to 224x224, normalize
            CNN-->>App: Extract 512-dim feature vector
        else Image source missing
            Note over App: Initialize 512-dim zero vector
        end
    end

    Note over App: Concatenate Vitals (7-dim) + Image features (N*512-dim)
    App->>Model: Execute prediction on combined vector X
    Model-->>App: Returns predicted class probability distribution
    Note over App: Decrypt predicted index with LabelEncoder
    App->>DB: Log entry into PredictionHistory table
    App-->>UI: Return JSON results (predicted label, confidence, base64 images)
```

1.  **Form Submission:** The diagnostic panel submits vital metrics along with a video reference (or manual image fallbacks) to `/api/predict`.
2.  **Kinematic Processing:** Acceleration magnitude is calculated, and vitals are formatted into a structured vector.
3.  **Remote Object Localization:** The video is sampled at 1 frame per second. The resulting frame buffers are posted to a remote YOLOv8 Oriented Bounding Box (OBB) service, which locates target anatomical features (eyes, body, hoof, udder, mouth) and returns their coordinates.
4.  **Visual Feature Extraction:** Bounding box regions are cropped from the frames. The system resizes and normalizes these crops, then feeds them to a pre-trained ResNet18 convolutional neural network (excluding the final classification layer) to extract a 512-dimensional feature embedding for each region.
5.  **Ensemble Classification:** The vitals vector and visual embeddings are concatenated into a single hybrid vector. This vector is classified using a stacking ensemble classifier (`BovisCalfNet` or `BovisTechNet`), which calculates disease probability scores. The result is saved to the audit log database, and base64-encoded annotated crop images are returned to the client UI.

---

### 1.2. Tech Stack and Development Environment

The development environment is configured to run locally or in a containerized environment, relying on package configurations detailed in the installation manifest.

#### 1.2.1. Web Server and Authentication Core

- **Flask (v2.x+):** Used as the primary micro-framework. It is selected due to its lightweight nature, allowing the development of custom endpoints for handling file uploads and REST APIs without template overhead.
- **Flask-CORS:** Enabled globally to allow cross-origin requests. This is crucial for local testing where client pages and external prediction services (such as Colab tunnels) operate under different origins.
- **Flask-Login:** Manages backend sessions, providing security context wrappers (such as `@login_required` decorators) to restrict API access to validated administrators.
- **Flask-Bcrypt:** Used to secure user passwords. Uses the Blowfish cipher to generate hashes ($2^{12}$ work factor salt iterations) before committing them to the database.

#### 1.2.2. Relational Database Mapping

- **SQLite:** An embedded, serverless relational database engine. Since the dashboard requires single-write operations and fast reads, SQLite avoids the setup overhead of database daemons while guaranteeing strict ACID compliance.
- **SQLAlchemy ORM (via Flask-SQLAlchemy):** Used to abstract SQL database definitions. Database interactions are performed using object-oriented abstractions, preventing SQL injection vulnerability by utilizing parameterized queries automatically.

#### 1.2.3. Analytics, CSS Rendering, and Visual Canvas Engine

- **Chart.js (v4.x, client-side library):** An HTML5 canvas plotting library. It parses dynamic JSON payloads from the server and renders them on client browsers. Line charts, bar charts, combined charts, and health distribution pie charts are animated on page loads.
- **Tailwind CSS (v3.x, client-side library):** A utility-first CSS framework configured via CDN in the base template. It controls layout grids, color schemes, responsive breakpoints, animations, and transitions.

#### 1.2.4. Machine Learning & Vision Libraries

- **PyTorch (v2.10.0+cpu):** Serves as the computational foundation for image tensor operations. It is configured to run on CPU locally, managing target variables transformations and ResNet architectures.
- **Torchvision (v0.25.0+cpu):** Paired with PyTorch to provide model loading utilities and image transform pipelines (resizing, scaling, tensor mapping, and Channel normalization).
- **Ultralytics YOLO:** Integrates YOLOv8 object detection capabilities. For GPU efficiency, inference tasks are routed via HTTP to a remote API server hosted on a Google Colab notebook.
- **Scikit-Learn, LightGBM, XGBoost:** Used to construct and run the diagnostic classifiers. The backend utilizes pre-compiled models packed with Scikit-learn's `joblib` utility, enabling multi-threaded classification.

#### 1.2.5. Dependency Mapping Manifest

The complete Python environment is isolated using the packages specified in the environment manifest file, which details the required dependencies for CPU execution, ML libraries, data science utilities, and server routing.

---

## 2. Database Schema and Persistence Layer

### 2.1. Relational Database Modeling

#### 2.1.1. ORM Design Principles and Security Constraints

The database persistence layer is modeled to support transactional sensor recording, user authentication, diagnostic history auditing, and analytical caching.

```mermaid
erDiagram
    users {
        int id PK
        string username
        string password_hash
    }
    raw_cattle_data {
        int id PK
        datetime timestamp
        string cow_id
        string animal_type
        float temperature
        float heart_rate
        float x_acc
        float y_acc
        float z_acc
        float spo2
        string health_condition
    }
    dashboard_snapshots {
        int id PK
        datetime created_at
        string animal_type
        int total_cows
        int healthy_cows
        int unhealthy_cows
        json monthly_health
        json monthly_activity
        json monthly_vitals
    }
    prediction_history {
        int id PK
        datetime timestamp
        string animal_type
        string predicted_disease
        float confidence
        string video_names
    }
```

- **ORM Integration:** The database tables are defined using Python classes via SQLAlchemy, mapping database columns directly to Python object attributes.
- **No Dynamic SQL Execution:** To mitigate SQL injection attacks, all entities are updated and fetched using SQLAlchemy's declarative attributes. Explicit data type boundaries (e.g., binding string limits, floating-point precisions) are maintained at the database engine level.
- **Time Zone Standardization:** All datetime fields default to the `Asia/Kolkata` timezone (IST) using Python's `zoneinfo` module. This enforces synchronization between IoT collar timestamps, prediction audits, and analytical records.

#### 2.1.2. Analytical Caching & De-normalization Rationale

A typical real-time dashboard requires grouping and aggregating raw sensor logs across long time horizons. Calculating monthly aggregates on the fly from the raw sensor logs table would degrade query response times as the database grows. To optimize performance, the schema isolates raw logs in the `raw_cattle_data` table and stores pre-aggregated time-series reports inside the `dashboard_snapshots` table.

---

### 2.2. Table Schemas and Attributes

The database models are implemented using SQLAlchemy. The schemas define the exact column types and nullability constraints:

#### 2.2.1. Schema: RawCattleData

The `raw_cattle_data` table is the primary logger for telemetry packets transmitted from IoT collar devices:

- `id`: Primary key using autoincrement.
- `timestamp`: Non-nullable datetime indicating when the telemetry packet was read by the physical sensors.
- `cow_id`: A 50-character string identifying the source animal.
- `animal_type`: A 10-character string enforcing partition boundaries (defaults to `'calf'`).
- `temperature`: Non-nullable float representing core body temperature in Celsius.
- `heart_rate`: Non-nullable float representing cardiovascular pulse rate in beats per minute (BPM).
- `x_acc`, `y_acc`, `z_acc`: Nullable float values capturing tri-axial accelerometer changes.
- `spo2`: Nullable float tracking oxygen saturation levels.
- `health_condition`: A 50-character string containing evaluated condition status.

#### 2.2.2. Schema: DashboardSnapshot

The `dashboard_snapshots` table acts as an analytical cache, storing pre-computed metrics to speed up dashboard rendering times:

- `id`: Primary key using autoincrement.
- `created_at`: The datetime stamp indicating when the analytical process evaluated and saved the snapshot.
- `animal_type`: Segment classifier string (`'calf'` or `'cow'`).
- `total_cows`, `healthy_cows`, `unhealthy_cows`: Pre-calculated counts representing current status metrics.
- `monthly_health`: JSON array mapping historic monthly distributions.
- `monthly_activity`: JSON array mapping average animal behaviors.
- `monthly_vitals`: JSON array tracking monthly averages for temperature and heart rate.

#### 2.2.3. Schema: User

The `users` table manages credentials for session authentication:

- `id`: Primary key using autoincrement.
- `username`: A unique, non-nullable 50-character login identifier.
- `password_hash`: A 200-character non-nullable hash generated using Bcrypt, protecting credential records.

#### 2.2.4. Schema: PredictionHistory

The `prediction_history` table stores diagnostic outputs generated by the machine learning pipeline:

- `id`: Primary key using autoincrement.
- `timestamp`: Mapped datetime tracking the evaluation run date.
- `animal_type`: String parameter indicating the diagnostic model executed (`'calf'` or `'cow'`).
- `predicted_disease`: Mapped output class label (e.g., `'Mastitis'`).
- `confidence`: Mapped confidence percentage value from classification layers.
- `video_names`: Mapped name of the processed video source file.

---

## 3. Data Ingestion, Simulation, and Integration Pipelines

### 3.1. Real-Time IoT Ingest API Gateway

The backend exposes a REST API endpoint `/api/ingest-raw` designed to handle real-time telemetry transmitted from IoT collars worn by the herd. This endpoint is defined by the function `ingest_raw_row` in `app.py`.

#### Endpoint Specifications

- **Routing Path:** `/api/ingest-raw`
- **HTTP Method:** `POST`
- **Content-Type:** `application/json`

#### Ingestion Workflow

1.  **Payload Extraction:** The controller decodes the incoming JSON payload.
2.  **Validation:** The system parses mandatory parameters: `timestamp`, `cow_id`, `temperature`, `heart_rate`, and `health_condition`. Optional parameters (`animal_type`, `x_acc`, `y_acc`, `z_acc`, `spo2`) are handled with default-safe fallbacks.
3.  **Instantiation:** A `RawCattleData` model instance is populated. The `timestamp` string is converted to a timezone-aware Python `datetime` object using `datetime.fromisoformat()`.
4.  **Transaction Execution:** The instance is added to the SQLAlchemy session context. A database commit transaction is executed. If an exception occurs, a database rollback is executed, and an HTTP `500 Internal Server Error` response is returned.

##### Data Validation Schema

```json
{
    "timestamp": "2026-06-10T09:55:00+05:30",
    "cow_id": "CALF-45",
    "animal_type": "calf",
    "temperature": 39.2,
    "heart_rate": 82.0,
    "x_acc": 0.124,
    "y_acc": -0.854,
    "z_acc": 0.412,
    "spo2": 96.5,
    "health_condition": "Healthy"
}
```

---

### 3.2. Google Sheets Cloud Integration

To support remote configurations where cattle health data is compiled on a collaborative cloud spreadsheet, the application implements an integration using Google Apps Script. This is managed by the function `fetch_readings` in `app.py`.

```mermaid
sequenceDiagram
    autonumber
    participant UI as Client Web App
    participant Flask as Flask Server (app.py)
    participant GAS as Google Apps Script Deployment
    participant GSheet as Google Sheets Database

    UI->>Flask: GET /api/fetch-readings?cow_id=CALF-13
    Note over Flask: Extract & trim cow_id
    Flask->>GAS: GET GOOGLE_SHEET_URL?cowId=CALF-13
    Note over GAS: Query spreadsheet rows by cowId
    GAS->>GSheet: Retrieve matching telemetry rows
    GSheet-->>GAS: Return rows data
    GAS-->>Flask: Return JSON Response
    Flask-->>UI: Return JSON Response
```

#### Integration Mechanics

1.  **Request Routing:** The user interface sends a GET request to `/api/fetch-readings` with the target `cow_id` parameter.
2.  **Proxy Query Generation:** The server extracts the `cow_id` parameter and prepares an outbound HTTP request to the configured `GOOGLE_SHEET_URL`.
3.  **Apps Script Logic:** The deployed Google Apps Script parses the query parameter `?cowId=XXX`, filters spreadsheet records matching the ID, and returns them as a structured JSON array.
4.  **Backend Integration:** The backend proxies the response back to the client interface. If a connection failure or timeout occurs (configured to 10 seconds), the backend handles the error, returning a JSON response containing the traceback description.

---

### 3.3. Cold-Start Database Hydration

The system features an automatic CSV import mechanism designed to hydrate the local SQLite database from a seed dataset on startup. This is handled by the function `auto_import_csv_if_empty` in `app.py`.

#### Execution and Logic

1.  **State Verification:** On startup, the server queries the database to check if any records exist in the `raw_cattle_data` table. If records are found, the database hydration is skipped.
2.  **Dataset Structure Parsing:** If the database is empty, the function opens the `synthetic_cattle_health_sensor.csv` file using UTF-8 encoding. It reads the dataset using Python's `csv.DictReader` class.
3.  **Dynamic Entity Partitioning:**
    The import script parses the `Cow_ID` column. It extracts the numerical identifier suffix. It then partitions the records into calves or cows based on the parity of the ID number:
    $$\text{Animal Type} = \begin{cases} \text{"calf"} & \text{if } \text{ID} \pmod 2 = 1 \\ \text{"cow"} & \text{if } \text{ID} \pmod 2 = 0 \end{cases}$$
4.  **Schema Transformation:** Column keys are mapped to `RawCattleData` model parameters:
    - `Timestamp` $\rightarrow$ parsed via `datetime.strptime(..., "%Y-%m-%d %H:%M:%S")`
    - `Temperature (Celcius)` $\rightarrow$ float conversion
    - `Heart_rate (BPM)` $\rightarrow$ float conversion
    - `X_acceleration (M/s^2)` $\rightarrow$ float conversion
    - `Y_acceleration (M/s^2)` $\rightarrow$ float conversion
    - `Z_acceleration (M/s^2)` $\rightarrow$ float conversion
    - `SpO2 (%)` $\rightarrow$ float conversion
    - `Health Condition` $\rightarrow$ string conversion
5.  **Batch Ingestion:** Records are staged in batches and committed to the database.

---

## 4. Multi-modal Computer Vision and Feature Extraction Pipeline

### 4.1. Remote YOLO OBB Object Detection Pipeline

To deploy oriented bounding box (OBB) object detection on resource-constrained devices, the backend offloads object detection tasks to a remote GPU server. This server is made accessible via a public ngrok secure tunnel, pointing to a Google Colab instance.

```mermaid
graph LR
    subgraph Local Server Environment
        VPath[Local Video File]
        FBuf[Decoded Frame Buffer]
    end

    subgraph Tunneling Layer
        CURL[COLAB_YOLO_URL Tunnel]
    end

    subgraph Remote GPU Environment
        ColabServer[Colab API Server]
        YOLO[YOLOv8 OBB Model]
    end

    VPath -->|OpenCV Decode| FBuf
    FBuf -->|JPEG Compress & HTTP POST| CURL
    CURL -->|Route Traffic| ColabServer
    ColabServer -->|Inference| YOLO
    YOLO -->|JSON Detections| CURL
    CURL -->|Proxy Response| FBuf
```

#### API Client Integration

The integration is managed by the function `_call_colab_yolo` in `app.py`.

1.  **Tunnel Configuration:** The address of the remote host is defined by the environment variable `COLAB_YOLO_URL` (falling back to a default ngrok address).
2.  **Payload Construction:** The frame is encoded as a JPEG byte buffer using OpenCV (`cv2.imencode`) with the quality parameter set to 90% to balance network bandwidth usage and image quality.
3.  **Inference Execution:** The JPEG byte buffer is sent via an HTTP POST request to the remote `/predict` endpoint. The timeout is configured to 90 seconds to accommodate potential cold-start delays on GPU servers.
4.  **Response Decoding:** The remote endpoint runs the YOLOv8-OBB model and returns a JSON payload containing oriented bounding boxes:
    ```json
    {
        "detections": [
            {
                "class_id": 2,
                "part_key": "hoof",
                "conf": 0.894,
                "bbox_xyxy": [120, 240, 185, 310]
            }
        ]
    }
    ```

---

### 4.2. Spatiotemporal Frame Sampling

Processing high-resolution video streams frame-by-frame is computationally expensive and introduces redundant data. To address this, the application implements a spatiotemporal downsampling pipeline within the function `process_video_with_yolo` in `app.py`.

#### Downsampling Algorithm

1.  **Video Initialization:** An OpenCV video capture interface (`cv2.VideoCapture`) is opened on the selected video file path.
2.  **FPS Extraction:** The native framerate (FPS) of the video is retrieved. If the video properties cannot be read, the pipeline falls back to a default value of 30 FPS.
3.  **Interval Calculation:** The frame sampling interval is calculated to sample exactly **one frame per second**:
    $$I_{\text{sample}} = \max(1, \text{round}(\text{FPS}))$$
4.  **Sampling Loop:** The loop reads frames from the video. It processes frames only when the index matches the calculated interval:
    $$\text{Frame Index} \pmod{I_{\text{sample}}} = 0$$
    Other frames are skipped to reduce data volume.

---

### 4.3. Region of Interest (ROI) Localization & Extraction

When the remote YOLO server returns detection coordinates, the local application isolates the relevant anatomical regions from the frame buffer.

#### ROI Extraction Workflow

1.  **Coordinate Boundary Clamping:** Coordinates ($x_1, y_1, x_2, y_2$) are retrieved from the JSON payload. To prevent array indexing errors, coordinates are clamped to the frame's pixel dimensions ($W \times H$):
    $$x_1' = \max(0, x_1), \quad y_1' = \max(0, y_1)$$
    $$x_2' = \min(W, x_2), \quad y_2' = \min(H, y_2)$$
2.  **Region Cropping:** The target region is cropped from the frame matrix using NumPy slicing: `crop = frame[y1':y2', x1':x2'].copy()`. Empty crops are discarded.
3.  **Visual Annotation:** The cropped region is annotated on the original frame using OpenCV:
    - `cv2.rectangle` draws a solid bounding box border around the detected region.
    - `cv2.putText` overlays the identified body part label (mapped via `BODY_PART_LABELS` in `app.py`) and its corresponding model confidence score.
4.  **Stochastic Selection:** Multiple detections may be recorded for a single body part class over the course of a video. The application groups detections by class and sorts them by confidence score. It keeps the top-$k$ highest-confidence detections (where $k=5$) for feature extraction.

---

### 4.4. Deep Feature Extraction via Transfer Learning

To classify health conditions from the cropped anatomical images, the system uses deep features extracted via transfer learning, rather than training a convolutional neural network (CNN) from scratch.

#### CNN Feature Extractor Configuration

The feature extractor is initialized in `app.py`.

- **Model Backbone:** ResNet18 pre-trained on the ImageNet dataset.
- **Modifications:** The final fully-connected (FC) classification layer is removed:
    ```python
    cnn_model = torch.nn.Sequential(*list(_base_cnn.children())[:-1])
    ```
    This leaves the average pooling layer as the final output stage, transforming input images into 512-dimensional embedding vectors.

#### Transform and Extraction Workflow

The feature extraction logic is defined in the function `extract_cnn_features` in `app.py`.

```mermaid
graph LR
    BGR[BGR Numpy Image]
    RGB[RGB Image]
    PIL[PIL Image]
    Resized[224x224 Image]
    Tensor[Normalised Tensor]
    Embs[512-dim Embeddings]

    BGR -->|cv2.cvtColor| RGB
    RGB -->|T.ToPILImage| PIL
    PIL -->|T.Resize| Resized
    Resized -->|T.ToTensor / T.Normalize| Tensor
    Tensor -->|ResNet18 Backbone| Embs
```

1.  **Color Space Conversion:** Input crops are converted from OpenCV's BGR color space to the RGB color space.
2.  **Image Pre-processing:** The image is passed through a preprocessing pipeline:
    - **Resizing:** Cropped images are resized to $224 \times 224$ pixels.
    - **Tensor Mapping:** The image is converted to a PyTorch float tensor and scaled to the $[0.0, 1.0]$ range.
    - **Normalization:** The tensor channels are normalized using the ImageNet dataset statistics:
      $$\mu = [0.485, 0.456, 0.406], \quad \sigma = [0.229, 0.224, 0.225]$$
      $$x_{\text{norm}} = \frac{\frac{x}{255} - \mu}{\sigma}$$
3.  **Forward Pass:** The normalized tensor is prepared for processing. A forward pass is executed within a `torch.no_grad()` context block to disable gradient tracking and reduce memory consumption.
4.  **Embedding Vector Extraction:** The output tensor is flattened into a 1D vector, moved to CPU memory, and converted into a 512-dimensional NumPy array.
5.  **Image Serialization:** To render the cropped regions in the frontend user interface, the processed BGR image is encoded as a base64 string using the function `img_to_base64` in `app.py`.

---

## 5. Machine Learning Diagnostic Engine

### 5.1. Feature Engineering & Multi-Modal Integration

The diagnostic system uses a multi-modal feature vector that combines kinematic telemetry and visual features.

```
Multi-Modal Feature Vector (X)
┌──────────────────────────────────────┬────────────────────────────────────────────────────────┐
│  Tabular Vitals & Kinematics (7D)     │                Visual Embeddings (N x 512D)            │
├──────────┬──────────┬────────┬───────┼──────────────┬──────────────┬──────────┬──────────────┤
│ Temp (T) │  HR (H)  │ ...    │ Acc   │ Eye Crop     │ Body Crop    │ ...      │ Mouth Crop   │
│ (1D)     │  (1D)    │ (4D)   │ (1D)  │ (512D)       │ (512D)       │ (512D)   │ (512D)       │
└──────────┴──────────┴────────┴───────┴──────────────┴──────────────┴──────────┴──────────────┘
```

#### Tabular Feature Extraction

The collar sensors record a baseline 6-dimensional telemetry vector:
$$\mathbf{x}_{\text{base}} = [T, HR, x_{acc}, y_{acc}, z_{acc}, SpO_2]$$
where $T$ represents body temperature, $HR$ represents heart rate, $x_{acc}, y_{acc}, z_{acc}$ represent tri-axial linear acceleration forces, and $SpO_2$ represents blood oxygen saturation.

#### Kinematic Feature Engineering

Raw linear acceleration values depend on the physical orientation of the collar. To establish an orientation-independent metric for physical activity, the system computes the acceleration vector magnitude ($Acc_{mag}$) using the Euclidean $L_2$ norm:
$$Acc_{mag} = \sqrt{x_{acc}^2 + y_{acc}^2 + z_{acc}^2}$$
This derived metric is appended to the telemetry array, producing a 7-dimensional tabular feature vector:
$$\mathbf{x}_{\text{tabular}} = [T, HR, x_{acc}, y_{acc}, z_{acc}, SpO_2, Acc_{mag}]$$

#### Concatenated Hybrid Vectors

To build the final input representation ($\mathbf{X}$), the tabular feature vector is concatenated with the 512-dimensional visual embeddings extracted from the detected anatomical regions:
$$\mathbf{X} = [\mathbf{x}_{\text{tabular}} \mathbin{\Vert} \mathbf{v}_1 \mathbin{\Vert} \mathbf{v}_2 \mathbin{\Vert} \dots \mathbin{\Vert} \mathbf{v}_n]$$
where $\mathbin{\Vert}$ denotes vector concatenation, and $\mathbf{v}_i$ represents the embedding vector of the $i$-th anatomical region.

The structure of the visual component varies by animal type:

- **Calf Classifier ($N=4$ regions):** Integrates visual features from the mouth, hoof, udder, and body. The final vector has a length of $7 + (4 \times 512) = 2055$ features.
- **Cow Classifier ($N=5$ regions):** Integrates visual features from the eye, body, hoof, udder, and mouth. The final vector has a length of $7 + (5 \times 512) = 2567$ features.

If a specific anatomical region is not detected in the video stream and no manual fallback image is uploaded, the system populates the corresponding slot with a 512-dimensional zero vector:
$$\mathbf{v}_i = \mathbf{0}_{512}$$

---

### 5.2. Species-Specific Stacking Classifiers

Because calves and adult cows exhibit different physiological baselines and disease profiles, the system deploys two separate classifiers loaded on startup.

```mermaid
graph TD
    subgraph Input Multi-modal Vector
        X[Feature Vector X]
    end

    subgraph Ensemble Stacking Architecture
        Base1[Base Classifier 1: LightGBM]
        Base2[Base Classifier 2: XGBoost]
        Base3[Base Classifier 3: Random Forest]
        Meta[Meta-Classifier]
    end

    subgraph Output Diagnostics
        Prob[Probability Distribution]
        Label[Inverse Label Mapping]
    end

    X --> Base1
    X --> Base2
    X --> Base3

    Base1 -->|Probabilities| Meta
    Base2 -->|Probabilities| Meta
    Base3 -->|Probabilities| Meta

    Meta --> Prob
    Prob --> Label
```

#### Stacking Architecture

Both models use an ensemble stacking architecture. In this design, base estimators (such as LightGBM, XGBoost, and Random Forest models) process the high-dimensional input vector in parallel. A meta-classifier then aggregates their output probabilities to make the final prediction. This approach reduces overfitting on high-dimensional visual embeddings while maintaining sensitivity to vital parameters.

#### Classifier Details

1.  **Calf Diagnostician Model (`BovisCalfNet`):**
    - **Backend Model:** Loaded from `models/BovisCalfNet.joblib`.
    - **Dimensionality:** Accepts an input dimension of $2055$.
    - **Label Mapping:** Mapped using `models/calf_labelencoder.joblib`.
2.  **Adult Cow Diagnostician Model (`BovisTechNet`):**
    - **Backend Model:** Loaded from `models/BovisTechNet.joblib`.
    - **Dimensionality:** Accepts an input dimension of $2567$.
    - **Label Mapping:** Mapped using `models/cow_labelencoder.joblib`.

---

### 5.3. Prediction Inference and Audit Logging

The endpoint `/api/predict` (mapped to `run_prediction`) orchestrates the inference execution and database logging workflow.

```mermaid
sequenceDiagram
    autonumber
    participant Client as User Client UI
    participant Route as run_prediction Handler
    participant Model as Stacking Classifier
    participant DB as SQLite DB

    Client->>Route: POST Form Data (Vitals + Files)
    Note over Route: Engineering multi-modal feature vector X
    Route->>Model: Execute predict_proba(X)
    Model-->>Route: Return probability distribution P(y)
    Note over Route: Calculate max index j* & confidence value C
    Note over Route: Decode j* to Class Label via inverse_transform
    Route->>DB: Instantiate and insert PredictionHistory record
    DB-->>Route: Commit Confirmation
    Route-->>Client: Return JSON diagnostic report
```

#### Inference Loop

1.  **Ensemble Inference:** The constructed feature matrix $\mathbf{X}$ is sent to the active model.
2.  **Probability Calculation:** If the model supports probability outputs, the system calls its `predict_proba` method. The confidence score $C$ is computed as the maximum probability value in the predicted class distribution:
    $$C = \max_{j} P(y = j \mid \mathbf{X})$$
    The predicted class index $j^*$ is determined by:
    $$j^* = \arg\max_{j} P(y = j \mid \mathbf{X})$$
    If probability estimation is not supported, the model falls back to direct hard-label prediction, assigning a default confidence score of $1.0$ ($100\%$).
3.  **Label Decoding:** The integer index $j^*$ is converted back to its corresponding disease classification string using the inverse transformation method of the loaded label encoder:
    $$\text{Class Label} = \text{LabelEncoder.inverse\_transform}([j^*])[0]$$

#### Audit Log Creation

To maintain a historical log of all diagnostic runs, the system records the results in the `prediction_history` database table. The server instantiates a `PredictionHistory` record with the following parameters:

- `animal_type`: The selected target model (`'calf'` or `'cow'`).
- `predicted_disease`: Mapped output class label.
- `confidence`: Calculated confidence percentage value ($C \times 100$).
- `video_names`: The processed source filename (or a default indicator string if manual uploads were used).

The session transaction is committed, making the result available in the global audit history page `history.html`.

---

## 6. Background Analytical Aggregation & Scheduling Engine

### 6.1. Daemon Scheduler Configuration

The system performs analytical computations in the background, keeping heavy database queries out of the request-response loop. This scheduling system is configured in `app.py` using the `Flask-APScheduler` extension.

#### Scheduler Initialization

1.  **Configuration API:** The Scheduler API is enabled by setting `app.config["SCHEDULER_API_ENABLED"] = True`.
2.  **Lifecycle Integration:** The scheduler instance is bound to the Flask application context and started via `scheduler.start()`.
3.  **Job Registry:** The function `scheduled_snapshot_job` is registered with the scheduler using the `@scheduler.task` decorator:
    - **Trigger Type:** `"interval"`
    - **Job ID:** `'snapshot_job'`
    - **Execution Frequency:** Every 10 minutes.

---

### 6.2. Analytical Analytics Pipeline

When the background task triggers, it runs the snapshot aggregation pipeline defined in `build_dashboard_snapshot`.

#### Snapshot Generation Workflow

1.  **Log Retrieval:** The system queries all records from the `raw_cattle_data` table. If the table is empty, the run is terminated.
2.  **Entity Grouping:** Records are separated into two distinct pipelines based on their `animal_type` column (`'calf'` or `'cow'`).
3.  **Active Herd Health Calculation:**
    For each distinct `cow_id`, the system sorts its records by `timestamp` to identify its latest state. The total counts are aggregated:
    - Healthy count ($H$): Total animals whose latest record status matches `'healthy'`.
    - Unhealthy count ($U$): Total animals whose latest record status is any classification other than `'healthy'`.
    - Total herd size ($T_{\text{herd}}$): $H + U$.
4.  **Temporal Time-Series Aggregation:**
    The system groups historical records into monthly periods using their timestamp strings ($Y_m = \text{"YYYY-MM"}$) and calculates the following metrics:
    - **Monthly Health Metrics:** Computes the total logs count, the count of healthy logs, and the count of unhealthy logs for each month $Y_m$.
    - **Monthly Vitals Averages:** Computes the average temperature and heart rate from all logs recorded within the month $Y_m$:
      $$\mu_{\text{temp}} = \frac{1}{|K|} \sum_{k \in K} T_k, \quad \mu_{\text{hr}} = \frac{1}{|K|} \sum_{k \in K} HR_k$$
      where $K$ represents the subset of records logged during month $Y_m$.
    - **Monthly Activity Profiles:** Calculates the acceleration vector magnitude ($Acc_{mag}$) for each log in the subset $K$, then extracts the average, minimum, and maximum activity metrics for that month:
      $$\mu_{\text{activity}} = \frac{1}{|K|} \sum_{k \in K} Acc_{mag, k}$$
      $$\text{min}_{\text{activity}} = \min_{k \in K} Acc_{mag, k}, \quad \text{max}_{\text{activity}} = \max_{k \in K} Acc_{mag, k}$$
5.  **Analytics Persistence:** The computed monthly arrays are serialized into JSON objects. A new `DashboardSnapshot` record is instantiated and committed to the database.

---

## 7. Web Application Views & User Interfaces

### 7.1. Global Styling & Foundation

The platform's frontend layout is built on a responsive base template, `templates/base.html`. This template manages common page elements, navigation paths, styling overrides, and session states.

```
┌────────────────────────────────────────────────────────┐
│                      Navigation Bar                    │
│  [Logo] BovisHealth      Home   Cow   Calf   [User]   │
├────────────────────────────────────────────────────────┤
│                                                        │
│                      Main Content Area                 │
│                                                        │
│                    {% block body %}...                 │
│                                                        │
├────────────────────────────────────────────────────────┤
│             Footer: © 2026 Bovis Cattle Health         │
└────────────────────────────────────────────────────────┘
```

#### Global Base Template Features

- **Aesthetics and Theme:** Uses a modern design layout styled with Tailwind CSS, custom radial background gradients, and premium typography (using the _Outfit_ and _Space Mono_ Google Fonts).
- **Dynamic Navigation Routing:** A JavaScript lifecycle script tracks navigation paths using the browser's current `window.location.pathname`. It applies active CSS classes (`nav-link-active`) to the correct menu items and dynamically updates links based on the active cattle system type (`?type=cow` or `?type=calf`).
- **Global Layout Frame:** Includes header navigation, authentication controls (such as the username badge and a logout button), and a standardized footer in one global structure.

#### Authentication Views & Session Controls

The application secures views and actions using session-based authentication. This logic is defined in `login` in `app.py`.

- **The Login Page (`templates/login.html`):** Displays an administrative access form that submits credentials via HTTP POST to `/login`.
- **Password Verification:** The controller queries the database for the username and verifies the password hash using Bcrypt:
    ```python
    bcrypt.check_password_hash(user.password_hash, password)
    ```
    If verified, the user is logged in using Flask-Login's `login_user` function and redirected to the home screen.
- **Access Control:** The `@login_required` decorator restricts access to the dashboard, diagnostics, and history views, redirecting unauthenticated sessions back to the login screen.

---

### 7.2. Main Gateway Portal

Upon authenticating, users land on the system selector portal defined in `templates/index.html`.

#### Portal Interface Features

- **Partitioned Navigation Cards:** Provides a clean interface for selecting either the Cow System or the Calf System.
- **Dynamic Query Routing:** Links parameterize URL targets (`/dashboard?type=cow` and `/dashboard?type=calf`) to pass the target system context through the application.

---

### 7.3. Health Analytics Dashboard

The analytical hub of the application is defined in `templates/dashboard.html`. It displays real-time vitals, diagnostic histories, and herd health trends.

#### Dual-Page Architecture

A dynamic javascript controller handles tab-switching, toggling between the **Metrics Dashboard** (`#page-dash`) and **Cattle Health Logs** (`#page-log`) without page reloads.

#### Dynamic Vitals Visualizations (Chart.js)

On loading, the page fetches analytical snapshots from `/api/dashboard-latest?type=calf` (or `?type=cow`) and binds the JSON data to four custom Chart.js visualizations:

```
┌──────────────────────────────────────┬──────────────────────────────────────┐
│  1. Disease Trend Dynamics (Line)    │  2. Healthy Herd Development (Bar)   │
│  [Unhealthy Cases over Month Logs]   │  [Historical Count of Healthy Herd]  │
├──────────────────────────────────────┼──────────────────────────────────────┤
│  3. Average Herd Vitals (Combined)   │  4. Health Ratio Summary (Pie)       │
│  [Bar: Avg Temp | Line: Avg HR]      │  [Healthy % vs Unhealthy % Ratio]    │
└──────────────────────────────────────┴──────────────────────────────────────┘
```

1.  **Disease Trend Dynamics (Line Chart):** Renders a line chart tracking the volume of unhealthy cases over time.
2.  **Healthy Herd Development (Bar Chart):** Renders a bar chart tracking the total count of healthy animals over time.
3.  **Average Herd Vitals Trend (Combined Chart):** Combines a bar chart (representing average body temperature in $^\circ\text{C}$) and a line chart (representing average heart rate in BPM) to visualize vitals trends over time.
4.  **Herd Health Ratio Summary (Pie Chart):** Renders a pie chart showing the current ratio of healthy to unhealthy animals in the herd.

#### Search & Query Filters

Within the Health Logs tab, the application displays a raw sensor log table. It provides query inputs to filter records locally on the client:

- **Search Box:** Listens for user text input, filtering logs by matching the `cow_id` string.
- **Health Filter:** A dropdown menu that filters logs by matching the `health_condition` classification (e.g., `'Healthy'`, `'Mastitis'`, `'Lumpy skin Disease'`).

---

### 7.4. Diagnostic Control Panel

The diagnostic control panel is defined in `templates/predict.html`. It serves as the primary interface for running machine learning predictions.

#### Interface Control Groups

1.  **Google Sheet Integrations:** Includes an query input group where users search for a specific `cow_id`. When submitted, it calls `/api/fetch-readings`, retrieves the animal's latest vitals from Google Sheets, and updates the form inputs automatically.
2.  **Manual Input Fields:** Form inputs for vital parameters (`temperature`, `heart_rate`, `x_acc`, `y_acc`, `z_acc`, `spo2`).
3.  **Video Selection and Upload Panels:** Includes a panel for choosing from available videos, alongside a drag-and-drop file upload zone.
4.  **Multi-Modal Crop Previews:** An image preview grid displays the target visual inputs (e.g., eyes, mouth, hooves, udder, body). If YOLO detects these parts in a video stream, the interface overlays green `YOLO` source badges on the cropped previews. If the video pipeline is bypassed, users can upload images manually (marked with blue `Manual` badges).

---

### 7.5. Historic Predictions Archive

The prediction history page is defined in `templates/history.html`.

#### Audit Logs Layout

Displays a detailed table listing all past machine learning predictions.

- **Timestamp:** Displays the date and time of the diagnostic execution.
- **Animal Type:** Displays a badge indicating whether the prediction was run for a calf or an adult cow.
- **Classification:** Renders a badge colored by classification status (green for `'Healthy'`, amber for predicted disease conditions).
- **Confidence Progress Bar:** Displays the model's prediction confidence score using a progress bar and label.
- **Video Source:** Logs the name of the processed video file, or indicates if manual image uploads were used.

---

## 8. Development Verification and Test Data Engineering

### 8.1. Synthetic Snapshot Generation Utility

To verify the analytical functions and visualization charts, the development environment includes a CLI utility script, `datagen.py`.

#### Utility Design & Configuration

The script imports the database session context (`db`) from the main Flask application. It accepts command-line arguments to generate synthetic historical records:

- `--start` / `--end`: Configures the target time window (e.g., `"2025-01"` to `"2025-09"`).
- `--snapshots-per-month`: Sets the target generation density per month.
- `--base-total-cows` / `--total-cows-std`: Defines parameters for herd size calculations.
- `--base-healthy-ratio` / `--healthy-trend` / `--healthy-noise`: Configures the target distribution of healthy animals.
- `--temp-min` / `--temp-max` / `--hr-min` / `--hr-max`: Defines boundaries for vital parameters.

---

### 8.2. Stochastic Mathematical Formulations

To simulate realistic ecological conditions, the script uses several stochastic models to generate the synthetic data:

```
           Stochastic Data Generation Pipeline (datagen.py)
   ┌──────────────────────────────────────────────┬─────────────────────────────┐
   │ 1. Herd Size Modeling                        │ 2. Vitals Simulation        │
   │    Normal Distribution: N(μ, σ²)             │    Uniform Distribution     │
   │    Drifting Healthy Ratios with Noise        │    with Random Walk Noise   │
   ├──────────────────────────────────────────────┴─────────────────────────────┤
   │ 3. Activity Profile Modeling                                               │
   │    Stochastic Splits: Grazing, Walking, Resting, and Other Activities      │
   └────────────────────────────────────────────────────────────────────────────┘
```

#### Herd Size & Health Ratio Modeling

The overall herd size ($Total$) is calculated for each snapshot by sampling from a normal distribution:
$$Total \sim \mathcal{N}(\mu_{\text{cows}}, \sigma_{\text{cows}}^2)$$
where $\mu_{\text{cows}}$ and $\sigma_{\text{cows}}$ represent the base herd size and standard deviation.

The proportion of healthy animals ($R_{\text{healthy}}$) is modeled with an optional drift trend and random noise:
$$R_{\text{healthy}}(t) = \text{clip}\left(R_{\text{base}} + \delta \cdot t + \epsilon, \ 0.0, \ 1.0\right)$$
where $R_{\text{base}}$ is the starting healthy ratio, $\delta$ represents the target drift over time, $t \in [0, 1]$ represents the normalized time step, and $\epsilon \sim \text{Uniform}(-\eta, \eta)$ represents random noise with boundary range $\eta$.

The counts for healthy ($H$) and unhealthy ($U$) animals are calculated as:
$$H = \text{round}(Total \times R_{\text{healthy}}), \quad U = \max(0, \ Total - H)$$

#### Stochastic Activity Profiling

Cattle activity profiles are split into four behaviors: resting, grazing, walking, and other activities. The script uses a base activity value ($A_{\text{base}}$) to generate these ratios:
$$A_{\text{base}}(t) = \alpha_{\text{base}} + \gamma$$
where $\alpha_{\text{base}}$ is the base activity level, and $\gamma \sim \text{Uniform}(-\theta, \theta)$ represents random noise with boundary $\theta$.

The individual behavior ratios are calculated as:
$$\text{Resting}_{\text{raw}} = \max(10.0, \ 50.0 - A_{\text{base}})$$
$$\text{Grazing}_{\text{raw}} = \max(10.0, \ 30.0 + 0.5 \cdot A_{\text{base}})$$
$$\text{Walking}_{\text{raw}} = \max(5.0, \ 15.0 + 0.4 \cdot A_{\text{base}})$$
$$\text{Other}_{\text{raw}} = \max(0.0, \ 10.0 + \text{Uniform}(-5.0, \ 5.0))$$

These raw values are then normalized to sum to $100\%$:
$$\text{Behavior}_{i} = \frac{\text{Behavior}_{i, \text{raw}}}{\sum \text{Behavior}_{j, \text{raw}}} \times 100$$

#### Stochastic Vitals Modeling

Average vitals are simulated using uniform distributions with added random noise:
$$\bar{T}(t) = \text{Uniform}(T_{\text{min}}, T_{\text{max}}) + \epsilon_T$$
$$\overline{HR}(t) = \text{Uniform}(HR_{\text{min}}, HR_{\text{max}}) + \epsilon_{HR}$$
where $T_{\text{min}}, T_{\text{max}}$ and $HR_{\text{min}}, HR_{\text{max}}$ define the bounds for baseline vitals, and $\epsilon_T, \epsilon_{HR}$ are random noise values.

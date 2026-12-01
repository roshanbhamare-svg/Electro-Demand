# Software Requirements Specification (SRS)

## Electro-Demand: Deep Learning Electricity Load Forecasting System

**Version:** 1.0  
**Standard:** IEEE Std 830-1998 / ISO/IEC/IEEE 29148:2018  
**Project Tech Stack:** React.js (Vite), Tailwind CSS, Recharts, PapaParse, FastAPI (Python), PyTorch (GRU + MLP), scikit-learn, Pandas, NumPy, Joblib

---

## Table of Contents

1. [Introduction](#1-introduction)
   - 1.1 Purpose
   - 1.2 Scope
   - 1.3 Definitions, Acronyms, and Abbreviations
   - 1.4 References
   - 1.5 Overview
2. [Overall Description](#2-overall-description)
   - 2.1 Product Perspective
   - 2.2 Product Functions
   - 2.3 User Classes and Characteristics
   - 2.4 Operating Environment
   - 2.5 Design Constraints and Dependencies
3. [System Architecture & UML Diagrams](#3-system-architecture--uml-diagrams)
   - 3.1 Use Case Diagram
   - 3.2 Level 0 Context Data Flow Diagram (DFD)
   - 3.3 Level 1 Data Flow Diagram (DFD)
   - 3.4 Data Model & Feature Schema (ER Representation)
   - 3.5 Sequence Diagram
   - 3.6 Activity Diagram
4. [Specific Functional Requirements](#4-specific-functional-requirements)
   - 4.1 Module 1: CSV Ingestion, Parsing & Client-Side Preview
   - 4.2 Module 2: Data Cleaning & Validation Pipeline
   - 4.3 Module 3: Automated Feature Engineering & Scaling
   - 4.4 Module 4: GRU-MLP Multi-Step Inference Engine
   - 4.5 Module 5: Forecast Post-Processing & API Response
   - 4.6 Module 6: Interactive Visualization & Results Dashboard
5. [Non-Functional Requirements](#5-non-functional-requirements)
   - 5.1 Performance Requirements
   - 5.2 Model Accuracy & Data Integrity
   - 5.3 Security & Input Safety
   - 5.4 Reliability & Fault Tolerance
6. [Verification & Testing Plan](#6-verification--testing-plan)

---

## 1. Introduction

### 1.1 Purpose

This Software Requirements Specification (SRS) defines the functional and non-functional requirements for **Electro-Demand**, an end-to-end deep learning web application for short-term national electricity load forecasting. This document serves as the primary technical reference for system implementation, model integration, verification testing, and academic evaluation following the IEEE Std 830-1998 / ISO/IEC/IEEE 29148:2018 guidelines.

### 1.2 Scope

**Electro-Demand** is a client-server web application designed to forecast national electricity grid demand across a 6-hour future horizon (`T+1` through `T+6` hours) from historical hourly consumption and meteorological time-series data. Traditional grid management relies on reactive load balancing or single-step projections that fail to capture multi-hour consumption momentum and weather-driven thermal stress. Electro-Demand addresses this by:

- Ingesting historical hourly CSV datasets containing timestamps, national electricity demand (`nat_demand`), and optional weather metrics (`temperature`, `humidity`, `wind_speed`).
- Automatically cleaning, deduplicating, forward/backward-filling missing values, and applying Interquartile Range (IQR) outlier clipping to meteorological anomalies.
- Performing automated feature engineering, including cyclical time encodings (sine/cosine), multi-horizon demand lags (24h, 48h, 168h), rolling statistics (24h mean/std, 168h mean), and thermal stress indices (Cooling Degree Hours and Heating Degree Hours).
- Executing multi-step inference using a 2-layer PyTorch Gated Recurrent Unit (GRU) with a direct skip-connected Multi-Layer Perceptron (MLP) head over a 72-hour sliding window.
- Rendering an interactive dark-mode visualization combining the trailing 48 hours of historical demand with the 6-hour forecasted trajectory and tabular MW predictions.

### 1.3 Definitions, Acronyms, and Abbreviations

- **CDH:** Cooling Degree Hours (`max(temperature - 18.0, 0)`), measuring cooling energy demand.
- **CORS:** Cross-Origin Resource Sharing, HTTP mechanism enabling frontend-to-backend API requests across domains.
- **CSV:** Comma-Separated Values, the tabular input file format for historical time-series ingestion.
- **DFD:** Data Flow Diagram.
- **GRU:** Gated Recurrent Unit, a recurrent neural network architecture with update and reset gates.
- **HDH:** Heating Degree Hours (`max(18.0 - temperature, 0)`), measuring heating energy demand.
- **IQR:** Interquartile Range (`Q3 - Q1`), used for statistical outlier clipping.
- **MLP:** Multi-Layer Perceptron, a feedforward neural network head with skip connections.
- **MW:** Megawatts, the unit of measurement for national electricity demand.
- **RH:** Relative Humidity (%), automatically converted to Specific Humidity (`kg/kg`) when detected.
- **RMSE:** Root Mean Squared Error, the primary accuracy metric for evaluating forecast horizons.
- **SPA:** Single Page Application.

### 1.4 References

1. IEEE Std 830-1998: *IEEE Recommended Practice for Software Requirements Specifications*.
2. ISO/IEC/IEEE 29148:2018: *Systems and software engineering — Life cycle processes — Requirements engineering*.
3. FastAPI Framework Documentation: *REST APIs, Multipart File Uploads, and CORS Middleware*.
4. PyTorch Documentation: *`torch.nn.GRU`, `nn.Linear`, and CPU Inference (`torch.no_grad`)*.
5. scikit-learn Preprocessing Documentation: *`StandardScaler` and `MinMaxScaler` Persistence via Joblib*.
6. Recharts & PapaParse Documentation: *Client-Side CSV Parsing and Composed Time-Series Charting*.

### 1.5 Overview

The remainder of this document is organized into five sections:

- **Section 2** provides the high-level product perspective, user classes, operating environment, and design constraints.
- **Section 3** presents the system architecture and UML/DFD/data-schema diagrams.
- **Section 4** details the specific functional requirements organized into six system modules.
- **Section 5** outlines non-functional requirements including performance, model accuracy, security, and fault tolerance.
- **Section 6** defines the verification strategy and test case matrix.

---

## 2. Overall Description

### 2.1 Product Perspective

Electro-Demand is a stateless, decoupled client-server web application comprising three primary tiers:

- **Client Tier:** A React 19 Single Page Application (SPA) built with Vite and styled for dark-mode readability. It uses PapaParse for instant client-side CSV parsing and Recharts (`ComposedChart`) for rendering historical and forecasted electricity load curves.
- **Application & Preprocessing Tier:** A FastAPI Python backend (`ElectroDemand AI`) exposing RESTful endpoints (`GET /` and `POST /predict`). It orchestrates CSV ingestion, temporal sorting, weather fallback imputation, Magnus-Tetens humidity unit conversion, IQR clipping, 18-feature engineering, and `scikit-learn` scaling.
- **Inference & Artifact Tier:** An in-memory PyTorch `ElectroDemandModel` (2-layer GRU + skip-connected MLP) paired with pre-fitted `x_scaler.pkl` and `y_scaler.pkl` artifacts loaded at server startup.

```text
+-------------------------------------------------------------------------+
|                              Client Tier                                |
|         React 19 SPA (Vite) | PapaParse CSV Parser | Recharts UI        |
|   [ Grid Operator / Analyst ]      [ Researcher / Academic Reviewer ]   |
+-------------------------------------------------------------------------+
                                    |
                     HTTP REST (POST /predict, multipart/form-data)
                                    v
+-------------------------------------------------------------------------+
|                       FastAPI Backend Gateway                           |
|  - CSV Ingestion & Cleaning          - 18-Feature Engineering Pipeline  |
|  - Humidity Auto-Unit Conversion     - StandardScaler / MinMaxScaler    |
+-------------------------------------------------------------------------+
                  |                                      |
                  v                                      v
+-----------------------------------+  +----------------------------------+
|     PyTorch Inference Engine      |  |      Serialized Artifacts        |
|  ElectroDemandModel (GRU + MLP)   |  |  electrodemand_model.pth         |
|  72-Hour Window -> 6-Hour Output  |  |  x_scaler.pkl & y_scaler.pkl     |
+-----------------------------------+  +----------------------------------+
```

### 2.2 Product Functions

1. **Client-Side CSV Preview & Validation:** Parses uploaded `.csv` files in-browser via PapaParse, auto-detects timestamp and demand columns, and extracts the trailing 48 hours for immediate chart alignment.
2. **Sample CSV Guidance:** Displays a reference table illustrating the expected schema (`datetime`, `nat_demand`, `temperature`, `humidity`, `wind_speed`) prior to upload.
3. **Automated Data Cleaning:** Normalizes timestamp column aliases, sorts chronologically, removes duplicate timestamps, slices to the most recent 300 rows, and applies forward/backward fill (`ffill().bfill()`).
4. **Weather Fallback & Unit Correction:** Imputes missing weather columns with default baselines and automatically converts Relative Humidity (%) to Specific Humidity (`kg/kg`) when mean humidity exceeds `40`.
5. **18-Feature Engineering Pipeline:** Computes cyclical time encodings, 24h/48h/168h demand lags, 24h/168h rolling statistics, and thermal stress metrics (`cdh`, `hdh`).
6. **Multi-Step Deep Learning Inference:** Feeds the scaled `(1, 72, 18)` tensor into the 2-layer GRU + MLP model to generate 6 simultaneous hourly demand predictions.
7. **Interactive Forecast Visualization:** Renders a unified Recharts `ComposedChart` (48-hour historical series + 6-hour forecast series) alongside a formatted MW prediction table.

### 2.3 User Classes and Characteristics

| User Role | Profile | Key Capabilities |
| :--- | :--- | :--- |
| **Grid Operator / Energy Analyst** | Utility operations staff monitoring short-term regional or national load. | Uploads recent hourly consumption CSVs, inspects 6-hour demand trajectories, and reviews tabular MW forecasts for dispatch planning. |
| **ML Researcher / Developer** | Data scientists evaluating the GRU-MLP forecasting pipeline. | Tests model generalization on unseen CSV datasets, verifies feature scaling behavior, and monitors API health via `GET /`. |
| **Academic Evaluator** | Instructors or reviewers assessing system architecture and accuracy. | Reviews forecast curves, compares predicted MW values against expected trends, and validates end-to-end deployment. |

### 2.4 Operating Environment

- **Client Devices:** Any modern web browser (Chrome, Firefox, Safari, Edge) on desktop, tablet, or smartphone; frontend hosted on Vercel (`electro-demand.vercel.app`).
- **Backend Server:** Python 3.10+ (verified on Python 3.13) running FastAPI on Uvicorn ASGI server; backend hosted on Render (`electro-demand.onrender.com`, configurable via `VITE_API_URL`).
- **ML Runtime:** PyTorch (CPU execution via `map_location=torch.device('cpu')`), Pandas, NumPy, scikit-learn, and Joblib.
- **Storage:** Stateless filesystem-backed model weights (`electrodemand_model.pth`) and scalers (`x_scaler.pkl`, `y_scaler.pkl`); no persistent relational database required.

### 2.5 Design Constraints and Dependencies

- **Minimum Historical Row Constraint:** Because the pipeline computes a 168-hour lag/rolling window (`demand_lag168`, `demand_roll168_mean`) and slices a `72`-hour sequence (`WINDOW = 72`), the input CSV must contain at least `240` valid hourly rows (`168 + 72`) after cleaning.
- **Stateless Memory Optimization:** To bound memory and latency on cloud hosting, the backend retains at most the latest `300` rows of the uploaded CSV prior to feature engineering.
- **Scaler Alignment:** The 12 continuous/lag/rolling/thermal features must strictly match the column order expected by `x_scaler.pkl`, while the 6 cyclical time features bypass scaling.
- **CPU-Only Production Inference:** Production deployment must run inference on CPU without requiring CUDA GPUs.

---

## 3. System Architecture & UML Diagrams

### 3.1 Use Case Diagram

The use case diagram illustrates the interactions between the primary user actors and the Electro-Demand system functions.

```mermaid
flowchart LR
    User(["Grid Operator / Analyst"])
    Researcher(["ML Researcher / Evaluator"])

    subgraph ElectroDemand["Electro-Demand Forecasting System"]
        UC1(("View Sample CSV Schema"))
        UC2(("Upload Historical CSV"))
        UC3(("Preview Past 48h Load"))
        UC4(("Trigger 6-Hour Forecast"))
        UC5(("View Forecast Chart & Table"))
        UC6(("Reset / Upload New File"))
        UC7(("Check Backend Health"))
    end

    User --> UC1
    User --> UC2
    User --> UC3
    User --> UC4
    User --> UC5
    User --> UC6
    Researcher --> UC2
    Researcher --> UC4
    Researcher --> UC5
    Researcher --> UC7
```

### 3.2 Level 0 Context Data Flow Diagram (DFD)

The Level 0 Context DFD defines the boundary between external actors/artifacts and the core Electro-Demand system.

```mermaid
flowchart TB
    User["Grid Operator / Analyst"]
    Artifacts["Model & Scaler Artifacts<br/>(.pth, .pkl)"]
    System(("Electro-Demand<br/>Core System"))

    User -->|"1. Historical Hourly CSV File"| System
    System -->|"2. Interactive 48h+6h Chart & MW Table"| User
    Artifacts -->|"3. Pre-trained GRU Weights & Scalers"| System
    User -->|"4. Health Check Request (GET /)"| System
    System -->|"5. Service Status JSON"| User
```

### 3.3 Level 1 Data Flow Diagram (DFD)

The Level 1 DFD decomposes the system into its core processing stages and artifact stores.

```mermaid
flowchart TB
    User["Grid Operator / Analyst"]

    P1(("1.0 CSV Ingestion<br/>& Client Preview"))
    P2(("2.0 Data Cleaning<br/>& Validation"))
    P3(("3.0 Feature Engineering<br/>& Scaling"))
    P4(("4.0 GRU-MLP<br/>Inference Engine"))
    P5(("5.0 Inverse Transform<br/>& JSON Formatting"))

    D1[("D1: x_scaler.pkl<br/>(StandardScaler)")]
    D2[("D2: electrodemand_model.pth<br/>(PyTorch GRU+MLP)")]
    D3[("D3: y_scaler.pkl<br/>(MinMaxScaler)")]

    User -->|"Raw CSV"| P1
    P1 -->|"Multipart CSV Upload"| P2
    P2 -->|"Cleaned 300-Row DataFrame"| P3
    D1 -->|"Scale 12 Features"| P3
    P3 -->|"Tensor (1, 72, 18)"| P4
    D2 -->|"Load Weights"| P4
    P4 -->|"Scaled Output (1, 6)"| P5
    D3 -->|"Inverse Transform to MW"| P5
    P5 -->|"Forecast JSON (T+1..T+6)"| User
```

### 3.4 Data Model & Feature Schema (ER Representation)

Because Electro-Demand is a stateless ML inference system, its data model defines the logical schemas for CSV input, engineered feature vectors, serialized model artifacts, and the forecast response payload.

```mermaid
erDiagram
    RAW_CSV_INPUT {
        datetime timestamp "Detected from timestamp/time/date/datetime"
        float nat_demand "Required hourly load (MW)"
        float temperature "Optional, fallback 28.0 C"
        float humidity "Optional, fallback 0.018 kg/kg or auto-converted"
        float wind_speed "Optional, fallback 3.0"
    }

    ENGINEERED_FEATURE_VECTOR {
        float scaled_features "12 cols: demand, weather, lags(24/48/168), rolling, cdh, hdh"
        float cyclical_features "6 cols: hour/dow/month sin & cos (unscaled)"
    }

    MODEL_ARTIFACTS {
        string model_file "electrodemand_model.pth (GRU 2x256 + MLP 274->256->6)"
        string x_scaler_file "x_scaler.pkl (12-feature StandardScaler)"
        string y_scaler_file "y_scaler.pkl (1-feature MinMaxScaler)"
    }

    FORECAST_RESPONSE {
        string status "success"
        datetime last_historical_timestamp "ISO 8601 anchor timestamp"
        json forecast_array "6 items: {timestamp, predicted_demand_mw}"
    }

    RAW_CSV_INPUT ||--o{ ENGINEERED_FEATURE_VECTOR : "transforms into (72x18 window)"
    MODEL_ARTIFACTS ||--|| ENGINEERED_FEATURE_VECTOR : "scales & infers"
    ENGINEERED_FEATURE_VECTOR ||--|| FORECAST_RESPONSE : "produces 6-hr horizon"
```

### 3.5 Sequence Diagram

This sequence diagram illustrates the end-to-end critical path from CSV selection in the React frontend to 6-hour forecast rendering.

```mermaid
sequenceDiagram
    actor User as Grid Operator
    participant UI as React Frontend (Vite)
    participant Parser as PapaParse (Browser)
    participant API as FastAPI Backend
    participant Pipe as Feature & Scaling Pipeline
    participant Model as PyTorch GRU-MLP Model

    User->>UI: Select / Drag Historical CSV
    UI->>Parser: Parse CSV in browser
    Parser-->>UI: Return sorted trailing 48h demand points
    User->>UI: Click "Predict Next 6 Hours"
    UI->>API: POST /predict (multipart/form-data)
    API->>API: Read CSV, detect timestamp, sort, slice last 300 rows
    API->>Pipe: Apply weather fallbacks, RH->Specific Humidity, IQR clipping
    Pipe->>Pipe: Compute cyclical, lag (24/48/168), rolling, CDH/HDH features
    Pipe->>Pipe: Check rows >= 72, slice last 72, scale 12 cols + concat 6 cols
    Pipe->>Model: Forward pass Tensor(1, 72, 18) under torch.no_grad()
    Model-->>API: Scaled predictions (1, 6)
    API->>API: y_scaler.inverse_transform(), round(2), generate T+1..T+6 timestamps
    API-->>UI: HTTP 200 JSON {status, last_historical_timestamp, forecast[]}
    UI->>UI: Merge 48h historical + 6h forecast into Recharts ComposedChart
    UI-->>User: Render interactive chart & forecast MW table
```

### 3.6 Activity Diagram

The activity diagram captures the backend validation, preprocessing, error-handling, and inference decision flow.

```mermaid
flowchart TD
    Start(["User Uploads CSV to POST /predict"]) --> CheckLoaded{"Model & Scalers Loaded?"}
    CheckLoaded -- No --> Err500["Return HTTP 500: Artifacts Not Loaded"]
    CheckLoaded -- Yes --> ParseCSV["Read CSV into Pandas DataFrame"]
    ParseCSV --> CheckCols{"timestamp & nat_demand Present?"}
    CheckCols -- No --> Err400A["Return HTTP 400: Missing Required Column"]
    CheckCols -- Yes --> CleanData["Sort, Deduplicate, Slice Last 300 Rows, ffill/bfill"]
    CleanData --> WeatherCheck["Apply Weather Fallbacks & Check Mean Humidity > 40"]
    WeatherCheck -- Yes --> ConvertRH["Convert RH (%) to Specific Humidity (kg/kg)"]
    WeatherCheck -- No --> ClipIQR["Apply 1.5x IQR Outlier Clipping"]
    ConvertRH --> ClipIQR
    ClipIQR --> FeatEng["Compute Cyclical, Lags, Rolling Stats, CDH & HDH, Drop NaNs"]
    FeatEng --> CheckWindow{"Remaining Rows >= 72?"}
    CheckWindow -- No --> Err400B["Return HTTP 400: Insufficient Data (< 72 rows)"]
    CheckWindow -- Yes --> Scale["Slice Last 72 Rows, Scale 12 Cols, Concat 6 Cyclical Cols"]
    Scale --> Infer["Run GRU-MLP Inference (torch.no_grad)"]
    Infer --> Post["Inverse Transform via y_scaler, Round to 2 Decimals"]
    Post --> Format["Generate 6 Hourly ISO Timestamps & Return HTTP 200 JSON"]
    Format --> End(["Forecast Rendered in Frontend"])
```

---

## 4. Specific Functional Requirements

### 4.1 Module 1: CSV Ingestion, Parsing & Client-Side Preview

- **FR-ING-01:** The frontend shall provide a drag-and-drop and click-to-browse file upload zone accepting `.csv` files (`accept=".csv"`).
- **FR-ING-02:** Upon file selection, the client shall parse the CSV locally using PapaParse (`header: true`, `dynamicTyping: true`, `skipEmptyLines: true`) and auto-detect timestamp columns (`timestamp`, `time`, `date`, `datetime`, `date_time`) and demand columns (`nat_demand`, `demand`, `load`).
- **FR-ING-03:** The client shall sort parsed records chronologically and extract the trailing 48 records for seamless chart continuity with the upcoming 6-hour forecast.
- **FR-ING-04:** Prior to prediction, the frontend shall display a Sample CSV Structure reference table showing expected column names and sample hourly values.

### 4.2 Module 2: Data Cleaning & Validation Pipeline

- **FR-CLN-01:** The backend `POST /predict` endpoint shall accept a multipart CSV upload, read it into memory as a Pandas DataFrame, and return `HTTP 400` if CSV parsing fails.
- **FR-CLN-02:** The backend shall automatically normalize case-insensitive timestamp column aliases (`timestamp`, `time`, `date`, `datetime`, `date_time`) to `timestamp` and require the presence of `nat_demand`, returning `HTTP 400` if either is missing.
- **FR-CLN-03:** The backend shall parse `timestamp` to datetime, sort records in ascending chronological order, drop duplicate timestamps, and retain at most the latest `300` rows for processing efficiency.
- **FR-CLN-04:** The backend shall apply forward-fill followed by backward-fill (`ffill().bfill()`) for missing values and drop any remaining rows where `nat_demand` is null.

### 4.3 Module 3: Automated Feature Engineering & Scaling

- **FR-FEAT-01:** If `temperature`, `humidity`, or `wind_speed` columns are absent or contain nulls, the pipeline shall apply fallback defaults (`28.0`, `0.018`, and `3.0`, respectively).
- **FR-FEAT-02:** If the mean of `humidity` exceeds `40`, the pipeline shall automatically convert Relative Humidity (%) to Specific Humidity (`kg/kg`) using the Magnus-Tetens saturation vapor pressure formula.
- **FR-FEAT-03:** The pipeline shall clip outliers in `temperature`, `humidity`, and `wind_speed` to `[Q1 - 1.5 * IQR, Q3 + 1.5 * IQR]`.
- **FR-FEAT-04:** The pipeline shall compute 6 cyclical time features (`hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`, `month_sin`, `month_cos`), 3 demand lags (`demand_lag24`, `demand_lag48`, `demand_lag168`), 3 rolling statistics (`demand_roll24_mean`, `demand_roll24_std`, `demand_roll168_mean`), and 2 thermal stress metrics (`cdh`, `hdh`), then drop NaN rows generated by lag/rolling shifts.
- **FR-FEAT-05:** After verifying at least `72` clean rows remain (returning `HTTP 400` otherwise), the pipeline shall slice the trailing `72` rows, scale the 12 continuous/lag/rolling/thermal columns using `x_scaler.pkl`, and horizontally concatenate the 6 unscaled cyclical columns to form a `(1, 72, 18)` `float32` tensor.

### 4.4 Module 4: GRU-MLP Multi-Step Inference Engine

- **FR-INF-01:** At server startup (`@app.on_event("startup")`), the backend shall load `x_scaler.pkl`, `y_scaler.pkl`, and `electrodemand_model.pth` into memory using `map_location=torch.device('cpu')` and set `model.eval()`.
- **FR-INF-02:** The `ElectroDemandModel` shall process the `(1, 72, 18)` input tensor through a 2-layer GRU (`input_size=18`, `hidden_size=256`, `num_layers=2`, `batch_first=True`).
- **FR-INF-03:** The model shall concatenate the final GRU hidden state (`256` dims) with the final timestep input features (`18` dims) via a skip connection (`274` dims) and pass the combined vector through an MLP (`Linear(274, 256) -> ReLU -> Dropout(0.2) -> Linear(256, 6) -> Sigmoid`).
- **FR-INF-04:** Inference shall execute inside a `torch.no_grad()` context to prevent gradient tracking overhead.

### 4.5 Module 5: Forecast Post-Processing & API Response

- **FR-POST-01:** The backend shall inverse-transform the 6 scaled model outputs back to Megawatts (MW) using `y_scaler.pkl` and round each value to 2 decimal places.
- **FR-POST-02:** The backend shall generate 6 hourly ISO-8601 timestamps starting at `last_timestamp + 1 hour` (`freq='h'`).
- **FR-POST-03:** The backend shall return an `HTTP 200` JSON payload containing `status: "success"`, `last_historical_timestamp`, and `forecast` (an array of 6 `{timestamp, predicted_demand_mw}` objects).

### 4.6 Module 6: Interactive Visualization & Results Dashboard

- **FR-UI-01:** Upon receiving a valid forecast response, the frontend shall transition from the upload view to the results view and render a responsive Recharts `ComposedChart` spanning 48 historical hours and 6 forecasted hours.
- **FR-UI-02:** To ensure visual continuity, the frontend shall anchor the first point of the forecast curve to the final historical demand value.
- **FR-UI-03:** The frontend shall display a dark-themed tabular breakdown listing each future ISO timestamp alongside its `predicted_demand_mw` formatted to two decimal places.
- **FR-UI-04:** The frontend shall provide an **"Upload New File"** action that resets all client state (`file`, `historicalData`, `forecastData`, `error`) to allow immediate subsequent forecasts.

---

## 5. Non-Functional Requirements

### 5.1 Performance Requirements

- **NFR-PERF-01:** End-to-end backend preprocessing, feature engineering, and PyTorch CPU inference for a 300-row slice shall complete in under `2.0` seconds (`t <= 2000 ms`) once the server is warm.
- **NFR-PERF-02:** Client-side CSV parsing and 48-hour chart preparation via PapaParse shall complete in under `500` ms for standard hourly datasets.
- **NFR-PERF-03:** Initial frontend page load and render on Vercel shall not exceed `1.5` seconds on standard broadband connections.

### 5.2 Model Accuracy & Data Integrity

- **NFR-ACC-01:** On the held-out chronological test split of the `48,048`-row `continuous dataset.csv`, the production 6-hour GRU-MLP model shall achieve horizon RMSEs consistent with benchmarked training validation (`Hour +1: ~31.05 MW`, `Hour +2: ~44.79 MW`, `Hour +3: ~56.05 MW`, `Hour +4: ~66.84 MW`, `Hour +5: ~74.82 MW`, `Hour +6: ~80.39 MW`).
- **NFR-ACC-02:** All feature engineering steps (cyclical encoding, lag shifts, rolling windows, CDH/HDH, and scaling order) in `backend/main.py` shall remain strictly consistent with the training notebook (`final6hrpredictionelectricityload.ipynb`).
- **NFR-ACC-03:** Weather anomalies shall be bounded via 1.5× IQR clipping so extreme sensor spikes do not destabilize `StandardScaler` z-scores.

### 5.3 Security & Input Safety

- **NFR-SEC-01:** The backend shall validate uploaded CSV structure and column types before tensor conversion, rejecting malformed payloads with descriptive `HTTP 400` responses rather than unhandled server exceptions.
- **NFR-SEC-02:** Uploaded CSV files shall be processed strictly in memory (`io.BytesIO`) without writing untrusted user files to server disk.
- **NFR-SEC-03:** The backend shall configure FastAPI `CORSMiddleware` to allow authorized browser origins to invoke `POST /predict` and `GET /`.

### 5.4 Reliability & Fault Tolerance

- **NFR-REL-01:** If weather columns (`temperature`, `humidity`, `wind_speed`) are missing from an uploaded CSV, the pipeline shall degrade gracefully using domain-calibrated fallback constants rather than failing.
- **NFR-REL-02:** If the backend is unreachable (e.g., Render cold start or network interruption), the frontend shall catch `"Failed to fetch"` errors and display a clear, actionable message to the user.
- **NFR-REL-03:** If model or scaler artifacts fail to load at startup, `POST /predict` shall return `HTTP 500` with a clear diagnostic message instead of crashing the ASGI worker.

---

## 6. Verification & Testing Plan

The system requirements are validated through unit, integration, and end-to-end verification tests covering preprocessing, model inference, API contracts, and UI rendering:

| Test ID | Target Component | Test Description | Expected Result |
| :--- | :--- | :--- | :--- |
| **TC-HEALTH-01** | Health Endpoint | Send `GET /` to FastAPI backend | `HTTP 200` with `{"status": "online", "project": "ElectroDemand AI"}` |
| **TC-ING-01** | CSV Validation | Upload valid hourly CSV with `>= 240` rows and `datetime` + `nat_demand` | `HTTP 200` with `status: "success"` and 6 forecast items |
| **TC-ING-02** | CSV Validation | Upload CSV missing `timestamp` / `datetime` alias column | `HTTP 400` rejecting request with missing timestamp column detail |
| **TC-ING-03** | CSV Validation | Upload CSV missing `nat_demand` column | `HTTP 400` rejecting request with missing `nat_demand` detail |
| **TC-CLN-01** | Row Sufficiency | Upload CSV with fewer than `240` rows (`< 72` rows after 168h lag drop) | `HTTP 400` reporting insufficient usable data (`< 72` rows) |
| **TC-FEAT-01** | Humidity Conversion | Upload CSV with Relative Humidity (`mean > 40`, e.g., `65%–80%`) | Pipeline auto-converts RH to Specific Humidity (`kg/kg`) without error |
| **TC-FEAT-02** | Weather Fallbacks | Upload CSV containing only `timestamp` and `nat_demand` | Pipeline applies default weather fallbacks and completes inference |
| **TC-INF-01** | GRU-MLP Engine | Run inference on 72×18 tensor from test dataset | Output shape `(1, 6)` inverse-transformed to 6 rounded MW values |
| **TC-POST-01** | Timestamp Continuity | Inspect `forecast` timestamps relative to `last_historical_timestamp` | 6 consecutive hourly timestamps (`T+1h` to `T+6h`) in ISO 8601 format |
| **TC-UI-01** | Frontend Charting | Upload CSV in React UI and click "Predict Next 6 Hours" | Recharts renders 48h historical + 6h forecast curve and 6-row MW table |
| **TC-UI-02** | Error Handling | Trigger prediction while backend is offline or unreachable | UI displays user-friendly network unreachable message and re-enables button |

import io
import os
import joblib
import torch
import numpy as np
import pandas as pd
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="ElectroDemand AI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables
model = None
x_scaler = None
y_scaler = None

import torch.nn as nn

class ElectroDemandModel(nn.Module):
    def __init__(self):
        super(ElectroDemandModel, self).__init__()
        self.gru = nn.GRU(input_size=18, hidden_size=256, num_layers=2, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(274, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 6),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        gru_out, _ = self.gru(x)
        last_hidden = gru_out[:, -1, :]
        last_input = x[:, -1, :]
        combined = torch.cat((last_hidden, last_input), dim=1)
        return self.mlp(combined)

@app.on_event("startup")
async def startup_event():
    global model, x_scaler, y_scaler
    print("--- SERVER STARTUP ---")
    try:
        if os.path.exists("x_scaler.pkl"):
            x_scaler = joblib.load("x_scaler.pkl")
            print("[✓] x_scaler loaded.")
        else:
            print("[X] x_scaler.pkl not found!")
            
        if os.path.exists("y_scaler.pkl"):
            y_scaler = joblib.load("y_scaler.pkl")
            print("[✓] y_scaler loaded.")
        else:
            print("[X] y_scaler.pkl not found!")
    except Exception as e:
        print(f"[ERROR] Could not load scalers: {e}")
        
    try:
        if os.path.exists("electrodemand_model.pth"):
            model = ElectroDemandModel()
            state_dict = torch.load("electrodemand_model.pth", map_location=torch.device('cpu'))
            model.load_state_dict(state_dict)
            model.eval()
            print("[✓] PyTorch model loaded successfully.")
        else:
            print("[X] electrodemand_model.pth not found!")
    except Exception as e:
        print(f"[ERROR] Could not load model: {e}")


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    print("[Pipeline] Starting Feature Engineering...")
    # Weather Fallbacks
    df['temperature'] = df.get('temperature', pd.Series([28.0]*len(df))).fillna(28.0)
    df['humidity'] = df.get('humidity', pd.Series([0.018]*len(df))).fillna(0.018)
    df['wind_speed'] = df.get('wind_speed', pd.Series([3.0]*len(df))).fillna(3.0)
    print("[Pipeline] Weather fallbacks applied.")

    # Auto-Unit Correction for Humidity
    if df['humidity'].mean() > 40:
        T = df['temperature']
        RH = df['humidity']
        e_s = 6.112 * np.exp((17.67 * T) / (T + 243.5))
        e = e_s * (RH / 100.0)
        q_g_kg = (622 * e) / (1013.25 - 0.378 * e)
        df['humidity'] = q_g_kg / 1000.0
        print("[Pipeline] Humidity auto-converted from RH to Specific Humidity.")

    # Outlier Clipping (IQR) for weather anomalies
    for col in ['temperature', 'humidity', 'wind_speed']:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        df[col] = df[col].clip(lower=Q1 - 1.5 * IQR, upper=Q3 + 1.5 * IQR)
    print("[Pipeline] IQR outlier clipping complete.")

    # Cyclical Time Encoding
    dt = df['timestamp'].dt
    df['hour_sin'] = np.sin(2 * np.pi * dt.hour / 24)
    df['hour_cos'] = np.cos(2 * np.pi * dt.hour / 24)
    df['dow_sin'] = np.sin(2 * np.pi * dt.dayofweek / 7)
    df['dow_cos'] = np.cos(2 * np.pi * dt.dayofweek / 7)
    df['month_sin'] = np.sin(2 * np.pi * dt.month / 12)
    df['month_cos'] = np.cos(2 * np.pi * dt.month / 12)
    print("[Pipeline] Cyclical encoding complete.")

    # Lag & Rolling Features
    if 'nat_demand' in df.columns:
        df['demand_lag24'] = df['nat_demand'].shift(24)
        df['demand_lag48'] = df['nat_demand'].shift(48)
        df['demand_lag168'] = df['nat_demand'].shift(168)
        df['demand_roll24_mean'] = df['nat_demand'].rolling(window=24).mean()
        df['demand_roll24_std'] = df['nat_demand'].rolling(window=24).std()
        df['demand_roll168_mean'] = df['nat_demand'].rolling(window=168).mean()
        print("[Pipeline] Lag and rolling features computed.")
    else:
        print("[Warning] 'nat_demand' missing, skipping lag features.")

    # Thermal Stress Metrics
    df['cdh'] = np.maximum(df['temperature'] - 18.0, 0)
    df['hdh'] = np.maximum(18.0 - df['temperature'], 0)
    print("[Pipeline] Thermal stress metrics computed.")

    df_clean = df.dropna().reset_index(drop=True)
    print(f"[Pipeline] Dropped NaNs. Remaining rows: {len(df_clean)}")
    return df_clean


@app.get("/")
def health_check():
    return {"status": "online", "project": "ElectroDemand AI"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    print(f"\n--- NEW PREDICTION REQUEST: {file.filename} ---")
    if model is None or x_scaler is None or y_scaler is None:
        raise HTTPException(status_code=500, detail="Models/Scalers not fully loaded on backend.")

    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
        print(f"[Step 1] CSV loaded in memory. Shape: {df.shape}")
    except Exception as e:
        print(f"[ERROR Step 1] {str(e)}")
        raise HTTPException(status_code=400, detail=f"Failed to read CSV: {str(e)}")

    try:
        if 'timestamp' not in df.columns:
            possible_time_cols = [c for c in df.columns if c.lower() in ['timestamp', 'time', 'date', 'datetime', 'date_time']]
            if possible_time_cols:
                df = df.rename(columns={possible_time_cols[0]: 'timestamp'})
            else:
                raise HTTPException(status_code=400, detail=f"CSV must contain a 'timestamp' column. Found columns: {list(df.columns)}")
            
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.sort_values('timestamp')
        df = df.drop_duplicates(subset=['timestamp'])
        
        # Optimization: Only keep the last 300 rows to speed up processing.
        # We need 72 for the window + 168 for the max lag/rolling = 240 rows minimum.
        if len(df) > 300:
            df = df.iloc[-300:].copy()
            
        df = df.ffill().bfill()
        
        if 'nat_demand' in df.columns:
            df = df.dropna(subset=['nat_demand'])
        else:
            raise HTTPException(status_code=400, detail="CSV must contain a 'nat_demand' column.")
        print(f"[Step 2] Basic cleaning done. Shape: {df.shape}")
    except Exception as e:
        print(f"[ERROR Step 2] {str(e)}")
        raise HTTPException(status_code=400, detail=f"Data cleaning failed: {str(e)}")

    try:
        feat_df_clean = engineer_features(df)
        print("[Step 3] Feature engineering successful.")
    except Exception as e:
        print(f"[ERROR Step 3] {str(e)}")
        raise HTTPException(status_code=500, detail=f"Feature engineering failed: {str(e)}")
    
    WINDOW = 72
    if len(feat_df_clean) < WINDOW:
        print(f"[ERROR Step 4] Insufficient data. Expected 72, got {len(feat_df_clean)}.")
        raise HTTPException(
            status_code=400, 
            detail=f"Insufficient usable data after rolling/lag shifts. Need {WINDOW} rows, got {len(feat_df_clean)}."
        )
    print(f"[Step 4] Row sufficiency check passed ({len(feat_df_clean)} >= 72).")
    
    try:
        feat_df_window = feat_df_clean.iloc[-WINDOW:]
        last_timestamp = feat_df_window['timestamp'].iloc[-1]
        features_df = feat_df_window.drop(columns=['timestamp']) if 'timestamp' in feat_df_window.columns else feat_df_window.copy()
        
        scale_cols = ['nat_demand', 'temperature', 'humidity', 'wind_speed', 'demand_lag24', 'demand_lag48', 'demand_lag168', 'demand_roll24_mean', 'demand_roll24_std', 'demand_roll168_mean', 'cdh', 'hdh']
        cyclical_cols = ['hour_sin', 'hour_cos', 'dow_sin', 'dow_cos', 'month_sin', 'month_cos']
        
        try:
            X_scaled_part = x_scaler.transform(features_df[scale_cols])
            X_pass_part = features_df[cyclical_cols].values
            X_scaled = np.hstack((X_scaled_part, X_pass_part))
        except ValueError as ve:
            raise HTTPException(status_code=400, detail=f"Scaling failed during array concat: {str(ve)}")
            
        X_tensor = torch.tensor(X_scaled, dtype=torch.float32).unsqueeze(0)
        print(f"[Step 5] Slicing and scaling successful. Tensor shape: {X_tensor.shape}")
    except Exception as e:
        print(f"[ERROR Step 5] {str(e)}")
        raise HTTPException(status_code=400, detail=f"Scaling failed: {str(e)}")

    try:
        with torch.no_grad():
            predictions_scaled = model(X_tensor)
        print(f"[Step 6] Model inference successful. Output shape: {predictions_scaled.shape}")
    except Exception as e:
        print(f"[ERROR Step 6] {str(e)}")
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")
        
    try:
        preds_np = predictions_scaled.cpu().numpy()
        
        if preds_np.ndim == 2 and preds_np.shape[1] > 1:
            preds_np = preds_np.reshape(-1, 1)
            predictions_mw = y_scaler.inverse_transform(preds_np).flatten()
        else:
            predictions_mw = y_scaler.inverse_transform(preds_np).flatten()
            
        predictions_mw = predictions_mw[:6]
        predictions_mw = np.round(predictions_mw, 2)
        print("[Step 7] Inverse transform and post-processing successful.")
    except Exception as e:
        print(f"[ERROR Step 7] {str(e)}")
        raise HTTPException(status_code=500, detail=f"Inverse transform failed: {str(e)}")
        
    try:
        future_timestamps = pd.date_range(
            start=last_timestamp + pd.Timedelta(hours=1),
            periods=len(predictions_mw),
            freq='h'
        )
        
        forecast_array = [
            {"timestamp": ts.isoformat(), "predicted_demand_mw": float(pred)} 
            for ts, pred in zip(future_timestamps, predictions_mw)
        ]
        print("[Step 8] Response successfully formatted.")
    except Exception as e:
        print(f"[ERROR Step 8] {str(e)}")
        raise HTTPException(status_code=500, detail=f"Formatting failed: {str(e)}")
    
    return {
        "status": "success",
        "last_historical_timestamp": last_timestamp.isoformat(),
        "forecast": forecast_array
    }

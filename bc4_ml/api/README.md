# BC4 ML Prediction API

FastAPI service serving trained BC4 ML models for thermal comfort prediction and energy consumption forecasting.

## Setup

```bash
# From bc4_ml/ directory
pip install fastapi uvicorn

# Start the server
uvicorn api.main:app --reload --port 8000
```

## Endpoints

### GET /health

Check if models are loaded.

```bash
curl http://localhost:8000/health
```

Response:
```json
{
  "status": "ok",
  "thermal_model_loaded": true,
  "energy_model_loaded": true
}
```

### POST /predict/thermal

Predict thermal comfort vote from sensor readings.

```bash
curl -X POST http://localhost:8000/predict/thermal \
  -H "Content-Type: application/json" \
  -d '{
    "indoor_temp": 22.5,
    "indoor_rh": 45.0,
    "outdoor_temp": 15.0,
    "hour": 14,
    "day_of_week": 2,
    "season_code": 1
  }'
```

Response:
```json
{
  "predicted_vote": 0,
  "vote_label": "neutral",
  "probabilities": {
    "cool": 0.15,
    "neutral": 0.65,
    "warm": 0.20
  },
  "model": "flaml_thermal_interp_extra_tree"
}
```

**Vote scale:** -2=cold, -1=cool, 0=neutral, 1=warm, 2=hot

### POST /predict/energy

Predict energy consumption from time and lag features.

```bash
curl -X POST http://localhost:8000/predict/energy \
  -H "Content-Type: application/json" \
  -d '{
    "hour": 14,
    "day_of_week": 2,
    "month": 5,
    "season_code": 1,
    "tariff_code": 1,
    "outdoor_temp": 15.0,
    "energy_lag_1h": 350.0,
    "energy_lag_24h": 280.0,
    "energy_rolling_24h_mean": 310.0
  }'
```

Response:
```json
{
  "predicted_wh": 320.5,
  "predicted_kwh": 0.3205,
  "model": "flaml_energy_lgbm"
}
```

## Interactive Docs

Once running, visit:
- **Swagger UI:** http://localhost:8000/docs
- **ReDoc:** http://localhost:8000/redoc

## Models

| Endpoint | Model | File | Metrics |
|----------|-------|------|---------|
| /predict/thermal | FLAML Extra Trees | `flaml_thermal_interp_extra_tree.joblib` | Acc=0.80, F1=0.71 |
| /predict/energy | FLAML LightGBM | `flaml_energy_lgbm.joblib` | RMSE=82.2 Wh, R²=0.32 |

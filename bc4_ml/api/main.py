"""FastAPI application for BC4 ML model serving.

Endpoints:
  GET  /health              — model status check
  POST /predict/thermal     — predict thermal comfort vote from sensor readings
  POST /predict/energy      — predict energy consumption from features

Run:
  uvicorn api.main:app --reload --port 8000
"""

import sys
import os
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

# Add bc4_ml root to path
BC4_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BC4_DIR))

from api.schemas import (
    ThermalRequest,
    ThermalResponse,
    EnergyRequest,
    EnergyResponse,
    HealthResponse,
    IEQRequest,
    IEQResponse,
    SetpointRequest,
    SetpointResponse,
    StrategyBlockResult,
    Energy24hResult,
)
from config import MODELS_DIR

# -- Model loading -----------------------------------------------------------

THERMAL_MODEL_PATH = MODELS_DIR / "flaml_thermal_interp_extra_tree.joblib"
ENERGY_MODEL_PATH = MODELS_DIR / "flaml_energy_lgbm.joblib"

THERMAL_FEATURES = ["indoor_temp", "indoor_rh", "outdoor_temp",
                    "hour", "day_of_week", "season_code"]
ENERGY_FEATURES = ["hour", "day_of_week", "month", "season_code",
                   "tariff_code", "outdoor_temp",
                   "energy_lag_1h", "energy_lag_24h", "energy_rolling_24h_mean"]

VOTE_LABELS = {
    -2: "cold",
    -1: "cool",
    0: "neutral",
    1: "warm",
    2: "hot",
}

thermal_model = None
energy_model = None


def load_models():
    global thermal_model, energy_model
    if THERMAL_MODEL_PATH.exists():
        thermal_model = joblib.load(THERMAL_MODEL_PATH)
    if ENERGY_MODEL_PATH.exists():
        energy_model = joblib.load(ENERGY_MODEL_PATH)


# -- FastAPI app -------------------------------------------------------------

app = FastAPI(
    title="BC4 ML Prediction API",
    description="Thermal comfort vote classification and energy consumption regression",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:3001", "http://127.0.0.1:3000", "http://127.0.0.1:3001"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup():
    load_models()


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        thermal_model_loaded=thermal_model is not None,
        energy_model_loaded=energy_model is not None,
    )


@app.post("/predict/thermal", response_model=ThermalResponse)
def predict_thermal(req: ThermalRequest):
    if thermal_model is None:
        raise HTTPException(status_code=503, detail="Thermal model not loaded")

    row = pd.DataFrame([{
        "indoor_temp": req.indoor_temp,
        "indoor_rh": req.indoor_rh,
        "outdoor_temp": req.outdoor_temp,
        "hour": req.hour,
        "day_of_week": req.day_of_week,
        "season_code": req.season_code,
    }])

    pred = int(thermal_model.predict(row)[0])
    pred = max(-2, min(2, pred))  # clip to valid range

    probs = {}
    if hasattr(thermal_model, "predict_proba"):
        proba = thermal_model.predict_proba(row)[0]
        classes = thermal_model.classes_
        for cls, p in zip(classes, proba):
            label = int(cls)
            if -2 <= label <= 2:
                probs[VOTE_LABELS.get(label, str(label))] = round(float(p), 4)

    return ThermalResponse(
        predicted_vote=pred,
        vote_label=VOTE_LABELS.get(pred, str(pred)),
        probabilities=probs,
        model="flaml_thermal_interp_extra_tree",
    )


@app.post("/predict/energy", response_model=EnergyResponse)
def predict_energy(req: EnergyRequest):
    if energy_model is None:
        raise HTTPException(status_code=503, detail="Energy model not loaded")

    row = pd.DataFrame([{
        "hour": req.hour,
        "day_of_week": req.day_of_week,
        "month": req.month,
        "season_code": req.season_code,
        "tariff_code": req.tariff_code,
        "outdoor_temp": req.outdoor_temp,
        "energy_lag_1h": req.energy_lag_1h,
        "energy_lag_24h": req.energy_lag_24h,
        "energy_rolling_24h_mean": req.energy_rolling_24h_mean,
    }])

    pred_wh = float(energy_model.predict(row)[0])
    pred_wh = max(0, pred_wh)  # no negative energy

    return EnergyResponse(
        predicted_wh=round(pred_wh, 2),
        predicted_kwh=round(pred_wh / 1000, 4),
        model="flaml_energy_lgbm",
    )


# -- IEQ evaluation -----------------------------------------------------------
# Weighting scheme: Leccese, Rocca, Salvadori, Belloni, Buratti (2021)
# "Towards a holistic approach to indoor environmental quality assessment:
#  Weighting schemes to combine effects of multiple environmental factors"
# Energy and Buildings, 245, 111056. DOI: 10.1016/j.enbuild.2021.111056
# Dwelling scheme: TH=0.45, AQ=0.30, AC=0.15, LT=0.10
#
# Thermal domain: TSV-first (user-specific, data-driven from ML model).
# Fallback: sPMVopt (Morresi et al. 2026, DOI: 10.1088/1361-6501/ae8290)
# — optimized simplified PMV with dynamic clothing estimation and
#   climate-specific coefficients calibrated on ASHRAE GTCDB-II.

# IEQ domain weights (dwelling, Leccese et al. 2021)
IEQ_WEIGHT_THERMAL = 0.45
IEQ_WEIGHT_IAQ = 0.30
IEQ_WEIGHT_ACOUSTIC = 0.15
IEQ_WEIGHT_VISUAL = 0.10


def _co2_score(co2: float) -> tuple[float, str]:
    if co2 <= 600: return 100, "excellent"
    if co2 <= 800: return 85, "good"
    if co2 <= 1000: return 70, "fair"
    if co2 <= 1500: return 40, "poor"
    return 10, "bad"


def _pm25_score(pm25: float) -> tuple[float, str]:
    if pm25 <= 12: return 100, "good"
    if pm25 <= 35: return 60, "moderate"
    if pm25 <= 55: return 30, "unhealthy for sensitive"
    return 10, "unhealthy"


def _tvoc_score(tvoc: float) -> tuple[float, str]:
    if tvoc <= 250: return 100, "good"
    if tvoc <= 500: return 70, "fair"
    if tvoc <= 1000: return 40, "poor"
    return 10, "bad"


def _noise_score(noise: float) -> tuple[float, str]:
    """Acoustic comfort score based on EN 16798-1 dwelling daytime limits."""
    if noise <= 30: return 100, "excellent"
    if noise <= 35: return 85, "good"
    if noise <= 40: return 70, "fair"
    if noise <= 50: return 40, "poor"
    return 10, "bad"


def _illuminance_score(lux: float) -> tuple[float, str]:
    """Visual comfort score based on EN 12464-1 minimum illuminance for dwellings."""
    if lux >= 500: return 100, "excellent"
    if lux >= 300: return 85, "good"
    if lux >= 200: return 70, "fair"
    if lux >= 100: return 40, "poor"
    return 10, "bad"


@app.post("/evaluate/ieq", response_model=IEQResponse)
def evaluate_ieq(req: IEQRequest):
    from comfio import evaluate_spmvopt, spmv_score

    # -- Thermal domain: TSV-first, sPMVopt fallback -------------------------
    if req.tsv is not None:
        # User-specific: TSV from ML model (trained on actual occupant votes)
        thermal_value = float(req.tsv)
        thermal_score = float(spmv_score(np.array([thermal_value]))[0])
        thermal_source = "tsv"
        icl_estimated = None
    else:
        # Fallback: sPMVopt (Morresi et al. 2026) — physics-based, with
        # dynamic clothing estimation and climate-specific coefficients
        thermal = evaluate_spmvopt(
            indoor_temp=np.array([req.indoor_temp]),
            indoor_rh=np.array([req.indoor_rh]),
            outdoor_temp=np.array([req.outdoor_temp]),
            climate=req.climate,
        )
        thermal_value = float(thermal.spmvopt[0])
        thermal_score = float(thermal.score[0])
        thermal_source = "spmvopt"
        icl_estimated = round(float(thermal.icl_estimated[0]), 3)

    cat_b_compliant = abs(thermal_value) <= 0.5

    # Air Quality: combined CO2 + PM2.5 + TVOC (single AQ domain per Leccese et al.)
    co2_s, co2_label = _co2_score(req.co2)
    pm25_s, pm25_label = _pm25_score(req.pm25)
    tvoc_s, tvoc_label = _tvoc_score(req.tvoc)
    iaq_score = (co2_s + pm25_s + tvoc_s) / 3

    # Acoustic comfort
    noise_s, noise_label = _noise_score(req.noise)

    # Visual comfort
    lux_s, lux_label = _illuminance_score(req.illuminance)

    # Global IEQ — dwelling weighting scheme (Leccese et al. 2021)
    global_ieq = (
        thermal_score * IEQ_WEIGHT_THERMAL
        + iaq_score * IEQ_WEIGHT_IAQ
        + noise_s * IEQ_WEIGHT_ACOUSTIC
        + lux_s * IEQ_WEIGHT_VISUAL
    )

    return IEQResponse(
        thermal_source=thermal_source,
        thermal_value=round(thermal_value, 2),
        thermal_compliance=cat_b_compliant,
        thermal_score=round(thermal_score, 1),
        iaq_score=round(iaq_score, 1),
        acoustic_score=round(noise_s, 1),
        visual_score=round(lux_s, 1),
        global_ieq=round(global_ieq, 1),
        co2_level=co2_label,
        pm25_level=pm25_label,
        tvoc_level=tvoc_label,
        noise_level=noise_label,
        illuminance_level=lux_label,
        icl_estimated=icl_estimated,
    )


def _compute_pmv_ppd(tdb, tr, vr, rh, met, clo):
    """Fanger PMV/PPD — pure Python (ISO 7730)."""
    import math

    # Saturated vapor pressure (Pa)
    pa = rh * 10 * math.exp(16.6536 - 4030.183 / (tdb + 235.0))
    pa_kpa = pa / 1000  # for respiratory formulas

    # Clothing area factor
    fcl = 1.0 + 0.15 * clo if clo <= 0.5 else 1.05 + 0.1 * clo

    # Metabolic rate (W/m²)
    m = met * 58.2
    w = 0  # external work

    # Skin temperature
    tsk = 35.7 - 0.028 * m

    # Initial clothing surface temp guess
    tcl = tsk - clo * 0.155 * (m - 58.2) * 0.1

    # Iterate to find clothing surface temp
    for _ in range(150):
        tcl_old = tcl

        # Convective coefficient
        hc = 12.1 * math.sqrt(vr)
        hc_natural = 2.38 * abs(tcl - tdb) ** 0.25
        hc = max(hc, hc_natural)

        # Linearized radiation coefficient
        hr = 4.7  # W/m²K typical indoor

        # Clothing surface temp from heat balance
        tcl = (tsk - clo * 0.155 * (m - 58.2) * 0.1
               + clo * 0.155 * (hr * tr + hc * tdb) / (hr + hc)
               - clo * 0.155 * 0)

        # Simpler: tcl from energy balance at clothing surface
        num = 35.7 - 0.028 * m - clo * 0.155 * 0.0
        den = 1 + clo * 0.155 * (hr + hc)
        tcl = (35.7 - 0.028 * m + clo * 0.155 * (hr * tr + hc * tdb)) / (1 + clo * 0.155 * (hr + hc))

        if abs(tcl - tcl_old) < 0.0001:
            break

    # Heat losses (W/m²)
    q_rad = fcl * hr * (tcl - tr)
    q_conv = fcl * hc * (tcl - tdb)

    c_res = 0.0014 * m * (34 - tdb)
    e_res = 0.0173 * m * (5.87 - pa_kpa)

    e_max = 0.001 * (5733 - 6.99 * m - pa)
    e_req = 0.42 * (m - 58.2) if m > 58.2 else 0
    e_sk = min(e_req, e_max) if e_max > 0 else 0
    e_diff = 0.001 * (5733 - 6.99 * m - pa) * 0.06

    hl = q_rad + q_conv + c_res + e_res + e_sk + e_diff
    l = m - w - hl

    pmv = (0.303 * math.exp(-0.036 * m) + 0.028) * l
    pmv = max(-3.0, min(3.0, pmv))

    ppd = 100.0 - 95.0 * math.exp(-0.03353 * pmv**4 - 0.2179 * pmv**2)

    return pmv, ppd


# -- Setpoint recommendation --------------------------------------------------

@app.post("/recommend/setpoints", response_model=SetpointResponse)
def recommend_setpoints(req: SetpointRequest):
    """Recommend HVAC setpoints using grid search + Optuna multi-objective optimization.

    Returns three strategies:
      S1 — Max Comfort (highest TSV-based comfort index on the Pareto front)
      S3 — Min Energy (lowest-energy setpoint within |TSV| <= tol, heating/cooling aware)
      S2 — Balanced (alpha * S1 + (1-alpha) * S3)
    """
    if thermal_model is None:
        raise HTTPException(status_code=503, detail="Thermal model not loaded")

    from src.setpoint_recommendation import recommend_setpoints as _recommend

    result = _recommend(
        model_thermal=thermal_model,
        outdoor_temps=req.outdoor_temps,
        day_of_week=req.day_of_week,
        season_code=req.season_code,
        alpha=req.alpha,
        comfort_tsv_tol=req.comfort_tsv_tol,
        t_r_range=(req.t_r_min, req.t_r_max),
        rh_r_range=(req.rh_min, req.rh_max),
        step=req.step,
        n_trials=req.n_trials,
    )

    blocks_out = {}
    for s_name, s_data in result["blocks"].items():
        blocks_out[s_name] = [
            StrategyBlockResult(
                period=p, t_r=tr, rh_r=rh, tsv=tsv,
                comfort_index=ci, energy_estimate=ee,
            )
            for p, tr, rh, tsv, ci, ee in zip(
                s_data["period"], s_data["t_r"], s_data["rh_r"],
                s_data["tsv"], s_data["comfort_index"], s_data["energy_estimate"],
            )
        ]

    energy_24h_out = {}
    for s_name, s_data in result["energy_24h"].items():
        energy_24h_out[s_name] = [
            Energy24hResult(hour=h, energy_estimate=e)
            for h, e in zip(s_data["hour"], s_data["energy_estimate"])
        ]

    baseline_24h_out = [
        Energy24hResult(hour=h, energy_estimate=t)
        for h, t in zip(result["baseline_24h"]["hour"], result["baseline_24h"]["outdoor_temp"])
    ]

    return SetpointResponse(
        blocks=blocks_out,
        energy_24h=energy_24h_out,
        baseline_24h=baseline_24h_out,
        block_t_out=result["block_t_out"],
        alpha=result["alpha"],
        comfort_tsv_tol=result["comfort_tsv_tol"],
        model="flaml_thermal_interp_extra_tree",
    )

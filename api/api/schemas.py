"""Pydantic schemas for the BC4 ML prediction API."""

from pydantic import BaseModel, Field


class ThermalRequest(BaseModel):
    """Sensor readings for thermal comfort prediction."""

    indoor_temp: float = Field(..., ge=-20, le=60, description="Indoor temperature (°C)")
    indoor_rh: float = Field(..., ge=0, le=100, description="Indoor relative humidity (%)")
    outdoor_temp: float = Field(..., ge=-40, le=60, description="Outdoor temperature (°C)")
    hour: int = Field(..., ge=0, le=23, description="Hour of day (0-23)")
    day_of_week: int = Field(..., ge=0, le=6, description="Day of week (0=Monday, 6=Sunday)")
    season_code: int = Field(..., ge=0, le=3, description="Season (0=winter, 1=spring, 2=summer, 3=autumn)")


class ThermalResponse(BaseModel):
    """Thermal comfort vote prediction."""

    predicted_vote: int = Field(..., description="Predicted thermal vote (-2=cold, -1=cool, 0=neutral, 1=warm, 2=hot)")
    vote_label: str = Field(..., description="Human-readable label")
    probabilities: dict[str, float] = Field(..., description="Class probabilities")
    model: str = Field(..., description="Model name used for prediction")


class EnergyRequest(BaseModel):
    """Features for energy consumption prediction."""

    hour: int = Field(..., ge=0, le=23, description="Hour of day (0-23)")
    day_of_week: int = Field(..., ge=0, le=6, description="Day of week (0=Monday, 6=Sunday)")
    month: int = Field(..., ge=1, le=12, description="Month (1-12)")
    season_code: int = Field(..., ge=0, le=3, description="Season (0=winter, 1=spring, 2=summer, 3=autumn)")
    tariff_code: int = Field(..., ge=-1, le=2, description="Tariff period (-1=unknown, 0=Valle, 1=Llano, 2=Punta)")
    outdoor_temp: float = Field(..., ge=-40, le=60, description="Outdoor temperature (°C)")
    energy_lag_1h: float = Field(..., ge=0, description="Energy consumption 1 hour ago (Wh)")
    energy_lag_24h: float = Field(..., ge=0, description="Energy consumption 24 hours ago (Wh)")
    energy_rolling_24h_mean: float = Field(..., ge=0, description="Rolling 24h mean energy consumption (Wh)")


class EnergyResponse(BaseModel):
    """Energy consumption prediction."""

    predicted_wh: float = Field(..., description="Predicted energy consumption (Wh)")
    predicted_kwh: float = Field(..., description="Predicted energy consumption (kWh)")
    model: str = Field(..., description="Model name used for prediction")


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = Field(..., description="API status")
    thermal_model_loaded: bool = Field(..., description="Whether thermal model is loaded")
    energy_model_loaded: bool = Field(..., description="Whether energy model is loaded")


class IEQRequest(BaseModel):
    """Sensor readings for IEQ evaluation.

    The thermal domain is user-specific: when a TSV (Thermal Sensation Vote)
    from the ML model is provided, it is used directly. When no TSV is
    available, the service falls back to sPMVopt (Morresi et al. 2026),
    a physics-based objective comfort model that estimates clothing insulation
    dynamically from indoor/outdoor temperature and humidity.
    """

    indoor_temp: float = Field(..., ge=-20, le=60, description="Indoor air temperature (°C)")
    indoor_rh: float = Field(..., ge=0, le=100, description="Indoor relative humidity (%)")
    outdoor_temp: float = Field(..., ge=-40, le=60, description="Outdoor air temperature (°C), used for sPMVopt fallback")
    co2: float = Field(..., ge=0, le=5000, description="CO2 concentration (ppm)")
    pm25: float = Field(..., ge=0, le=500, description="PM2.5 concentration (µg/m³)")
    tvoc: float = Field(..., ge=0, le=10000, description="TVOC concentration (ppb)")
    noise: float = Field(45.0, ge=20, le=120, description="Noise level (dBA)")
    illuminance: float = Field(300.0, ge=0, le=10000, description="Illuminance (lux)")
    tsv: float | None = Field(None, ge=-3, le=3, description="Optional TSV from ML model (-3 cold to +3 hot). If provided, used directly instead of sPMVopt.")
    climate: str = Field("portugal", description="Climate zone for sPMVopt: france, portugal, or sweden")


class IEQResponse(BaseModel):
    """IEQ evaluation results — dwelling weighting scheme (Leccese et al. 2021)."""

    thermal_source: str = Field(..., description="Source of thermal assessment: 'tsv' or 'spmvopt'")
    thermal_value: float = Field(..., description="TSV or sPMVopt value (-3 to +3)")
    thermal_compliance: bool = Field(..., description="Whether thermal result is within comfort band (|value| <= 0.5)")
    thermal_score: float = Field(..., description="Thermal comfort score (0-100), weight 0.45")
    iaq_score: float = Field(..., description="Air quality score from CO2+PM2.5+TVOC (0-100), weight 0.30")
    acoustic_score: float = Field(..., description="Acoustic comfort score from noise (0-100), weight 0.15")
    visual_score: float = Field(..., description="Visual comfort score from illuminance (0-100), weight 0.10")
    global_ieq: float = Field(..., description="Global IEQ index (0-100)")
    co2_level: str = Field(..., description="CO2 quality label")
    pm25_level: str = Field(..., description="PM2.5 quality label")
    tvoc_level: str = Field(..., description="TVOC quality label")
    noise_level: str = Field(..., description="Noise quality label")
    illuminance_level: str = Field(..., description="Illuminance quality label")
    icl_estimated: float | None = Field(None, description="Estimated clothing insulation (clo), only from sPMVopt")


# ------------------------------------------------------------------ #
# Setpoint Recommendation
# ------------------------------------------------------------------ #

class SetpointRequest(BaseModel):
    """Request for HVAC setpoint recommendation."""

    outdoor_temps: list[float] = Field(
        ..., min_length=24, max_length=24,
        description="24 hourly outdoor temperatures (°C)",
    )
    day_of_week: int = Field(..., ge=0, le=6, description="Day of week (0=Monday, 6=Sunday)")
    season_code: int = Field(..., ge=0, le=3, description="Season (0=winter, 1=spring, 2=summer, 3=autumn)")
    alpha: float = Field(0.5, ge=0.0, le=1.0, description="Comfort weight for S2 (0=all energy, 1=all comfort)")
    comfort_tsv_tol: float = Field(1.0, ge=0.0, le=3.0, description="Max |TSV| for acceptable comfort band in S3")
    t_r_min: float = Field(18.0, ge=10.0, le=35.0, description="Min indoor temperature to search (°C)")
    t_r_max: float = Field(30.0, ge=10.0, le=35.0, description="Max indoor temperature to search (°C)")
    rh_min: float = Field(40.0, ge=10.0, le=90.0, description="Min indoor humidity to search (%)")
    rh_max: float = Field(70.0, ge=10.0, le=90.0, description="Max indoor humidity to search (%)")
    step: float = Field(1.0, ge=0.5, le=5.0, description="Grid search resolution")
    n_trials: int = Field(80, ge=10, le=300, description="Optuna trials per block/hour")


class StrategyBlockResult(BaseModel):
    period: str
    t_r: float
    rh_r: float
    tsv: float
    comfort_index: float
    energy_estimate: float


class Energy24hResult(BaseModel):
    hour: int
    energy_estimate: float


class SetpointResponse(BaseModel):
    """Recommended HVAC setpoints for 3 strategies."""

    blocks: dict[str, list[StrategyBlockResult]] = Field(
        ..., description="4-block results per strategy (S1/S2/S3)",
    )
    energy_24h: dict[str, list[Energy24hResult]] = Field(
        ..., description="24-hour energy profile per strategy",
    )
    baseline_24h: list[Energy24hResult] = Field(
        ..., description="Baseline outdoor temperature per hour",
    )
    block_t_out: list[float] = Field(..., description="Mean outdoor temp per block")
    alpha: float = Field(..., description="Alpha used for S2")
    comfort_tsv_tol: float = Field(..., description="TSV tolerance used for S3")
    model: str = Field(..., description="Thermal model name")

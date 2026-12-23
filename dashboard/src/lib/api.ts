const API_BASE = process.env.NEXT_PUBLIC_API_BASE || "http://localhost:8000";

export interface ThermalPrediction {
  predicted_vote: number;
  vote_label: string;
  probabilities: Record<string, number>;
  model: string;
}

export interface EnergyPrediction {
  predicted_wh: number;
  predicted_kwh: number;
  model: string;
}

export interface HealthStatus {
  status: string;
  thermal_model_loaded: boolean;
  energy_model_loaded: boolean;
}

export async function checkHealth(): Promise<HealthStatus> {
  const res = await fetch(`${API_BASE}/health`);
  if (!res.ok) throw new Error("API unavailable");
  return res.json();
}

export async function predictThermal(input: {
  indoor_temp: number;
  indoor_rh: number;
  outdoor_temp: number;
  hour: number;
  day_of_week: number;
  season_code: number;
}): Promise<ThermalPrediction> {
  const res = await fetch(`/api/predict/thermal`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(input),
  });
  if (!res.ok) throw new Error("Prediction failed");
  return res.json();
}

export async function predictEnergy(input: {
  hour: number;
  day_of_week: number;
  month: number;
  season_code: number;
  tariff_code: number;
  outdoor_temp: number;
  energy_lag_1h: number;
  energy_lag_24h: number;
  energy_rolling_24h_mean: number;
}): Promise<EnergyPrediction> {
  const res = await fetch(`/api/predict/energy`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(input),
  });
  if (!res.ok) throw new Error("Prediction failed");
  return res.json();
}

// -- Setpoint Recommendation --

export interface StrategyBlock {
  period: string;
  t_r: number;
  rh_r: number;
  tsv: number;
  comfort_index: number;
  energy_estimate: number;
}

export interface Energy24hPoint {
  hour: number;
  energy_estimate: number;
}

export interface SetpointResult {
  blocks: Record<string, StrategyBlock[]>;
  energy_24h: Record<string, Energy24hPoint[]>;
  baseline_24h: Energy24hPoint[];
  block_t_out: number[];
  alpha: number;
  comfort_tsv_tol: number;
  model: string;
}

export async function recommendSetpoints(input: {
  outdoor_temps: number[];
  day_of_week: number;
  season_code: number;
  alpha: number;
  comfort_tsv_tol: number;
  t_r_min: number;
  t_r_max: number;
  rh_min: number;
  rh_max: number;
  step: number;
  n_trials: number;
}): Promise<SetpointResult> {
  const res = await fetch(`/api/recommend/setpoints`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(input),
  });
  if (!res.ok) throw new Error("Setpoint recommendation failed");
  return res.json();
}

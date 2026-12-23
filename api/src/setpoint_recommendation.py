"""Setpoint Recommendation System — TSV-first, multi-objective optimization.

Adapted from Dedalus T4.2 08_Optuna_Recommendation.py for LiveBetter.

Key differences from original:
  - Comfort model predicts TSV (−3 to +3, 7-point ASHRAE scale) directly,
    not sPMV. Personalisation is built into the model (trained on real TSV).
  - Energy model doesn't take indoor_temp as input, so we use a physics-based
    energy estimate: E ∝ |t_r − t_out| (heating/cooling load).
  - No StandardScaler needed (tree models don't require scaling).
  - Features match the LiveBetter ML pipeline: indoor_temp, indoor_rh,
    outdoor_temp, hour, day_of_week, season_code.
"""

import numpy as np
import pandas as pd
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)

# Time blocks (same as original)
TIME_BLOCKS = {
    "Morning": list(range(6, 12)),
    "Noon": list(range(12, 16)),
    "Late Afternoon": list(range(16, 20)),
    "Night": list(range(20, 24)) + list(range(0, 6)),
}

# Strategy colours/labels for plots
STRATEGY_COLORS = {"S1": "#ff4d4d", "S2": "#ffa500", "S3": "#2ecc71"}
STRATEGY_LABELS = {
    "S1": "S1 (Max Comfort)",
    "S2": "S2 (Balanced)",
    "S3": "S3 (Min Energy)",
}


def recommend_setpoints(
    model_thermal,
    outdoor_temps: list[float],
    day_of_week: int,
    season_code: int,
    alpha: float = 0.5,
    comfort_tsv_tol: float = 1.0,
    t_r_range: tuple[float, float] = (18.0, 30.0),
    rh_r_range: tuple[float, float] = (40.0, 70.0),
    step: float = 1.0,
    n_trials: int = 100,
) -> dict:
    """Recommend HVAC setpoints using grid search + Optuna multi-objective optimization.

    Parameters
    ----------
    model_thermal : trained thermal comfort classifier (predicts TSV −3 to +3)
    outdoor_temps : list of 24 hourly outdoor temperatures (°C)
    day_of_week : 0=Monday ... 6=Sunday
    season_code : 0=winter, 1=spring, 2=summer, 3=autumn
    alpha : comfort weight for S2 (0=all energy, 1=all comfort)
    comfort_tsv_tol : max |TSV| for acceptable comfort band in S3
    t_r_range : (min, max) indoor temperature search range
    rh_r_range : (min, max) indoor humidity search range
    step : grid search resolution
    n_trials : Optuna trials per block/hour

    Returns
    -------
    dict with keys:
      - "blocks": {S1, S2, S3} × {period, t_r, rh_r, tsv, comfort_index, energy_estimate}
      - "energy_24h": {S1, S2, S3} × {hour, energy_estimate}
      - "baseline_24h": {hour, outdoor_temp}
      - "grid": full grid DataFrame (optional, for debugging)
    """
    if len(outdoor_temps) != 24:
        raise ValueError(f"outdoor_temps must have 24 values, got {len(outdoor_temps)}")

    t_r_vals = np.arange(t_r_range[0], t_r_range[1] + step, step)
    rh_r_vals = np.arange(rh_r_range[0], rh_r_range[1] + step, step)

    # --- Grid search: predict TSV + energy estimate for each (hour, t_r, rh_r) ---
    # Build all grid combinations as a single DataFrame for batch prediction
    grid_rows = []
    for hour in range(24):
        t_out = float(outdoor_temps[hour])
        for t_r in t_r_vals:
            for rh_r in rh_r_vals:
                grid_rows.append({
                    "indoor_temp": float(t_r),
                    "indoor_rh": float(rh_r),
                    "outdoor_temp": t_out,
                    "hour": hour,
                    "day_of_week": day_of_week,
                    "season_code": season_code,
                })

    grid_df = pd.DataFrame(grid_rows)
    tsv_preds = model_thermal.predict(grid_df)

    all_settings = pd.DataFrame({
        "hour": grid_df["hour"].values,
        "t_r": grid_df["indoor_temp"].values,
        "rh_r": grid_df["indoor_rh"].values,
        "t_out": grid_df["outdoor_temp"].values,
        "tsv": tsv_preds.astype(int),
        "energy_estimate": np.abs(grid_df["indoor_temp"].values - grid_df["outdoor_temp"].values),
    })
    all_settings["comfort_index"] = 1.0 - (all_settings["tsv"].abs() / 3.0)

    # --- 4-block Optuna optimization ---
    block_results = {s: {"period": [], "t_r": [], "rh_r": [], "tsv": [],
                         "comfort_index": [], "energy_estimate": []}
                     for s in ["S1", "S2", "S3"]}
    block_t_out = []

    for period_name, hours_list in TIME_BLOCKS.items():
        period_df = all_settings[all_settings["hour"].isin(hours_list)]
        if period_df.empty:
            continue

        block_t_out.append(period_df["t_out"].mean())

        def objective_block(trial):
            unique_tr = period_df["t_r"].unique()
            unique_rh = period_df["rh_r"].unique()
            t_r_s = trial.suggest_categorical("t_r", unique_tr.tolist())
            rh_r_s = trial.suggest_categorical("rh_r", unique_rh.tolist())
            rows_match = period_df[(period_df["t_r"] == t_r_s) & (period_df["rh_r"] == rh_r_s)]
            if len(rows_match) < len(hours_list):
                return 0.0, float("inf")
            return float(rows_match["comfort_index"].mean()), float(rows_match["energy_estimate"].mean())

        study = optuna.create_study(directions=["maximize", "minimize"])
        study.optimize(objective_block, n_trials=n_trials)

        pareto = pd.DataFrame([
            {"t_r": t.params["t_r"], "rh_r": t.params["rh_r"],
             "comfort_index": t.values[0], "energy_estimate": t.values[1]}
            for t in study.best_trials
        ])

        # TSV lookup for the comfort band
        def get_avg_tsv(t_val, rh_val):
            r = period_df[(period_df["t_r"] == t_val) & (period_df["rh_r"] == rh_val)]
            return float(r["tsv"].mean()) if not r.empty else 0.0

        pareto["tsv"] = pareto.apply(lambda r: get_avg_tsv(r["t_r"], r["rh_r"]), axis=1)

        # S1: Max comfort
        max_c = pareto["comfort_index"].max()
        sol_1 = pareto[pareto["comfort_index"] == max_c].sort_values("energy_estimate").iloc[0]

        # S3: Min energy within comfort band (|TSV| <= tol), heating/cooling aware
        acceptable = pareto[pareto["tsv"].abs() <= comfort_tsv_tol]
        if acceptable.empty:
            acceptable = pareto
        block_t_out_val = period_df["t_out"].mean()
        if block_t_out_val < sol_1["t_r"]:  # heating mode: save by lowering t_r
            sol_3 = acceptable.sort_values(["t_r", "energy_estimate"], ascending=[True, True]).iloc[0]
        else:  # cooling mode: save by raising t_r
            sol_3 = acceptable.sort_values(["t_r", "energy_estimate"], ascending=[False, True]).iloc[0]

        # S2: Weighted average
        for s_name, sol_t_r, sol_rh, sol_c, sol_e, sol_tsv in [
            ("S1", sol_1["t_r"], sol_1["rh_r"], sol_1["comfort_index"],
             sol_1["energy_estimate"], sol_1["tsv"]),
            ("S3", sol_3["t_r"], sol_3["rh_r"], sol_3["comfort_index"],
             sol_3["energy_estimate"], sol_3["tsv"]),
        ]:
            block_results[s_name]["period"].append(period_name)
            block_results[s_name]["t_r"].append(float(sol_t_r))
            block_results[s_name]["rh_r"].append(float(sol_rh))
            block_results[s_name]["tsv"].append(float(sol_tsv))
            block_results[s_name]["comfort_index"].append(float(sol_c))
            block_results[s_name]["energy_estimate"].append(float(sol_e))

        # S2 = alpha * S1 + (1-alpha) * S3
        block_results["S2"]["period"].append(period_name)
        block_results["S2"]["t_r"].append(alpha * sol_1["t_r"] + (1 - alpha) * sol_3["t_r"])
        block_results["S2"]["rh_r"].append(alpha * sol_1["rh_r"] + (1 - alpha) * sol_3["rh_r"])
        block_results["S2"]["tsv"].append(alpha * sol_1["tsv"] + (1 - alpha) * sol_3["tsv"])
        block_results["S2"]["comfort_index"].append(
            alpha * sol_1["comfort_index"] + (1 - alpha) * sol_3["comfort_index"])
        block_results["S2"]["energy_estimate"].append(
            alpha * sol_1["energy_estimate"] + (1 - alpha) * sol_3["energy_estimate"])

    # --- 24-hour Optuna optimization (energy profile) ---
    energy_results = {s: {"hour": [], "energy_estimate": []} for s in ["S1", "S2", "S3"]}
    baseline_24h = {"hour": [], "outdoor_temp": []}

    for current_hour in range(24):
        hour_df = all_settings[all_settings["hour"] == current_hour]
        if hour_df.empty:
            continue

        def objective_hour(trial):
            t_r_s = trial.suggest_categorical("t_r", hour_df["t_r"].unique().tolist())
            rh_r_s = trial.suggest_categorical("rh_r", hour_df["rh_r"].unique().tolist())
            row = hour_df[(hour_df["t_r"] == t_r_s) & (hour_df["rh_r"] == rh_r_s)]
            if row.empty:
                return 0.0, float("inf")
            return float(row["comfort_index"].values[0]), float(row["energy_estimate"].values[0])

        study = optuna.create_study(directions=["maximize", "minimize"])
        study.optimize(objective_hour, n_trials=n_trials)

        pareto = pd.DataFrame([
            {"t_r": t.params["t_r"], "rh_r": t.params["rh_r"],
             "comfort_index": t.values[0], "energy_estimate": t.values[1]}
            for t in study.best_trials
        ])

        def get_tsv(t_val, rh_val):
            r = hour_df[(hour_df["t_r"] == t_val) & (hour_df["rh_r"] == rh_val)]
            return float(r["tsv"].values[0]) if not r.empty else 0.0

        pareto["tsv"] = pareto.apply(lambda r: get_tsv(r["t_r"], r["rh_r"]), axis=1)

        # S1: Max comfort
        max_c = pareto["comfort_index"].max()
        sol_1 = pareto[pareto["comfort_index"] == max_c].sort_values("energy_estimate").iloc[0]

        # S3: Min energy within comfort band
        acceptable = pareto[pareto["tsv"].abs() <= comfort_tsv_tol]
        if acceptable.empty:
            acceptable = pareto
        hour_t_out = hour_df["t_out"].iloc[0]
        if hour_t_out < sol_1["t_r"]:
            sol_3 = acceptable.sort_values(["t_r", "energy_estimate"], ascending=[True, True]).iloc[0]
        else:
            sol_3 = acceptable.sort_values(["t_r", "energy_estimate"], ascending=[False, True]).iloc[0]

        # S2: Weighted average
        e_s2 = alpha * sol_1["energy_estimate"] + (1 - alpha) * sol_3["energy_estimate"]

        for s_name, e_val in [("S1", sol_1["energy_estimate"]),
                              ("S2", e_s2),
                              ("S3", sol_3["energy_estimate"])]:
            energy_results[s_name]["hour"].append(current_hour)
            energy_results[s_name]["energy_estimate"].append(float(e_val))

        baseline_24h["hour"].append(current_hour)
        baseline_24h["outdoor_temp"].append(float(outdoor_temps[current_hour]))

    return {
        "blocks": block_results,
        "energy_24h": energy_results,
        "baseline_24h": baseline_24h,
        "block_t_out": block_t_out,
        "alpha": alpha,
        "comfort_tsv_tol": comfort_tsv_tol,
        "day_of_week": day_of_week,
        "season_code": season_code,
    }

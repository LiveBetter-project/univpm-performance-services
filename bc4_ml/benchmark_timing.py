"""Quick benchmark to estimate full pipeline runtime.

Times each step with minimal settings to extrapolate full run time.
"""
import time
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
sys.path.insert(0, os.path.dirname(__file__))

from config import RANDOM_STATE

results = {}

def time_step(name, func):
    t0 = time.time()
    try:
        func()
        elapsed = time.time() - t0
        results[name] = ("OK", elapsed)
        print(f"  {name}: {elapsed:.1f}s")
    except Exception as e:
        elapsed = time.time() - t0
        results[name] = (f"ERROR: {e}", elapsed)
        print(f"  {name}: ERROR ({elapsed:.1f}s) -- {e}")


# Step 1: Data loading
def step_load():
    from data_loader import get_thermal_asis_split, get_thermal_interp_split, get_energy_split
    X1, _, y1, _ = get_thermal_asis_split()
    print(f"    thermal as-is: {len(X1)} train rows, {X1.shape[1]} features")
    X2, _, y2, _ = get_thermal_interp_split()
    print(f"    thermal interp: {len(X2)} train rows, {X2.shape[1]} features")
    X3, _, y3, _ = get_energy_split()
    print(f"    energy: {len(X3)} train rows, {X3.shape[1]} features")

print("=" * 60)
print("BENCHMARK: BC4 ML Pipeline timing estimation")
print("=" * 60)

time_step("1. Data loading", step_load)


# Step 2: Interpolation
def step_interp():
    from interpolate_votes import run_interpolation
    run_interpolation()

time_step("2. Interpolation (CDF remap)", step_interp)


# Step 3: EDA (skip plots, just stats)
def step_eda():
    from eda import run_eda
    run_eda()

time_step("3. EDA", step_eda)


# Step 4: FLAML AutoML -- 1 task with 30s budget (full = 300s x 3 tasks)
def step_automl_30s():
    from flaml.automl import AutoML
    from data_loader import get_thermal_interp_split
    X_train, X_test, y_train, y_test = get_thermal_interp_split()
    automl = AutoML()
    automl.fit(X_train, y_train, task="classification", time_budget=30, verbose=0, seed=RANDOM_STATE)
    print(f"    Best: {automl.best_estimator}")

time_step("4a. FLAML 30s (1 task)", step_automl_30s)


# Step 5: Optuna HPO -- 3 trials (full = 100 trials x 3 tasks)
def step_hpo_3trials():
    from hpo_optuna import run_hpo_classification
    from data_loader import get_thermal_interp_split
    import config
    config.OPTUNA_TRIALS_HPO = 3
    X_train, X_test, y_train, y_test = get_thermal_interp_split()
    run_hpo_classification(X_train, y_train, X_test, y_test, "thermal", "interp")

time_step("5a. Optuna HPO 3 trials (thermal interp)", step_hpo_3trials)


# Step 6: DL training -- 1 trial (full = 30 trials x 3 tasks)
def step_dl_1trial():
    import config
    config.OPTUNA_TRIALS_LSTM = 1
    config.LSTM_EPOCHS = 20
    config.LSTM_PATIENCE = 5
    from lstm_train import run_lstm_optuna
    from data_loader import get_thermal_interp_split
    X_train, X_test, y_train, y_test = get_thermal_interp_split()
    run_lstm_optuna(X_train.values, y_train.values, X_test.values, y_test.values,
                    "thermal", "interp", "classification")

time_step("6a. DL 1 trial / 20 epochs (thermal interp)", step_dl_1trial)


# Step 7: Figures
def step_figures():
    from figures import run_all_figures
    run_all_figures()

time_step("7. Figures", step_figures)


# Summary
print("\n" + "=" * 60)
print("BENCHMARK SUMMARY")
print("=" * 60)
for name, (status, elapsed) in results.items():
    print(f"  {name:45s} {elapsed:7.1f}s  {status}")

# Extrapolation
print("\n" + "=" * 60)
print("FULL RUN EXTRAPOLATION")
print("=" * 60)

ok_results = {k: v[1] for k, v in results.items() if v[0] == "OK"}

if "4a. FLAML 30s (1 task)" in ok_results:
    flaml_full = ok_results["4a. FLAML 30s (1 task)"] * (300/30) * 3
    print(f"  Step 4 (FLAML 300s x 3):      ~{flaml_full/60:.0f} min")

if "5a. Optuna HPO 3 trials (thermal interp)" in ok_results:
    hpo_per_trial = ok_results["5a. Optuna HPO 3 trials (thermal interp)"] / 3
    # thermal as-is is ~100x smaller, energy is ~3x smaller
    hpo_full = hpo_per_trial * 100 * 3  # rough: 100 trials, 3 tasks (as-is much faster)
    print(f"  Step 5 (Optuna 100 trials x 3): ~{hpo_full/60:.0f} min")

if "6a. DL 1 trial / 20 epochs (thermal interp)" in ok_results:
    dl_per_trial = ok_results["6a. DL 1 trial / 20 epochs (thermal interp)"]
    # full: 30 trials, 100 epochs (vs 20), 3 tasks (as-is faster, energy similar)
    dl_full = dl_per_trial * (100/20) * 30 * 3
    print(f"  Step 6 (DL 30 trials x 3):     ~{dl_full/60:.0f} min")

light_steps = sum(v for k, v in ok_results.items()
                  if k.startswith(("1.", "2.", "3.", "7.")))
print(f"  Steps 1-3, 7 (light):          ~{light_steps/60:.0f} min")

total_est = light_steps
if "4a. FLAML 30s (1 task)" in ok_results:
    total_est += ok_results["4a. FLAML 30s (1 task)"] * (300/30) * 3
if "5a. Optuna HPO 3 trials (thermal interp)" in ok_results:
    hpo_per_trial = ok_results["5a. Optuna HPO 3 trials (thermal interp)"] / 3
    total_est += hpo_per_trial * 100 * 3
if "6a. DL 1 trial / 20 epochs (thermal interp)" in ok_results:
    dl_per_trial = ok_results["6a. DL 1 trial / 20 epochs (thermal interp)"]
    total_est += dl_per_trial * (100/20) * 30 * 3

print(f"\n  TOTAL ESTIMATED:                ~{total_est/60:.0f} min ({total_est/3600:.1f} hours)")
print("=" * 60)

"""Run remaining HPO tasks (thermal interp + energy) with individual error handling."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
sys.path.insert(0, os.path.dirname(__file__))

from config import RANDOM_STATE

def run_thermal_interp_hpo():
    from hpo_optuna import run_hpo_classification
    from data_loader import get_thermal_interp_split
    print("\n--- Thermal interpolated HPO ---")
    X_train, X_test, y_train, y_test = get_thermal_interp_split()
    print(f"  Train: {len(X_train)}, Test: {len(X_test)}")
    run_hpo_classification(X_train, y_train, X_test, y_test, "thermal", "interp")

def run_energy_hpo():
    from hpo_optuna import run_hpo_regression
    from data_loader import get_energy_split
    print("\n--- Energy HPO ---")
    X_train, X_test, y_train, y_test = get_energy_split()
    print(f"  Train: {len(X_train)}, Test: {len(X_test)}")
    run_hpo_regression(X_train, y_train, X_test, y_test)

t0 = time.time()
for name, func in [("thermal_interp", run_thermal_interp_hpo), ("energy", run_energy_hpo)]:
    try:
        func()
    except Exception as e:
        print(f"\n  ERROR in {name} HPO: {e}")
        import traceback
        traceback.print_exc()
        print(f"  Continuing to next task...")

print(f"\nTotal: {(time.time()-t0)/60:.1f} min")

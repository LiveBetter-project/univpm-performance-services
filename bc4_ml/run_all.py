"""BC4 ML Pipeline -- Orchestrator.

Runs the complete pipeline:
  1. Copy original data
  2. Interpolation (CDF-based remapping)
  3. EDA
  4. AutoML (FLAML)
  5. Optuna HPO (7 ML algorithms: RF, GB, ExtraTrees, XGBoost, LightGBM, SVM, KNN)
  6. Deep Learning training (LSTM, GRU, CNN-LSTM, Transformer via Optuna)
  7. Evaluation
  8. Figure generation
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from config import ORIGINAL_DATA_DIR, SOURCE_DATA_DIR


def step_copy_data():
    """Step 1: Copy original BC4 data to bc4_ml/data/original/."""
    print("\n" + "=" * 60)
    print("STEP 1: Copy original data")
    print("=" * 60)

    import shutil
    csv_files = list(SOURCE_DATA_DIR.glob("*.csv"))
    print(f"  Source: {SOURCE_DATA_DIR}")
    print(f"  Destination: {ORIGINAL_DATA_DIR}")
    print(f"  Files: {len(csv_files)}")

    for f in csv_files:
        dest = ORIGINAL_DATA_DIR / f.name
        if not dest.exists():
            shutil.copy2(f, dest)
            print(f"    Copied: {f.name}")
        else:
            print(f"    Exists: {f.name}")

    print("  Done!")


def step_interpolation():
    """Step 2: Run vote interpolation."""
    print("\n" + "=" * 60)
    print("STEP 2: Interpolation")
    print("=" * 60)
    from interpolate_votes import run_interpolation
    run_interpolation()


def step_eda():
    """Step 3: Run EDA."""
    print("\n" + "=" * 60)
    print("STEP 3: Exploratory Data Analysis")
    print("=" * 60)
    from eda import run_eda
    run_eda()


def step_automl():
    """Step 4: Run AutoML pipelines."""
    print("\n" + "=" * 60)
    print("STEP 4: AutoML (FLAML)")
    print("=" * 60)
    from automl_thermal import run_thermal_automl
    from automl_energy import run_energy_automl

    run_thermal_automl()
    run_energy_automl()


def step_hpo():
    """Step 5: Run Optuna HPO."""
    print("\n" + "=" * 60)
    print("STEP 5: Optuna HPO (7 ML Algorithms)")
    print("=" * 60)
    from hpo_optuna import run_hpo_all
    run_hpo_all()


def step_lstm():
    """Step 6: Run DL training with Optuna HPO."""
    print("\n" + "=" * 60)
    print("STEP 6: Deep Learning Training (LSTM/GRU/CNN-LSTM/Transformer)")
    print("=" * 60)
    from lstm_train import run_lstm_all
    run_lstm_all()


def step_evaluation():
    """Step 7: Run evaluation and comparison."""
    print("\n" + "=" * 60)
    print("STEP 7: Evaluation & Comparison")
    print("=" * 60)
    from evaluate import run_evaluation
    run_evaluation()


def step_figures():
    """Step 8: Generate all figures."""
    print("\n" + "=" * 60)
    print("STEP 8: Figure Generation")
    print("=" * 60)
    from figures import run_all_figures
    run_all_figures()


def main():
    """Run the complete BC4 ML pipeline."""
    print("=" * 60)
    print("BC4 ML Pipeline -- Full Run")
    print("=" * 60)

    steps = [
        step_copy_data,
        step_interpolation,
        step_eda,
        step_automl,
        step_hpo,
        step_lstm,
        step_evaluation,
        step_figures,
    ]

    for step in steps:
        try:
            step()
        except Exception as e:
            print(f"\n  ERROR in {step.__name__}: {e}")
            import traceback
            traceback.print_exc()
            print(f"  Skipping {step.__name__}, continuing...")

    print("\n" + "=" * 60)
    print("BC4 ML Pipeline -- COMPLETE!")
    print("=" * 60)
    print(f"\nResults in: {os.path.join(os.path.dirname(__file__), 'results')}")
    print("  - results/metrics/    -- JSON metrics per model")
    print("  - results/history/    -- Training history & Optuna trials")
    print("  - results/eda/        -- EDA outputs")
    print("  - results/figures/    -- Publication-quality figures")
    print("  - results/models/     -- Saved models + registry")


if __name__ == "__main__":
    main()

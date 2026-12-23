"""Run pipeline steps 1-5 only (skip DL training, evaluation, figures)."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
sys.path.insert(0, os.path.dirname(__file__))

from run_all import step_copy_data, step_interpolation, step_eda, step_automl, step_hpo

steps = [step_copy_data, step_interpolation, step_eda, step_automl, step_hpo]

t_total = time.time()
for step in steps:
    try:
        step()
    except Exception as e:
        print(f"\n  ERROR in {step.__name__}: {e}")
        import traceback
        traceback.print_exc()
        print(f"  Skipping {step.__name__}, continuing...")

print(f"\n{'='*60}")
print(f"Steps 1-5 complete! Total: {(time.time()-t_total)/60:.1f} min")
print(f"{'='*60}")

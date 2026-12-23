"""Run evaluation + figures on current results (steps 7-8)."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
sys.path.insert(0, os.path.dirname(__file__))

from run_all import step_evaluation, step_figures

t0 = time.time()
for step in [step_evaluation, step_figures]:
    try:
        step()
    except Exception as e:
        print(f"\n  ERROR in {step.__name__}: {e}")
        import traceback
        traceback.print_exc()

print(f"\nDone in {(time.time()-t0)/60:.1f} min")

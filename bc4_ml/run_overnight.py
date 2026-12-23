"""Overnight run: DL training (step 6) + evaluation (step 7) + figures (step 8).

Full config: 30 trials, 100 epochs, 4 architectures, 3 tasks.
Auto-continues on errors. Logs everything to overnight_log.txt.
"""
import sys, os, time, traceback
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
sys.path.insert(0, os.path.dirname(__file__))

from run_all import step_lstm, step_evaluation, step_figures

steps = [
    ("DL Training", step_lstm),
    ("Evaluation", step_evaluation),
    ("Figures", step_figures),
]

t_total = time.time()
for name, step in steps:
    print(f"\n{'='*60}")
    print(f"STARTING: {name}")
    print(f"{'='*60}")
    t0 = time.time()
    try:
        step()
        elapsed = (time.time() - t0) / 60
        print(f"\n  {name} completed in {elapsed:.1f} min")
    except Exception as e:
        print(f"\n  ERROR in {name}: {e}")
        traceback.print_exc()
        print(f"  Auto-continuing to next step...")

total = (time.time() - t_total) / 60
print(f"\n{'='*60}")
print(f"OVERNIGHT RUN COMPLETE — Total: {total:.1f} min ({total/60:.1f} hrs)")
print(f"{'='*60}")

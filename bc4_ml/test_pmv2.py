import warnings
warnings.filterwarnings("ignore")
import traceback
try:
    import numpy as np
    print("numpy OK", np.__version__)
    from pythermalcomfort import pmv_ppd
    print("pythermalcomfort OK")
    r = pmv_ppd(tdb=25, tr=25, vr=0.1, rh=50, met=1.2, clo=0.5, standard="ISO")
    print("pmv =", r["pmv"], "ppd =", r["ppd"])
except Exception:
    traceback.print_exc()

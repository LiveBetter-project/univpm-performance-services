import warnings
warnings.filterwarnings("ignore")
import numpy as np
print("numpy", np.__version__)
print("exp2(1) =", np.exp2(1))
import pythermalcomfort
print("pythermalcomfort OK")
from pythermalcomfort import pmv_ppd
r = pmv_ppd(tdb=25, tr=25, vr=0.1, rh=50, met=1.2, clo=0.5, standard="ISO")
print("pmv =", r["pmv"], "ppd =", r["ppd"])

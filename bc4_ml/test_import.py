import warnings
warnings.filterwarnings("ignore")
import traceback
try:
    from api.main import app
    print("import OK")
except Exception:
    traceback.print_exc()

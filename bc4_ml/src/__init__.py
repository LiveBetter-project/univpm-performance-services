"""BC4 ML Pipeline -- source package."""

import sys
from pathlib import Path

# Add parent directory (bc4_ml/) to path so config.py is importable
_parent = str(Path(__file__).resolve().parent.parent)
if _parent not in sys.path:
    sys.path.insert(0, _parent)

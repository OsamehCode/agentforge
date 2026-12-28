"""Make the src-layout package importable without an install step.

CI installs the package with ``pip install -e .``; this fallback lets a
fresh checkout run ``python -m pytest`` immediately.
"""

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
if SRC.is_dir() and str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

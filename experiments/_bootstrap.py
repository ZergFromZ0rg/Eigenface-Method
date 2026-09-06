"""Put ``src/`` and the repo root on sys.path so experiment scripts can do
``from eigenfaces import Eigenfaces`` without installing the package.

Import this first in every experiment script::

    import _bootstrap  # noqa: F401
"""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
for p in (_ROOT / "src", _ROOT):
    sp = str(p)
    if sp not in sys.path:
        sys.path.insert(0, sp)

RESULTS_DIR = _ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

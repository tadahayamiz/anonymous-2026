"""Dataset I/O and splitting utilities (canonical location).

Notes
-----
`data.py` depends on optional heavy libraries (e.g., torchvision). To keep
unit tests and lightweight environments usable, we only import it lazily.
"""

from .splits import *  # noqa: F401,F403

try:
    from .data import *  # noqa: F401,F403
except Exception:
    # Optional dependency (e.g., torchvision) may be unavailable in some envs.
    pass

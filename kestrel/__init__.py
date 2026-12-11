"""Kestrel Outfitters customer service agent."""
import sys

__version__ = "2.0"   # 1.0 = first run on local models; 2.0 = fixes from that run (see graph.py docstring)
from pathlib import Path

try:
    import utils # noqa: F401
except ModuleNotFoundError:
    _code = Path(__file__).resolve().parents[2]          # the lab root (case_study sits inside it)
    if (_code / "utils").is_dir():
        sys.path.insert(0, str(_code))

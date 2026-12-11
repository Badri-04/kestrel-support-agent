"""Create data/kestrel.db with fictional customers and orders dated relative to today."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kestrel.config import SETTINGS
from kestrel.db import seed

if __name__ == "__main__":
    seed(SETTINGS.db_path)
    print(f"seeded {SETTINGS.db_path}")

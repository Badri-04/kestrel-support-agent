import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def ollama_up() -> bool:
    try:
        import ollama
        from kestrel.config import SETTINGS
        ollama.Client(host=SETTINGS.ollama_base_url).list()
        return True
    except Exception:
        return False


def pytest_collection_modifyitems(config, items):
    if ollama_up():
        return
    skip = pytest.mark.skip(reason="Ollama is not running; start `ollama serve` to run integration tests")
    for item in items:
        if "ollama" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session", autouse=True)
def fresh_db():
    from kestrel.config import SETTINGS
    from kestrel.db import seed
    seed(SETTINGS.db_path)
    yield

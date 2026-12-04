import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="session")
def engine(tmp_path_factory):
    from omnidesk.config import Settings
    from omnidesk.core.engine import OmniEngine

    eng = OmniEngine(Settings(), tmp_path_factory.mktemp("home"))
    eng.ingest([ROOT / "sample_library"])
    return eng


@pytest.fixture()
def eval_file():
    return ROOT / "eval" / "sample_eval.jsonl"

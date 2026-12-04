import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from synthetic import make_dataset  # noqa: E402


@pytest.fixture(scope="session")
def synth_dir(tmp_path_factory):
    return make_dataset(tmp_path_factory.mktemp("synthetic_dataset"))

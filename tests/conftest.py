"""Shared test configuration: fixture locations only (no cross-module imports)."""

import os
from pathlib import Path

import pytest

# Must be set before NumPy, scikit-learn or PyTorch start their thread pools: the tests fit
# many tiny models, for which 30 spinning threads per process are far slower than one.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "verilog"


@pytest.fixture(scope="session")
def fixtures_dir() -> Path:
    return FIXTURES


@pytest.fixture()
def traffic_v(fixtures_dir: Path) -> Path:
    return fixtures_dir / "fsm_traffic_light.v"

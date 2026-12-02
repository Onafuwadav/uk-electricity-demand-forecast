import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

PERIODS = [f"p{i}" for i in range(1, 49)]


@pytest.fixture
def history():
    days = pd.date_range("2026-01-01", periods=60, name="date")
    shape = 30000 + 5000 * np.sin(np.linspace(0, 2 * np.pi, 48))
    values = np.array([shape + 100 * i for i in range(len(days))])
    return pd.DataFrame(values, index=days, columns=PERIODS)


@pytest.fixture
def weather():
    days = pd.date_range("2025-12-01", periods=120, name="date")
    return pd.DataFrame({"temp": np.linspace(2, 12, len(days)), "solar": np.linspace(1, 8, len(days))}, index=days)


@pytest.fixture
def bank_holidays():
    return pd.to_datetime(["2026-01-01", "2026-04-03", "2026-12-25"])

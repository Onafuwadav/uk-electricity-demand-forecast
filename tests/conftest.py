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


# Hourly weather like live/weather_hourly.csv: temp_h0-23, solar_h0-23, wind_h0-23 for each day
@pytest.fixture
def weather():
    days = pd.date_range("2025-12-01", periods=120, name="date")
    trend = np.linspace(0, 1, len(days))[:, None]
    hour = np.arange(24)[None, :]
    temp = 2 + 10 * trend + 3 * np.sin((hour - 9) / 24 * 2 * np.pi)
    solar = np.clip(np.sin((hour - 6) / 12 * np.pi), 0, None) * (100 + 300 * trend)
    wind = 20 + 5 * np.cos(np.arange(len(days)))[:, None] + 0 * hour
    columns = [f"{name}_h{h}" for name in ("temp", "solar", "wind") for h in range(24)]
    return pd.DataFrame(np.hstack([temp, solar, wind]), index=days, columns=columns)


@pytest.fixture
def bank_holidays():
    return pd.to_datetime(["2026-01-01", "2026-04-03", "2026-12-25"])

import pandas as pd
import pytest

from holidays import school_holiday_flags
from weather import HEATING_BASE_C, combine, weather_features


# School holiday flags: August and Christmas yes, a March weekday no
def test_school_holidays():
    flags = school_holiday_flags(pd.to_datetime(["2026-08-12", "2026-03-10", "2026-12-24"])).ravel()
    assert list(flags) == [1, 0, 1]


# Heating degrees = 15.5 - temp, and 0 on warm days
def test_heating():
    days = pd.to_datetime(["2026-01-01", "2026-01-02"])
    w = pd.DataFrame({"temp": [5.0, 20.0], "solar": [1.0, 2.0]}, index=days)
    f = weather_features(days, w)
    assert f[0, 1] == pytest.approx(HEATING_BASE_C - 5.0)
    assert f[1, 1] == 0


# A day with no weather raises an error
def test_no_weather():
    w = pd.DataFrame({"temp": [5.0], "solar": [1.0]}, index=pd.to_datetime(["2026-01-01"]))
    with pytest.raises(ValueError):
        weather_features(pd.to_datetime(["2026-01-02"]), w)


# Cities combine as a plain mean, or weighted by population
def test_weighted():
    days = pd.to_datetime(["2026-01-01"])
    a = pd.DataFrame({"temp": [0.0], "solar": [0.0]}, index=days)
    b = pd.DataFrame({"temp": [10.0], "solar": [4.0]}, index=days)
    assert combine([a, b]).loc["2026-01-01", "temp"] == 5  
    weighted = combine([a, b], weights=[3, 1]).loc["2026-01-01"]
    assert weighted["temp"] == 2.5 and weighted["solar"] == 1

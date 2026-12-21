import pandas as pd
import pytest

from holidays import school_holiday_flags
from weather import (
    HEATING_BASE_C,
    combine,
    daily_from_hourly,
    parse_hourly,
    weather_features,
)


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
    assert weighted["temp"] == pytest.approx(2.5) and weighted["solar"] == pytest.approx(1)


# Hourly weather gives the 3 daily inputs plus 24 hours each of temperature, solar and wind
def test_hourly_features(weather):
    f = weather_features(weather.index[:2], weather)
    assert f.shape == (2, 3 + 72)
    daily = daily_from_hourly(weather.iloc[:1])
    assert f[0, 0] == pytest.approx(daily["temp"].iloc[0])
    assert f[0, 2] == pytest.approx(weather.iloc[0][[f"solar_h{h}" for h in range(24)]].sum() * 0.0036)


# Open-Meteo hours on clock-change days still become 24 columns per day
def test_parse_clock_change():
    times = pd.date_range("2026-03-28 00:00", "2026-03-30 23:00", freq="h")
    times = times[~((times.date == pd.Timestamp("2026-03-29").date()) & (times.hour == 1))]   # 01:00 never happens
    place = {"hourly": {"time": [t.strftime("%Y-%m-%dT%H:%M") for t in times],
                        "temperature_2m": [5.0] * len(times), "shortwave_radiation": [0.0] * len(times),
                        "wind_speed_100m": [10.0] * len(times)}}
    table = parse_hourly([place] * 12)
    assert len(table) == 3 and table.shape[1] == 72
    assert table.loc["2026-03-29", "temp_h1"] == pytest.approx(5.0)

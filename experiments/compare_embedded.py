# NESO's embedded wind and solar forecasts as model inputs, for the noon day-ahead run.
# Trains on 2024-2025 and tests 2026, all with weather forecasts made the day before (Open-Meteo previous runs)
# and NESO's embedded forecasts made before noon the day before (live/embedded.csv).
#
# Needs the hourly weather files in data/weather_raw/ (from download_weather.py).
# python experiments/compare_embedded.py

import sys
from datetime import date
from datetime import time as clock
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from embedded import SOLAR, WIND, total
from features import calendar_features, fetch_bank_holidays
from fetch_demand import PERIODS, fetch_demand
from fetch_NESO import fetch_official_range
from holidays import school_holiday_flags
from model import make_model
from weather import HEATING_BASE_C, HOURS, daily_from_hourly, load_hourly_raw

LAG = np.timedelta64(2, "D")
embedded = pd.read_csv(ROOT / "live" / "embedded.csv", index_col="date", parse_dates=["date"])
demand = fetch_demand(date(2023, 12, 24), date(2026, 11, 30))
bank_holidays = fetch_bank_holidays()
forecast = load_hourly_raw("previous_day1")
forecast.index = pd.DatetimeIndex(forecast.index)


def usable(first, last):
    days = demand.index[(demand.index >= first) & (demand.index <= last)]
    return days[(days - LAG).isin(demand.index) & days.isin(forecast.index) & days.isin(embedded.index)]


train_days, test_days = usable("2024-01-01", "2025-12-31"), usable("2026-01-01", "2026-11-30")
neso = fetch_official_range(test_days, made_before=clock(12, 0))
test_days = test_days[test_days.isin(neso.index)]
Y_train, Y_test = demand.loc[train_days, PERIODS].to_numpy(), demand.loc[test_days, PERIODS].to_numpy()


def hours(days, name):
    return forecast.loc[days, [f"{name}_h{h}" for h in HOURS]].to_numpy()


def inputs(days, option):
    daily = daily_from_hourly(forecast.loc[days])
    temp = daily["temp"].to_numpy()
    parts = [demand.loc[days - LAG, PERIODS].to_numpy(), calendar_features(days, bank_holidays), school_holiday_flags(days),
             temp, np.clip(HEATING_BASE_C - temp, 0, None), daily["solar"].to_numpy(), daily["wind"].to_numpy(),
             hours(days, "temp"), hours(days, "solar"), hours(days, "wind")]
    if option == "48 half-hours as inputs":
        parts += [embedded.loc[days, WIND].to_numpy(), embedded.loc[days, SOLAR].to_numpy()]
    if option == "daily totals as inputs":
        parts += [embedded.loc[days, WIND].mean(axis=1).to_numpy(), embedded.loc[days, SOLAR].sum(axis=1).to_numpy()]
    return np.column_stack(parts)


def show(name, predicted, neso_daily=None):
    error = Y_test - predicted
    daily = np.sqrt((error ** 2).mean(axis=1))
    beat = f"{np.mean(daily < neso_daily) * 100:4.0f}%" if neso_daily is not None else ""
    print(f"  {name:<52} {np.sqrt((error ** 2).mean()):6.0f} {np.mean(np.abs(error) / Y_test) * 100:6.2f}%  {beat}")
    return daily


print(f"Trained {train_days.min():%d %b %Y} to {train_days.max():%d %b %Y} ({len(train_days)} days), "
      f"tested {len(test_days)} days of 2026\n")
print(f"  {'Forecast':<52} {'RMSE':>6} {'MAPE':>7}  days better than NESO")
neso_daily = show("NESO, published before 12:00 the day before", neso.loc[test_days].to_numpy())
for option in ["v3 inputs, no embedded forecast", "48 half-hours as inputs", "daily totals as inputs"]:
    model = make_model().fit(inputs(train_days, option), Y_train)
    show(option, model.predict(inputs(test_days, option)), neso_daily)

# Learn demand + embedded output, then take NESO's embedded forecast away again
model = make_model().fit(inputs(train_days, "v3"), Y_train + total(embedded, train_days))
show("demand + embedded, forecast taken away (chosen)", model.predict(inputs(test_days, "v3")) - total(embedded, test_days), neso_daily)

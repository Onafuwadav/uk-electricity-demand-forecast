# Weather inputs for the midday day-ahead run, tested with the weather forecasts that existed at the time.
# Trains on recorded weather (2024-2025) and tests 2026 with Open-Meteo's forecasts made the day before
# ("previous runs"), so the scores match what the live job can do. Also tests embedded solar: the model
# predicts demand plus solar output, and a second model takes the forecast solar output away.
#
# Needs the hourly weather files in data/weather_raw/ (from download_weather.py).
# python experiments/compare_weather.py

import sys
from datetime import date
from datetime import time as clock
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from features import calendar_features, fetch_bank_holidays
from fetch_demand import PERIODS, fetch_demand
from fetch_embedded import fetch_embedded
from fetch_NESO import fetch_official_range
from holidays import school_holiday_flags
from model import make_model, make_ridge
from weather import HEATING_BASE_C, HOURS, daily_from_hourly, load_hourly_raw

START, END = date(2023, 12, 24), date(2026, 11, 30)
TRAIN = ("2024-01-01", "2025-12-31")
TEST = ("2026-01-01", str(END))
LAG = np.timedelta64(2, "D")          # midday run: the last full day is 2 days before the target

demand = fetch_demand(START, END)
solar = fetch_embedded(START, END, "Solar")
bank_holidays = fetch_bank_holidays()
recorded, forecast = load_hourly_raw("archive"), load_hourly_raw("previous_day1")


def usable(first, last, weather):
    days = demand.index[(demand.index >= first) & (demand.index <= last)]
    return days[(days - LAG).isin(demand.index) & days.isin(weather.index) & days.isin(solar.index)]


train_days = usable(*TRAIN, recorded)
test_days = usable(*TEST, forecast)
neso = fetch_official_range(test_days, made_before=clock(12, 0))
test_days = test_days[test_days.isin(neso.index)]
Y_train, Y_test = demand.loc[train_days, PERIODS].to_numpy(), demand.loc[test_days, PERIODS].to_numpy()


def hours(weather, days, name, which=HOURS):
    return weather.loc[days, [f"{name}_h{h}" for h in which]].to_numpy()


def inputs(days, weather, option):
    daily = daily_from_hourly(weather.loc[days])
    temp = daily["temp"].to_numpy()
    parts = [demand.loc[days - LAG, PERIODS].to_numpy(), calendar_features(days, bank_holidays), school_holiday_flags(days),
             temp, np.clip(HEATING_BASE_C - temp, 0, None), daily["solar"].to_numpy()]
    if "wind" in option:
        parts.append(daily["wind"].to_numpy())
    if "all hours" in option:
        parts += [hours(weather, days, "temp"), hours(weather, days, "solar")]
    if "few hours" in option:
        parts += [hours(weather, days, "temp", [8, 12, 17, 20]), hours(weather, days, "solar", [10, 12, 14])]
    if "hourly wind" in option:
        parts.append(hours(weather, days, "wind"))
    return np.column_stack(parts)


def metrics(actual, predicted):
    error = actual - predicted
    return {"RMSE": np.sqrt(np.mean(error ** 2)), "MAE": np.mean(np.abs(error)),
            "MAPE": np.mean(np.abs(error) / actual) * 100,
            "R2": 1 - np.sum(error ** 2) / np.sum((actual - actual.mean()) ** 2)}


def show(name, predicted, low=None, high=None):
    m = metrics(Y_test, predicted)
    held = f"{np.mean((Y_test >= low) & (Y_test <= high)) * 100:5.1f}%" if low is not None else ""
    print(f"  {name:<50} {m['RMSE']:6.0f} {m['MAE']:6.0f} {m['MAPE']:6.2f}% {m['R2']:6.3f}  {held}")


print(f"Trained {train_days.min():%d %b %Y} to {train_days.max():%d %b %Y} ({len(train_days)} days, recorded weather)")
print(f"Tested {test_days.min():%d %b %Y} to {test_days.max():%d %b %Y} ({len(test_days)} days), run at noon the day before\n")
print(f"  {'Forecast':<50} {'RMSE':>6} {'MAE':>6} {'MAPE':>7} {'R2':>6}  80% range held")
show("NESO, published before 12:00 the day before", neso.loc[test_days].to_numpy())
show("Same half-hour last week (baseline)", demand.loc[test_days - np.timedelta64(7, "D"), PERIODS].to_numpy())

options = ["daily", "daily + wind", "daily + few hours", "daily + all hours", "daily + all hours + wind",
           "daily + all hours + hourly wind"]
results = {}
for option in options:
    model = make_model().fit(inputs(train_days, recorded, option), Y_train)
    if option == "daily":
        show("Live inputs, recorded weather (too optimistic)", model.predict(inputs(test_days, recorded, option)))
    low, middle, high = model.predict_range(inputs(test_days, forecast, option))
    results[option] = middle
    show(f"{option.capitalize()}, forecast weather", middle, low, high)

# Train on the forecasts too (they start in March 2024), so the model learns how far to trust them
forecast_train = usable(*TRAIN, forecast)
Y_forecast_train = demand.loc[forecast_train, PERIODS].to_numpy()
for option in ["daily + wind", "daily + all hours + hourly wind"]:
    model = make_model().fit(inputs(forecast_train, forecast, option), Y_forecast_train)
    low, middle, high = model.predict_range(inputs(test_days, forecast, option))
    results[f"{option}, trained on forecasts"] = middle
    show(f"{option.capitalize()}, trained on forecasts ({len(forecast_train)} days)", middle, low, high)

# Embedded solar: predict demand + solar output, then take away solar output predicted from the solar forecast
best = min(options, key=lambda o: metrics(Y_test, results[o])["RMSE"])
S_train, S_test = solar.loc[train_days, PERIODS].to_numpy(), solar.loc[test_days, PERIODS].to_numpy()


def solar_inputs(days, weather):
    doy = 2 * np.pi * days.dayofyear.to_numpy() / 365.25
    return np.column_stack([hours(weather, days, "solar"), np.sin(doy), np.cos(doy)])


solar_model = make_ridge(len(train_days)).fit(solar_inputs(train_days, recorded), S_train)
solar_predicted = np.clip(solar_model.predict(solar_inputs(test_days, forecast)), 0, None)
underlying = make_model().fit(inputs(train_days, recorded, best), Y_train + S_train)
low, middle, high = underlying.predict_range(inputs(test_days, forecast, best))
show(f"{best.capitalize()} + embedded solar", middle - solar_predicted, low - solar_predicted, high - solar_predicted)
print(f"\n  Solar output forecast error: RMSE {np.sqrt(np.mean((S_test - solar_predicted) ** 2)):.0f} MW "
      f"(average daytime output {S_test[:, 14:38].mean():.0f} MW)")

# Test for a true day-ahead run: forecast day D at midday on D-1 instead of the night before.
# At 12:00 on D-1, D-2 is complete but only the first half-hours of D-1 are published.
# NESO's full day-ahead forecast for D comes out at about 11:47 UK time on D-1, so 12:00 is a fair race.
# Compares input options for a midday run, the current evening run, and NESO at the same times.
#
# python experiments/compare_run_time.py        [run at 12:00, 22 half-hours of D-1 known]
# python experiments/compare_run_time.py 10 18  [run at 10:00, 18 half-hours known]

import sys
from datetime import date
from datetime import time as clock
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from features import calendar_features, fetch_bank_holidays
from fetch_demand import PERIODS, fetch_demand
from fetch_NESO import fetch_official_range
from holidays import school_holiday_flags
from model import make_model, rmse
from weather import fetch_weather_history, weather_features

RUN_HOUR = int(sys.argv[1]) if len(sys.argv) > 1 else 12
KNOWN = int(sys.argv[2]) if len(sys.argv) > 2 else 22   # half-hours of D-1 published by RUN_HOUR

START = date(2023, 12, 24)
END = date(2026, 11, 30)
TRAIN = ("2024-01-01", "2025-12-31")
TEST = ("2026-01-01", str(END))

demand = fetch_demand(START, END)
weather = fetch_weather_history(START, END)
bank_holidays = fetch_bank_holidays()
DAY = np.timedelta64(1, "D")


def usable(first, last):
    days = demand.index[(demand.index >= first) & (demand.index <= last)]
    for lag in (1, 2, 3, 7, 8):
        days = days[(days - lag * DAY).isin(demand.index)]
    return days[days.isin(weather.index)]


def loads(days, lag):
    return demand.loc[days - lag * DAY, PERIODS].to_numpy()


def inputs(days, option, d1=None):
    d1 = loads(days, 1) if d1 is None else d1
    d2, d7 = loads(days, 2), loads(days, 7)
    lagged = {"evening": [d1],                         # all of D-1 (the current run, gap left out)
              "D-2 only": [d2],                        # yesterday as seen from the run
              "D-2 + last week": [d2, d7],              # D-2 and the same day a week before D
              "D-2 + D-1 so far": [d2, d1[:, :KNOWN]]}[option]
    return np.hstack(lagged + [calendar_features(days, bank_holidays),
                               school_holiday_flags(days),
                               weather_features(days, weather)])


def mape(actual, predicted):
    return float(np.mean(np.abs(actual - predicted) / actual) * 100)


train_days, test_days = usable(*TRAIN), usable(*TEST)
morning_neso = fetch_official_range(test_days, made_before=clock(RUN_HOUR, 0))
evening_neso = fetch_official_range(test_days, made_before=clock(22, 0))
test_days = test_days[test_days.isin(morning_neso.index) & test_days.isin(evening_neso.index)]
Y_train, Y_test = demand.loc[train_days, PERIODS].to_numpy(), demand.loc[test_days, PERIODS].to_numpy()


def show(name, predicted):
    print(f"  {name:<52} {rmse(Y_test, predicted):6.0f} MW {mape(Y_test, predicted):6.2f}%")


print(f"Trained {train_days.min():%d %b %Y} to {train_days.max():%d %b %Y} ({len(train_days)} days), "
      f"tested {test_days.min():%d %b %Y} to {test_days.max():%d %b %Y} ({len(test_days)} days)")
print(f"Run at {RUN_HOUR:02d}:00 on D-1 with {KNOWN} half-hours of D-1 known. Recorded weather.\n")
print(f"  {'Forecast':<52} {'RMSE':>9} {'MAPE':>7}")
show("Same half-hour last week (naive baseline)", loads(test_days, 7))
show(f"NESO, published before {RUN_HOUR:02d}:00 on D-1", morning_neso.loc[test_days].to_numpy())
show("NESO, published before 22:00 on D-1", evening_neso.loc[test_days].to_numpy())

models = {}
for option in ["evening", "D-2 only", "D-2 + last week", "D-2 + D-1 so far"]:
    models[option] = make_model().fit(inputs(train_days, option), Y_train)
    label = "Evening run, all of D-1 known (current, upper limit)" if option == "evening" else f"Midday: {option}"
    show(label, models[option].predict(inputs(test_days, option)))


# Fill the rest of D-1 like the evening run does: D-1's own midday forecast (made the day before),
# moved by its error over the last 4 known half-hours, then use the evening model on the filled day
def filled_d1(days):
    d1_days = days - DAY
    forecast = models["D-2 + D-1 so far"].predict(inputs(d1_days, "D-2 + D-1 so far"))
    known = loads(days, 1)
    correction = (known[:, KNOWN - 4:KNOWN] - forecast[:, KNOWN - 4:KNOWN]).mean(axis=1, keepdims=True)
    return np.hstack([known[:, :KNOWN], forecast[:, KNOWN:] + correction])


show("Midday: rest of D-1 filled, then evening model", models["evening"].predict(inputs(test_days, "evening", filled_d1(test_days))))

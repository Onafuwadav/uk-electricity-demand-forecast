# Test for an evening run: at 22:00 today's last half-hours aren't published yet,
# so they have to be filled before today can be used as the "yesterday" input for tomorrow.
# Pretends it's 22:00 on each past day, fills the gap in different ways and scores tomorrow's forecast

import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from features import fetch_bank_holidays
from fetch_demand import PERIODS, fetch_demand
from model import build_inputs, make_model, rmse
from weather import fetch_weather_history

KNOWN = int(sys.argv[1]) if len(sys.argv) > 1 else 43

RECENT = 4

END = date.today() - timedelta(days=2)
demand = fetch_demand("2024-12-30", END)
weather = fetch_weather_history("2024-12-30", END)
bank_holidays = fetch_bank_holidays()


def has(d):
    return d in demand.index and d in weather.index


train_days = pd.DatetimeIndex([d for d in demand.index if pd.Timestamp("2025-01-01") <= d <= pd.Timestamp("2025-12-31")
                               and has(d) and has(d - pd.Timedelta(days=1))])
model = make_model().fit(
    build_inputs(demand.loc[train_days - pd.Timedelta(days=1), PERIODS].to_numpy(), train_days, bank_holidays, weather),
    demand.loc[train_days, PERIODS].to_numpy())

targets = pd.DatetimeIndex([d for d in demand.index if d >= pd.Timestamp("2026-01-01")
                            and all(has(d - pd.Timedelta(days=k)) for k in range(3))])
today = targets - pd.Timedelta(days=1)
before = targets - pd.Timedelta(days=2)

today_actual = demand.loc[today, PERIODS].to_numpy()
today_forecast = model.predict(build_inputs(demand.loc[before, PERIODS].to_numpy(), today, bank_holidays, weather))
known_error = today_actual[:, KNOWN - RECENT:KNOWN] - today_forecast[:, KNOWN - RECENT:KNOWN]
correction = known_error.mean(axis=1, keepdims=True)

fills = {
    "All of today known (upper limit)": today_actual[:, KNOWN:],
    "Today's forecast": today_forecast[:, KNOWN:],
    f"Today's forecast + error over last {RECENT} known": today_forecast[:, KNOWN:] + correction,
    "Same half-hours the day before": demand.loc[before, PERIODS].to_numpy()[:, KNOWN:],
    "Last known value repeated": np.repeat(today_actual[:, KNOWN - 1:KNOWN], 48 - KNOWN, axis=1),
}

Y = demand.loc[targets, PERIODS].to_numpy()
print(f"{len(targets)} test days ({targets.min():%d %b %Y} to {targets.max():%d %b %Y}), "
      f"{KNOWN} of 48 half-hours known at run time, RMSE")
print(f"  {'Gap filled with':<46} {'gap':>8} {'tomorrow':>9}")
for name, filled in fills.items():
    today_input = np.hstack([today_actual[:, :KNOWN], filled])
    prediction = model.predict(build_inputs(today_input, targets, bank_holidays, weather))
    print(f"  {name:<46} {rmse(today_actual[:, KNOWN:], filled):6.0f} MW {rmse(Y, prediction):6.0f} MW")

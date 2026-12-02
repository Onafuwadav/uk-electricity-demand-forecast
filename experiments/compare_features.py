# python experiments/compare_features.py            [compares calendar, school holidays & weather]
# python experiments/compare_features.py --years    [compares 1 - 3 years of training data]
# python experiments/compare_features.py --models   [compares Random Forest, Ridge and gradient boosting]

import sys
from datetime import date
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from features import calendar_features, fetch_bank_holidays
from fetch_demand import PERIODS, fetch_demand
from fetch_NESO import fetch_official_range
from holidays import school_holiday_flags
from model import RANDOM_SEED, make_model, rmse
from weather import fetch_weather_history, weather_features

START = date(2022, 12, 31) if "--years" in sys.argv else date(2023, 12, 31)
END = date(2026, 11, 30)
TRAIN = ("2024-01-01", "2025-12-31")

demand = fetch_demand(START, END)
weather = fetch_weather_history(START, END)
bank_holidays = fetch_bank_holidays()


def pairs(first, last):
    days = demand.index[(demand.index >= first) & (demand.index <= last)]
    days = days[(days - np.timedelta64(1, "D")).isin(demand.index) & days.isin(weather.index)]
    return demand.loc[days - np.timedelta64(1, "D"), PERIODS].to_numpy(), demand.loc[days, PERIODS].to_numpy(), days


def inputs(loads, days, school=False, use_weather=True):
    parts = [loads, calendar_features(days, bank_holidays)]
    if school:
        parts.append(school_holiday_flags(days))
    if use_weather:
        parts.append(weather_features(days, weather))
    return np.hstack(parts)


X_train, Y_train, train_days = pairs(*TRAIN)
X_test, Y_test, test_days = pairs("2026-01-01", str(END))

official = fetch_official_range(test_days)
keep = test_days.isin(official.index)
X_test, Y_test, test_days = X_test[keep], Y_test[keep], test_days[keep]
official = official.loc[test_days].to_numpy()


def show(name, predicted):
    print(f"  {name:<48} {rmse(Y_test, predicted):6.0f} MW")


print(f"Trained on {train_days.min():%d %b %Y} to {train_days.max():%d %b %Y} ({len(train_days)} days)")
print(f"Test: {test_days.min():%d %b %Y} to {test_days.max():%d %b %Y} ({len(test_days)} days with an official forecast), RMSE")
show("NESO", official)
show("Baseline", X_test)

print("\nInputs (Random Forest)")
for name, school, use_weather in [("Calendar", False, False),
                                  ("Calendar + school holidays", True, False),
                                  ("Calendar + weather (live inputs)", False, True),
                                  ("Calendar + school holidays + weather", True, True)]:
    model = make_model().fit(inputs(X_train, train_days, school, use_weather), Y_train)
    show(name, model.predict(inputs(X_test, test_days, school, use_weather)))


if "--years" in sys.argv:
    print("\nTraining period (Random Forest, live inputs)")
    for first in ["2025-01-01", "2024-01-01", "2023-01-01"]:
        X_tr, Y_tr, days_tr = pairs(first, "2025-12-31")
        model = make_model().fit(inputs(X_tr, days_tr), Y_tr)
        show(f"{first[:4]}-2025 ({len(days_tr)} days)", model.predict(inputs(X_test, test_days)))


def ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20), cv=TimeSeriesSplit(5)))


def boosting():
    return MultiOutputRegressor(HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=RANDOM_SEED))


if "--models" in sys.argv:
    train_in, test_in = inputs(X_train, train_days), inputs(X_test, test_days)
    predictions = {"Random Forest (live model)": make_model().fit(train_in, Y_train).predict(test_in),
                   "Gradient boosting": boosting().fit(train_in, Y_train).predict(test_in),
                   "Ridge": ridge().fit(train_in, Y_train).predict(test_in)}

    change = ridge().fit(train_in, Y_train - X_train)
    predictions["Ridge, predicting change from yesterday"] = X_test + change.predict(test_in)

    ridge_errors = np.zeros_like(Y_train)
    folds = list(TimeSeriesSplit(5).split(train_in))
    for fit_rows, error_rows in folds:
        fitted = ridge().fit(train_in[fit_rows], Y_train[fit_rows])
        ridge_errors[error_rows] = Y_train[error_rows] - fitted.predict(train_in[error_rows])
    has_error = np.concatenate([rows for _, rows in folds])
    fix = boosting().fit(train_in[has_error], ridge_errors[has_error])
    predictions["Ridge + boosting on Ridge's errors"] = predictions["Ridge"] + fix.predict(test_in)

    print("\nModel type (live inputs)")
    for name, predicted in predictions.items():
        show(name, predicted)

    winter = test_days.month.isin([1, 2, 3, 10, 11, 12])
    print(f"\n  {'RMSE by season (MW)':<48} {'Oct-Mar':>8} {'Apr-Sep':>8}")
    for name, predicted in {"Official": official, **predictions}.items():
        print(f"  {name:<48} {rmse(Y_test[winter], predicted[winter]):8.0f} {rmse(Y_test[~winter], predicted[~winter]):8.0f}")

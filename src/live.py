import argparse
import json
import os
import subprocess
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from features import fetch_bank_holidays
from fetch_demand import fetch_day_so_far, fetch_demand
from fetch_NESO import fetch_official, fetch_official_latest
from model import build_inputs, make_model, rmse
from weather import fetch_weather_history, fetch_weather_recent

UK = ZoneInfo("Europe/London")
ROOT = Path(__file__).resolve().parent.parent
LIVE = ROOT / "live"
SITE = ROOT / "site"
PERIODS = [f"p{i}" for i in range(1, 49)]

TRAIN_DAYS = 730
HOLDOUT_DAYS = 28
MIN_HOLDOUT_DAYS = 14

EVENING_HOUR = 22
LATE_HOUR = 12  
RECENT = 4  
MAX_FILLED = 12

OFFICIAL_DAYS = 14


def _read_csv(name, index_col="date"):
    path = LIVE / name
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, index_col=index_col, parse_dates=[index_col], dtype={"model_version": str})


def _write_csv(df, name):
    LIVE.mkdir(exist_ok=True)
    df.sort_index().to_csv(LIVE / name, float_format="%.1f")


def _read_models():
    path = LIVE / "models.json"
    return json.loads(path.read_text()) if path.exists() else []


def _write_models(models):
    LIVE.mkdir(exist_ok=True)
    (LIVE / "models.json").write_text(json.dumps(models, indent=2) + "\n")


def current_model(models):
    accepted = [m for m in models if m["accepted"]]
    return accepted[-1] if accepted else None


def major_minor(value):
    parts = str(value).lstrip("v").split(".") + ["0"]
    return f"{parts[0]}.{parts[1]}"


def code_tag():
    try:
        tag = subprocess.run(["git", "describe", "--tags", "--abbrev=0", "--match", "v[0-9]*"],
                             cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "1.0"                      # no tags yet
    return major_minor(tag)


def code_version(model):
    return major_minor(model.get("code", 1))


def label(model):
    return f"{code_version(model)}.{model.get('retrain', 0)}"


def tidy_label(value):
    parts = str(value).split(".")
    if len(parts) == 1:
        return f"{parts[0]}.0.0"
    if len(parts) == 2:
        return f"{parts[0]}.0.{parts[1]}"
    return str(value)


def update_history(today):
    history = _read_csv("history.csv")
    yesterday = today - timedelta(days=1)

    first = (history.index.max().date() + timedelta(days=1)) if len(history) else yesterday - timedelta(days=TRAIN_DAYS + 40)
    if first <= yesterday:

        print(f"Fetching demand for {first} to {yesterday}")
        new = fetch_demand(first, yesterday)

        history = pd.concat([history, new])
        history = history[~history.index.duplicated(keep="last")]
        _write_csv(history, "history.csv")

        print(f"  {len(new)} new day(s), history now {len(history)} days")

    weather = _read_csv("weather.csv")

    if len(weather) == 0:
        start = history.index.min().date()
        weather = fetch_weather_history(start, yesterday - timedelta(days=7), use_cache=False)

    recent = fetch_weather_recent(past_days=10, forecast_days=2)
    weather = pd.concat([weather, recent])
    weather = weather[~weather.index.duplicated(keep="last")]
    observed = weather[weather.index.date < today]
    _write_csv(observed, "weather.csv")

    return history, observed, recent


def refetch(dates):
    history = _read_csv("history.csv")
    for d in dates:
        new = fetch_demand(d, d)
        history = history.drop(pd.Timestamp(d), errors="ignore")
        if len(new):
            history = pd.concat([history, new])
        print(f"Refetched {d}: {'replaced' if len(new) else 'no complete data, removed'}")
    _write_csv(history, "history.csv")


def backfill(start):
    history = _read_csv("history.csv")
    first = history.index.min().date()
    start = date.fromisoformat(start)
    if start < first:
        new = fetch_demand(start, first - timedelta(days=1))
        history = pd.concat([history, new])
        history = history[~history.index.duplicated(keep="last")]
        _write_csv(history, "history.csv")
        print(f"Added {len(new)} day(s) of demand, history now {history.index.min():%Y-%m-%d} to {history.index.max():%Y-%m-%d}")

    today = datetime.now(UK).date()
    weather = fetch_weather_history(history.index.min().date(), today - timedelta(days=7), use_cache=False)
    recent = fetch_weather_recent(past_days=10, forecast_days=1)
    weather = pd.concat([weather, recent])
    weather = weather[~weather.index.duplicated(keep="last")]
    _write_csv(weather[weather.index.date < today], "weather.csv")
    print(f"Weather fetched again for {weather.index.min():%Y-%m-%d} to {today - timedelta(days=1)}")


def training_pairs(history, weather, bank_holidays, first_target, last_target):
    days = history.index
    pairs = [d for d in days if first_target <= d <= last_target and (d - pd.Timedelta(days=1)) in days]

    targets = pd.DatetimeIndex(pairs)
    previous = history.loc[targets - pd.Timedelta(days=1), PERIODS].to_numpy()

    X = build_inputs(previous, targets, bank_holidays, weather)
    Y = history.loc[targets, PERIODS].to_numpy()

    return X, Y, targets


def fit(version, history, weather, bank_holidays):
    X, Y, _ = training_pairs(history, weather, bank_holidays,
                             pd.Timestamp(version["train_start"]), pd.Timestamp(version["train_end"]))
    
    return make_model().fit(X, Y)


def retrain(today, history, weather, bank_holidays, models):
    yesterday = pd.Timestamp(today - timedelta(days=1))
    live = current_model(models)
    code = code_tag()

    attempt = {"code": code,
               "created": str(today),
               "train_start": str((yesterday - pd.Timedelta(days=TRAIN_DAYS - 1)).date()),
               "train_end": str(yesterday.date())}

    if live is None or code_version(live) != code:
        note = "first model" if live is None else f"new code version v{code}, replaces v{label(live)}"
        attempt.update(retrain=0, accepted=True, note=note)
        attempt["version"] = label(attempt)
        models.append(attempt)

        print(f"Model v{label(attempt)}: {note}, trained {attempt['train_start']} to {attempt['train_end']}")
        return

    holdout_start = max(yesterday - pd.Timedelta(days=HOLDOUT_DAYS - 1), pd.Timestamp(live["train_end"]) + pd.Timedelta(days=1))
    X_hold, Y_hold, hold_days = training_pairs(history, weather, bank_holidays, holdout_start, yesterday)

    if len(hold_days) < MIN_HOLDOUT_DAYS:
        attempt.update(version=None, accepted=False, note=f"skipped, only {len(hold_days)} unseen days to compare on")
        models.append(attempt)

        print(f"Retrain skipped: only {len(hold_days)} unseen days since the live model was trained")
        return

    candidate = make_model()
    X_c, Y_c, _ = training_pairs(history, weather, bank_holidays,
                                 holdout_start - pd.Timedelta(days=TRAIN_DAYS), holdout_start - pd.Timedelta(days=1))
    candidate.fit(X_c, Y_c)
    live_model = fit(live, history, weather, bank_holidays)
    rmse_candidate = rmse(Y_hold, candidate.predict(X_hold))
    rmse_live = rmse(Y_hold, live_model.predict(X_hold))
    accepted = rmse_candidate < rmse_live
    attempt.update(accepted=accepted,
                   holdout=f"{hold_days.min():%Y-%m-%d} to {hold_days.max():%Y-%m-%d} ({len(hold_days)} days)",
                   holdout_rmse_new=round(rmse_candidate), holdout_rmse_live=round(rmse_live),
                   replaces=label(live))
    if accepted:
        attempt["retrain"] = live.get("retrain", 0) + 1
        attempt["version"] = label(attempt)
    else:
        attempt["version"] = None
    models.append(attempt)
    verdict = f"accepted as v{label(attempt)}" if accepted else f"rejected, v{label(live)} stays live"
    print(f"Retrain: new {rmse_candidate:.0f} MW vs live {rmse_live:.0f} MW on unseen days, {verdict}")



def official(day, latest=False):
    try:
        return fetch_official_latest(day) if latest else fetch_official(day)
    except (requests.RequestException, OSError, ValueError, KeyError) as error:  
        print(f"No official forecast for {day}: {error}")
        return None


def add_official(forecasts, today):
    columns = [f"o{p}" for p in PERIODS]
    forecasts = forecasts.reindex(columns=forecasts.columns.union(columns, sort=False))
    for day in forecasts.index:
        if not pd.isna(forecasts.loc[day, columns[0]]) or day < pd.Timestamp(today) - pd.Timedelta(days=OFFICIAL_DAYS):
            continue
        values = official(day.date())
        if values is not None:
            forecasts.loc[day, columns] = values
    return forecasts


def score(history, forecasts):
    scores = _read_csv("scores.csv")
    for day, row in forecasts.iterrows():
        if day not in history.index:
            continue
        actual = history.loc[day, PERIODS].to_numpy(dtype=float)
        has_official = "op1" in row and not pd.isna(row["op1"])
        official_values = row[[f"o{p}" for p in PERIODS]].to_numpy(dtype=float) if has_official else None

        baseline = row[[f"b{p}" for p in PERIODS]].to_numpy(dtype=float)

        if day in scores.index:
            if has_official and pd.isna(scores.loc[day].get("rmse_official", np.nan)):
                scores.loc[day, "rmse_official"] = rmse(actual, official_values)
                scores.loc[day, "peak_official"] = official_values.max()
            # and the baseline's peak for days scored before it was saved
            if pd.isna(scores.loc[day].get("peak_baseline", np.nan)):
                scores.loc[day, "peak_baseline"] = baseline.max()
            continue

        predicted = row[PERIODS].to_numpy(dtype=float)
        new = pd.DataFrame([{"model_version": tidy_label(row["model_version"]), "rmse_model": rmse(actual, predicted),
                             "rmse_baseline": rmse(actual, baseline),
                             "rmse_official": rmse(actual, official_values) if has_official else np.nan,
                             "peak_actual": actual.max(), "peak_predicted": predicted.max(),
                             "peak_official": official_values.max() if has_official else np.nan,
                             "peak_baseline": baseline.max()}],
                           index=pd.DatetimeIndex([day], name="date"))
        scores = pd.concat([scores, new]) if len(scores) else new
        print(f"Scored {day:%Y-%m-%d}: model {new['rmse_model'].iloc[0]:.0f} MW, baseline {new['rmse_baseline'].iloc[0]:.0f} MW")
    if len(scores):
        scores.index.name = "date"
        _write_csv(scores, "scores.csv")


def target_day(now, force=False):
    if now.hour >= EVENING_HOUR or (force and now.hour >= LATE_HOUR):
        return now.date() + timedelta(days=1)
    if now.hour < LATE_HOUR:
        return now.date()
    return None


# Fill the half-hours of today not published yet with today's forecast, moved by its average error
# over the last RECENT known half-hours. Without a forecast, use the same half-hours the day before.
def fill_gap(known, forecast=None, day_before=None):
    values = pd.Series(known, dtype=float)
    last = values.last_valid_index()
    if last is None:
        return None
    values = values.interpolate(limit_area="inside").bfill().to_numpy(copy=True)   # gaps before the last known one
    if last == 47:
        return values
    recent = slice(max(0, last - RECENT + 1), last + 1)
    if forecast is not None:
        values[last + 1:] = forecast[last + 1:] + np.mean(values[recent] - forecast[recent])
    elif day_before is not None:
        values[last + 1:] = day_before[last + 1:]
    else:
        return None
    return values


# The 48 inputs for the day before the target, and how many half-hours had to be filled in
def latest_loads(day, history, forecasts):
    day = pd.Timestamp(day)
    if day in history.index:
        return history.loc[day, PERIODS].to_numpy(dtype=float), 0
    known = fetch_day_so_far(day.date())
    missing = int(np.isnan(known).sum())
    if missing > MAX_FILLED:
        return None, missing
    forecast = forecasts.loc[day, PERIODS].to_numpy(dtype=float) if day in forecasts.index else None
    before = day - pd.Timedelta(days=1)
    day_before = history.loc[before, PERIODS].to_numpy(dtype=float) if before in history.index else None
    return fill_gap(known, forecast, day_before), missing


# Retrain on the first run of each month
def retrain_due(models, today):
    return not models or models[-1]["created"][:7] != f"{today:%Y-%m}"


def daily(force=False, force_retrain=False):
    now = datetime.now(UK)
    today = now.date()
    target = target_day(now, force)

    if target is None:
        print(f"Forecasts are made from {EVENING_HOUR}:00 UK time (it is {now:%H:%M})")
        return False
    forecasts = _read_csv("forecasts.csv")
    if pd.Timestamp(target) in forecasts.index and not force:
        print(f"Already forecast {target}")
        return False

    history, weather, recent = update_history(today)
    bank_holidays = fetch_bank_holidays()
    if len(forecasts):
        forecasts = add_official(forecasts, today)
        _write_csv(forecasts, "forecasts.csv")
    score(history, forecasts)

    models = _read_models()
    live = current_model(models)
    if live is None or code_version(live) != code_tag() or retrain_due(models, today) or force_retrain:
        retrain(today, history, weather, bank_holidays, models)
        _write_models(models)
    live = current_model(models)

    input_day = target - timedelta(days=1)
    loads, filled = latest_loads(input_day, history, forecasts)
    if loads is None:
        print(f"Only {48 - filled} of 48 half-hours of {input_day} published so far, so no forecast yet")
        return True
    model = fit(live, history, weather, bank_holidays)
    target = pd.DatetimeIndex([pd.Timestamp(target)])
    all_weather = pd.concat([weather, recent[recent.index.date >= today]])
    X = build_inputs(loads[np.newaxis, :], target, bank_holidays, all_weather)
    prediction = model.predict(X)[0]

    row = {"model_version": label(live), "made_at": now.strftime("%Y-%m-%d %H:%M"), "filled": filled,
           "temp_forecast": all_weather.loc[target[0], "temp"], "solar_forecast": all_weather.loc[target[0], "solar"]}
    row.update(dict(zip(PERIODS, prediction)))
    row.update({f"b{p}": v for p, v in zip(PERIODS, loads)})
    official_values = official(target[0].date(), latest=True)
    if official_values is not None:
        row.update({f"o{p}": v for p, v in zip(PERIODS, official_values)})
    new = pd.DataFrame([row], index=pd.DatetimeIndex(target, name="date"))
    forecasts = pd.concat([forecasts[forecasts.index != target[0]], new]) if len(forecasts) else new
    _write_csv(forecasts, "forecasts.csv")
    print(f"Forecast for {target[0]:%Y-%m-%d} made with model v{label(live)}, "
          f"{filled} half-hour(s) of {input_day} filled in: peak {prediction.max():.0f} MW")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["daily", "site", "refetch", "backfill"])
    parser.add_argument("dates", nargs="*", help="Days to refetch, e.g. 2026-03-29 2026-10-25")
    parser.add_argument("--force", action="store_true", help="Run now")
    parser.add_argument("--retrain", action="store_true", help="Retrain now")
    args = parser.parse_args()
    if args.command == "daily":
        ran = daily(force=args.force, force_retrain=args.retrain)
        github_output = os.environ.get("GITHUB_OUTPUT")
        if github_output:
            with open(github_output, "a") as fh:
                fh.write(f"ran={'true' if ran else 'false'}\n")
    elif args.command == "refetch":
        refetch(args.dates)
    elif args.command == "backfill":
        backfill(args.dates[0])
    else:
        from pages import (
            build_site,
        )
        build_site()

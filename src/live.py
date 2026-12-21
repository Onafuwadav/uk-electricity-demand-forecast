import argparse
import json
import os
import subprocess
from datetime import date, datetime, timedelta
from datetime import time as clock
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from embedded import fetch_current, summary, total
from features import fetch_bank_holidays
from fetch_demand import fetch_demand
from fetch_NESO import fetch_official, fetch_official_latest
from model import build_inputs, make_model, rmse
from weather import daily_from_hourly, fetch_forecast_history, fetch_hourly_recent

UK = ZoneInfo("Europe/London")
ROOT = Path(__file__).resolve().parent.parent
LIVE = ROOT / "live"
SITE = ROOT / "site"
PERIODS = [f"p{i}" for i in range(1, 49)]

TRAIN_DAYS = 730
HOLDOUT_DAYS = 28
MIN_HOLDOUT_DAYS = 14

RUN_HOUR = 12      # NESO's full day-ahead forecast is out by about 11:47 UK time, so forecast tomorrow from noon
INPUT_LAG = 2      # at noon the last complete day is yesterday, i.e. 2 days before the day being forecast
BASELINE_LAG = 7   # baseline: the same half-hour a week before

OFFICIAL_DAYS = 14
WEATHER = "weather_hourly.csv"   # hourly weather forecasts as made the day before, one row per day
EMBEDDED = "embedded.csv"        # NESO embedded wind (w) and solar (s) forecasts as made by noon the day before


def _read_csv(name, index_col="date"):
    path = LIVE / name
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, index_col=index_col, parse_dates=[index_col], dtype={"model_version": str})


def _write_csv(df, name, float_format="%.1f"):
    LIVE.mkdir(exist_ok=True)
    df.sort_index().to_csv(LIVE / name, float_format=float_format)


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

    weather = _read_csv(WEATHER)
    first = history.index.min().date() if len(weather) == 0 else yesterday - timedelta(days=9)
    weather = pd.concat([weather, fetch_forecast_history(first, yesterday)])
    weather = weather[~weather.index.duplicated(keep="last")]
    _write_csv(weather, WEATHER)

    upcoming = fetch_hourly_recent(past_days=0, forecast_days=3)      # the latest forecast for the next days
    return history, weather, upcoming


# Save NESO's embedded wind and solar forecast for days after today that don't have one yet,
# so each day keeps the forecast made the day before (from the noon run, or the first run after it)
def update_embedded(today):
    table = _read_csv(EMBEDDED)
    try:
        current = fetch_current()
    except (requests.RequestException, OSError, ValueError, KeyError, StopIteration) as error:
        print(f"No embedded wind and solar forecast: {error}")
        return table
    new = current[(current.index.date > today) & ~current.index.isin(table.index)]
    if len(new):
        table = pd.concat([table, new]) if len(table) else new
        _write_csv(table, EMBEDDED, float_format="%.0f")
    return table


def embedded_for(table, day):
    if day in table.index:
        return total(table, [day])[0]
    # Missing forecast: use the same day last week, else the latest one saved
    fallback = day - pd.Timedelta(days=7) if day - pd.Timedelta(days=7) in table.index else table.index.max()
    print(f"No embedded forecast for {day:%Y-%m-%d}, using {fallback:%Y-%m-%d}'s")
    return total(table, [fallback])[0]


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

    yesterday = datetime.now(UK).date() - timedelta(days=1)
    weather = fetch_forecast_history(history.index.min().date(), yesterday)
    _write_csv(weather, WEATHER)
    print(f"Weather forecasts fetched for {weather.index.min():%Y-%m-%d} to {weather.index.max():%Y-%m-%d}")


# With embedded forecasts, the target is demand + NESO's embedded wind and solar forecast for that day
def training_pairs(history, weather, bank_holidays, first_target, last_target, embedded=None):
    days = history.index
    lag = pd.Timedelta(days=INPUT_LAG)
    pairs = [d for d in days if first_target <= d <= last_target and (d - lag) in days
             and (embedded is None or d in embedded.index)]

    targets = pd.DatetimeIndex(pairs)
    previous = history.loc[targets - lag, PERIODS].to_numpy()

    X = build_inputs(previous, targets, bank_holidays, weather)
    Y = history.loc[targets, PERIODS].to_numpy()
    if embedded is not None:
        Y = Y + total(embedded, targets)

    return X, Y, targets


def fit(version, history, weather, bank_holidays, embedded=None):
    X, Y, _ = training_pairs(history, weather, bank_holidays,
                             pd.Timestamp(version["train_start"]), pd.Timestamp(version["train_end"]), embedded)
    
    return make_model().fit(X, Y)


def retrain(today, history, weather, bank_holidays, models, embedded=None):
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
    X_hold, Y_hold, hold_days = training_pairs(history, weather, bank_holidays, holdout_start, yesterday, embedded)

    if len(hold_days) < MIN_HOLDOUT_DAYS:
        attempt.update(version=None, accepted=False, note=f"skipped, only {len(hold_days)} unseen days to compare on")
        models.append(attempt)

        print(f"Retrain skipped: only {len(hold_days)} unseen days since the live model was trained")
        return

    candidate = make_model()
    X_c, Y_c, _ = training_pairs(history, weather, bank_holidays,
                                 holdout_start - pd.Timedelta(days=TRAIN_DAYS), holdout_start - pd.Timedelta(days=1), embedded)
    candidate.fit(X_c, Y_c)
    live_model = fit(live, history, weather, bank_holidays, embedded)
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



def official(day, latest=False, made_before=clock(RUN_HOUR, 0)):
    try:
        return fetch_official_latest(day) if latest else fetch_official(day, made_before)
    except (requests.RequestException, OSError, ValueError, KeyError) as error:  
        print(f"No official forecast for {day}: {error}")
        return None


def add_official(forecasts, today):
    columns = [f"o{p}" for p in PERIODS]
    forecasts = forecasts.reindex(columns=forecasts.columns.union(columns, sort=False))
    for day in forecasts.index:
        if not pd.isna(forecasts.loc[day, columns[0]]) or day < pd.Timestamp(today) - pd.Timedelta(days=OFFICIAL_DAYS):
            continue
        values = official(day.date(), made_before=clock(RUN_HOUR, 0))
        if values is not None:
            forecasts.loc[day, columns] = values
    return forecasts


def mape(actual, predicted):
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(predicted)) / np.asarray(actual)) * 100)


# Share of the day's half-hours (0 to 1) that fell inside the forecast's 80% range, or None for old forecasts without one
def in_range(row, actual):
    lows, highs = [f"l{p}" for p in PERIODS], [f"u{p}" for p in PERIODS]
    if lows[0] not in row or pd.isna(row[lows[0]]):
        return None
    return float(np.mean((actual >= row[lows].to_numpy(dtype=float)) & (actual <= row[highs].to_numpy(dtype=float))))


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
            if has_official and pd.isna(scores.loc[day].get("mape_official", np.nan)):
                scores.loc[day, "mape_official"] = mape(actual, official_values)
            # and the baseline's peak and the MAPEs for days scored before they were saved
            if pd.isna(scores.loc[day].get("peak_baseline", np.nan)):
                scores.loc[day, "peak_baseline"] = baseline.max()
            if pd.isna(scores.loc[day].get("in_range", np.nan)) and (share := in_range(row, actual)) is not None:
                scores.loc[day, "in_range"] = share
            if pd.isna(scores.loc[day].get("mape_model", np.nan)):
                scores.loc[day, "mape_model"] = mape(actual, row[PERIODS].to_numpy(dtype=float))
                scores.loc[day, "mape_baseline"] = mape(actual, baseline)
            continue

        predicted = row[PERIODS].to_numpy(dtype=float)
        new = pd.DataFrame([{"model_version": tidy_label(row["model_version"]), "rmse_model": rmse(actual, predicted),
                             "rmse_baseline": rmse(actual, baseline),
                             "rmse_official": rmse(actual, official_values) if has_official else np.nan,
                             "peak_actual": actual.max(), "peak_predicted": predicted.max(),
                             "peak_official": official_values.max() if has_official else np.nan,
                             "peak_baseline": baseline.max(),
                             "mape_model": mape(actual, predicted), "mape_baseline": mape(actual, baseline),
                             "mape_official": mape(actual, official_values) if has_official else np.nan,
                             "in_range": in_range(row, actual)}],
                           index=pd.DatetimeIndex([day], name="date"))
        scores = pd.concat([scores, new]) if len(scores) else new
        print(f"Scored {day:%Y-%m-%d}: model {new['rmse_model'].iloc[0]:.0f} MW, baseline {new['rmse_baseline'].iloc[0]:.0f} MW")
    if len(scores):
        scores.index.name = "date"
        _write_csv(scores, "scores.csv", "%.2f")     # 2 decimals for MAPE


# From noon forecast tomorrow. A run that GitHub starts after midnight forecasts today (late).
def target_day(now, force=False):
    if now.hour >= RUN_HOUR or force:
        return now.date() + timedelta(days=1)
    return now.date()


# Demand for one day from history, or None if that day isn't complete
def day_loads(day, history):
    day = pd.Timestamp(day)
    return history.loc[day, PERIODS].to_numpy(dtype=float) if day in history.index else None


# Retrain on the first run of each month
def retrain_due(models, today):
    return not models or models[-1]["created"][:7] != f"{today:%Y-%m}"


def daily(force=False, force_retrain=False):
    now = datetime.now(UK)
    today = now.date()
    target = target_day(now, force)

    forecasts = _read_csv("forecasts.csv")
    if pd.Timestamp(target) in forecasts.index and not force:
        print(f"Already forecast {target}")
        return False

    history, weather, upcoming = update_history(today)
    embedded = update_embedded(today)
    bank_holidays = fetch_bank_holidays()
    if len(forecasts):
        forecasts = add_official(forecasts, today)
        _write_csv(forecasts, "forecasts.csv")
    score(history, forecasts)

    models = _read_models()
    live = current_model(models)
    if live is None or code_version(live) != code_tag() or retrain_due(models, today) or force_retrain:
        retrain(today, history, weather, bank_holidays, models, embedded)
        _write_models(models)
    live = current_model(models)

    input_day = target - timedelta(days=INPUT_LAG)
    loads = day_loads(input_day, history)
    baseline = day_loads(target - timedelta(days=BASELINE_LAG), history)
    if loads is None or baseline is None:
        print(f"No complete demand for {input_day} or a week before {target} yet, so no forecast")
        return True
    model = fit(live, history, weather, bank_holidays, embedded)
    target = pd.DatetimeIndex([pd.Timestamp(target)])
    all_weather = pd.concat([weather[weather.index.date < today], upcoming[upcoming.index.date >= today]])
    X = build_inputs(loads[np.newaxis, :], target, bank_holidays, all_weather)
    day_weather = daily_from_hourly(all_weather.loc[target]).iloc[0]
    embedded_total = embedded_for(embedded, target[0])
    low, prediction, high = (values[0] - embedded_total for values in model.predict_range(X))

    row = {"model_version": label(live), "made_at": now.strftime("%Y-%m-%d %H:%M"),
           "temp_forecast": day_weather["temp"], "solar_forecast": day_weather["solar"],
           "wind_forecast": day_weather["wind"],
           **(summary(embedded, target[0]) if target[0] in embedded.index else {})}
    row.update(dict(zip(PERIODS, prediction)))
    row.update({f"l{p}": v for p, v in zip(PERIODS, low)})       # 80% range: 10th percentile
    row.update({f"u{p}": v for p, v in zip(PERIODS, high)})      # and 90th percentile
    row.update({f"b{p}": v for p, v in zip(PERIODS, baseline)})
    official_values = official(target[0].date(), latest=True)
    if official_values is not None:
        row.update({f"o{p}": v for p, v in zip(PERIODS, official_values)})
    new = pd.DataFrame([row], index=pd.DatetimeIndex(target, name="date"))
    forecasts = pd.concat([forecasts[forecasts.index != target[0]], new]) if len(forecasts) else new
    _write_csv(forecasts, "forecasts.csv")
    late = " (late: made on the day itself)" if target[0].date() <= today else ""
    print(f"Forecast for {target[0]:%Y-%m-%d} made with model v{label(live)} from demand on {input_day}: "
          f"peak {prediction.max():.0f} MW{late}")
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

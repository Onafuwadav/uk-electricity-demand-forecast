# Results website: a main page (index.html) and a details page (details.html), built from the files in live/

from datetime import datetime
from html import escape

import matplotlib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
import requests

from features import fetch_bank_holidays
from fetch_demand import fetch_day_so_far
from holidays import school_holiday_flags
from live import (
    PERIODS,
    SITE,
    UK,
    _read_csv,
    _read_models,
    current_model,
    label,
    tidy_label,
)
from weather import HEATING_BASE_C

matplotlib.use("Agg")

MODEL, OFFICIAL, BASELINE, ACTUAL = "#8523DB", "#E07B00", "#999999", "#1d1a20"
HOURS = np.arange(48) / 2              # slot 1 = 00:00, slot 48 = 23:30
ACCURACY_DAYS = 30
TABLE_DAYS = 7



def _values(row, prefix=""):
    columns = [f"{prefix}{p}" for p in PERIODS]
    if not all(c in row for c in columns) or pd.isna(row[columns[0]]):
        return None
    return row[columns].to_numpy(dtype=float)


def _hour_axis(ax):
    ax.set_xticks(range(0, 25, 3))
    ax.set_xlim(0, 24)
    ax.set_xlabel("Time (UK)")
    ax.grid(alpha=0.3)


def _save(fig, name):
    for ax in fig.axes:
        ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    fig.tight_layout()
    fig.savefig(SITE / name, dpi=120)
    plt.close(fig)


def _mw(value):
    return "–" if pd.isna(value) else f"{value:,.0f}"


def _actual_so_far(ax, day):
    # Demand published so far for a day that's still happening (None if it can't be fetched)
    try:
        actual = fetch_day_so_far(day.date())
    except (requests.RequestException, OSError, ValueError, KeyError) as error:
        print(f"No demand so far for {day:%Y-%m-%d}: {error}")
        return None
    ax.plot(HOURS, actual, color=ACTUAL, lw=2, label="Actual so far")
    return actual


def _error_so_far(actual, predicted):
    if actual is None or predicted is None or np.isnan(actual).all():
        return ""
    known = ~np.isnan(actual)
    return f", {np.sqrt(np.mean((actual[known] - predicted[known]) ** 2)):,.0f} MW off so far"


def _day_chart(row, day, name, so_far=False):
    fig, ax = plt.subplots(figsize=(10, 4))
    actual = _actual_so_far(ax, day) if so_far else None
    model, official, baseline = _values(row), _values(row, "o"), _values(row, "b")
    ax.plot(HOURS, model, color=MODEL, lw=1.5 if so_far else 2, label=f"My model{_error_so_far(actual, model)}")
    if official is not None:
        ax.plot(HOURS, official, color=OFFICIAL, lw=1.5, ls="--", label=f"NESO{_error_so_far(actual, official)}")
    if so_far:
        if baseline is not None:
            ax.plot(HOURS, baseline, color=BASELINE, lw=1, ls=":", label=f"Baseline{_error_so_far(actual, baseline)}")
        ax.set_title(f"Forecasts vs Actual so far: {day:%A %d %B %Y}")
    else:
        ax.set_title(f"Forecast for {day:%A %d %B %Y}")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_ylabel("Demand (MW)")
    _hour_axis(ax)
    _save(fig, name)


def forecast_chart(forecasts, now):
    if not len(forecasts):
        return
    day = forecasts.index.max()
    _day_chart(forecasts.loc[day], day, "forecast.png", so_far=day.date() == now.date())


def today_chart(forecasts, now):
    day = pd.Timestamp(now.date())
    if day not in forecasts.index or forecasts.index.max() == day:
        return False
    _day_chart(forecasts.loc[day], day, "today.png", so_far=True)
    return True


def yesterday_chart(scores, forecasts, history):
    fig, ax = plt.subplots(figsize=(10, 4))
    if len(scores):
        day = scores.index.max()
        row, s = forecasts.loc[day], scores.loc[day]
        ax.plot(HOURS, history.loc[day, PERIODS].to_numpy(dtype=float), color=ACTUAL, lw=2, label="Actual")
        ax.plot(HOURS, _values(row), color=MODEL, lw=1.5, label=f"My model, {_mw(s['rmse_model'])} MW off")
        if (official := _values(row, "o")) is not None:
            ax.plot(HOURS, official, color=OFFICIAL, lw=1.5, ls="--", label=f"NESO, {_mw(s.get('rmse_official'))} MW off")
        ax.plot(HOURS, _values(row, "b"), color=BASELINE, lw=1, ls=":", label=f"Baseline, {_mw(s['rmse_baseline'])} MW off")
        ax.set_title(f"{day:%A %d %B %Y}: Forecasts vs Actual")
        ax.legend(loc="upper left", fontsize=9)
    ax.set_ylabel("Demand (MW)")
    _hour_axis(ax)
    _save(fig, "yesterday.png")


def daily_error_chart(scores, models):
    fig, ax = plt.subplots(figsize=(10, 4))
    if len(scores):
        ax.plot(scores.index, scores["rmse_baseline"], "o-", color=BASELINE, ms=3, lw=1, label="Baseline")
        if "rmse_official" in scores and scores["rmse_official"].notna().any():
            ax.plot(scores.index, scores["rmse_official"], "o--", color=OFFICIAL, ms=3, lw=1.2, label="NESO")
        ax.plot(scores.index, scores["rmse_model"], "o-", color=MODEL, ms=3, lw=1.5, label="My model")
        first, last = scores.index.min(), scores.index.max()
        ax.set_xlim(first - pd.Timedelta(days=1), max(last, first + pd.Timedelta(days=6)) + pd.Timedelta(days=1))
        ax.set_ylim(0, scores[["rmse_model", "rmse_baseline"]].to_numpy().max() * 1.3)
        locator = mdates.AutoDateLocator(minticks=3, maxticks=10)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        for m in models:
            created = pd.Timestamp(m["created"])
            if m["accepted"] and ax.get_xlim()[0] <= mdates.date2num(created) <= ax.get_xlim()[1]:
                ax.axvline(created, color=MODEL, ls="--", lw=1, alpha=0.6)
                ax.text(created, ax.get_ylim()[1], f" v{label(m)}", va="top", fontsize=9, color=MODEL)
        ax.legend(loc="upper right", ncol=3, fontsize=9)
    ax.set_ylabel("Daily error, RMSE (MW)")
    ax.set_title("Forecasts Daily Error")
    ax.grid(alpha=0.3)
    _save(fig, "daily_error.png")


def error_by_time_chart(scores, forecasts, history):
    fig, ax = plt.subplots(figsize=(10, 4))
    days = [d for d in scores.index if d in forecasts.index and d in history.index]
    if days:
        actual = history.loc[days, PERIODS].to_numpy(dtype=float)
        rows = [forecasts.loc[d] for d in days]
        ax.plot(HOURS, np.abs(np.array([_values(r, "b") for r in rows]) - actual).mean(axis=0),
                color=BASELINE, lw=1, ls=":", label="Baseline")
        with_official = [(r, a) for r, a in zip(rows, actual) if _values(r, "o") is not None]
        if with_official:
            off = np.array([_values(r, "o") for r, _ in with_official])
            act = np.array([a for _, a in with_official])
            ax.plot(HOURS, np.abs(off - act).mean(axis=0), color=OFFICIAL, lw=1.5, ls="--",
                    label=f"NESO ({len(with_official)} days)")
        ax.plot(HOURS, np.abs(np.array([_values(r) for r in rows]) - actual).mean(axis=0),
                color=MODEL, lw=2, label=f"My model ({len(days)} days)")
        ax.legend(loc="upper left", fontsize=9)
        ax.set_ylim(bottom=0)
    ax.set_ylabel("Average error (MW)")
    ax.set_title("Where in the day the forecasts go wrong")
    _hour_axis(ax)
    _save(fig, "error_by_time.png")


def weather_chart(history, weather):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    days = history.index.intersection(weather.index)
    if len(days):
        temp = weather.loc[days, "temp"]
        load = history.loc[days, PERIODS].mean(axis=1)
        weekend = days.dayofweek >= 5
        ax.scatter(temp[~weekend], load[~weekend], s=12, color=MODEL, alpha=0.6, label="Weekday")
        ax.scatter(temp[weekend], load[weekend], s=12, color=OFFICIAL, alpha=0.6, label="Weekend")
        ax.axvline(HEATING_BASE_C, color=ACTUAL, ls="--", lw=1)
        ax.text(HEATING_BASE_C, ax.get_ylim()[1], f" UK heating threshold: {HEATING_BASE_C} °C", va="top", fontsize=9)
        ax.legend(loc="lower left")
    ax.set_xlabel("Daily mean temperature (°C)")
    ax.set_ylabel("Average demand (MW)")
    ax.set_title(f"Avg Demand vs Mean Temp over ({len(days)} days)")
    ax.grid(alpha=0.3)
    _save(fig, "weather_vs_load.png")


def time_of_day_chart(history):
    fig, ax = plt.subplots(figsize=(10, 4))
    recent = history[history.index > history.index.max() - pd.Timedelta(days=365)]
    if len(recent):
        winter = recent.index.month.isin([9, 10, 11, 12, 1, 2])
        weekend = recent.index.dayofweek >= 5
        for is_winter, is_weekend, colour, style in [(True, False, MODEL, "-"), (True, True, MODEL, "--"),
                                                     (False, False, OFFICIAL, "-"), (False, True, OFFICIAL, "--")]:
            days = recent[(winter == is_winter) & (weekend == is_weekend)]
            if len(days):
                name = f"{'Autumn/Winter' if is_winter else 'Spring/Summer'} {'weekend' if is_weekend else 'weekday'}"
                ax.plot(HOURS, days[PERIODS].mean().to_numpy(), color=colour, ls=style, lw=1.5, label=f"{name}, {len(days)} days")
        ax.legend(loc="lower right", fontsize=9)
    ax.set_ylabel("Average demand (MW)")
    ax.set_title("Average demand through the day, last 12 months")
    _hour_axis(ax)
    _save(fig, "time_of_day.png")


def _day_error(values, day):
    return f"{_mw(values[day])} <span class=\"dim\">({day:%d %b})</span>"


def accuracy_rows(scores, today):
    recent = scores[scores.index > pd.Timestamp(today) - pd.Timedelta(days=ACCURACY_DAYS)]
    if "rmse_official" in recent and recent["rmse_official"].notna().any():
        recent = recent[recent["rmse_official"].notna()]
        names = [("My model", "model", "predicted"), ("NESO", "official", "official"), ("Baseline", "baseline", "baseline")]
    else:
        names = [("My model", "model", "predicted"), ("Baseline", "baseline", "baseline")]
    rows = ""
    for name, error, peak in names:
        values = recent[f"rmse_{error}"].dropna()
        if not len(values):
            continue
        # How far the forecast's highest half-hour was from the real one, on the same days
        peak_error = (recent[f"peak_{peak}"] - recent["peak_actual"]).abs().mean() if f"peak_{peak}" in recent else np.nan
        rows += (f"<tr><td>{name}</td><td>{_mw(values.mean())}</td><td>{_mw(peak_error)}</td>"
                 f"<td>{_day_error(values, values.idxmin())}</td>"
                 f"<td>{_day_error(values, values.idxmax())}</td><td>{len(values)}</td></tr>")
    return rows


def week_rows(scores):
    rows = ""
    for day, s in scores.sort_index(ascending=False).head(TABLE_DAYS).iterrows():
        rows += (f"<tr><td>{day:%a %d %b}</td><td>v{tidy_label(s['model_version'])}</td>"
                 f"<td>{_mw(s['rmse_model'])}</td><td>{_mw(s.get('rmse_official'))}</td><td>{_mw(s['rmse_baseline'])}</td>"
                 f"<td>{_mw(s['peak_predicted'])}</td><td>{_mw(s.get('peak_official'))}</td><td>{_mw(s['peak_actual'])}</td></tr>")
    return rows


def inputs_rows(forecasts, live_model):
    if not len(forecasts):
        return ""
    day = forecasts.index.max()
    row = forecasts.loc[day]
    try:
        bank_holiday = "yes" if day in fetch_bank_holidays() else "no"
    except (requests.RequestException, OSError, ValueError):
            bank_holiday = "unknown"
    school = "yes" if school_holiday_flags(pd.DatetimeIndex([day])).ravel()[0] else "no"
    temp = float(row["temp_forecast"])
    items = [("Day", f"{day:%A %d %B %Y}"), 
             ("Bank holiday", bank_holiday), 
             ("School holiday", school),
             ("Temperature", f"{temp:.1f} °C"), 
             ("Heating degrees", f"{max(HEATING_BASE_C - temp, 0):.1f}"),
             ("Solar", f"{float(row['solar_forecast']):.1f}")]
    if "filled" in row and not pd.isna(row["filled"]):
        items.append(("Segments not published", f"{row['filled']:.0f}"))
    return "".join(f"<tr><td>{k}</td><td>{escape(str(v))}</td></tr>" for k, v in items)
    

def freshness(forecasts, history, now):
    latest = forecasts.index.max() if len(forecasts) else None
    text = (f"Page updated {now:%d %b %Y %H:%M} UK time. "
            f"Trained and scored on demand data up to {history.index.max():%d %b %Y}. " if len(history) else "")
    if latest is not None and latest.date() < now.date():
        text += f"<b>No forecast for today yet: the latest is for {latest:%d %b}.</b>"
    return text


STYLE = """
body { font-family: system-ui, sans-serif; max-width: 980px; margin: 0 auto; padding: 16px; color: #1d1a20; background: #fff; line-height: 1.5; }
img { width: 100%; height: auto; margin: 8px 0 16px; } table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; margin-bottom: 24px; }
th, td { text-align: left; padding: 4px 8px; border-bottom: 1px solid #ddd; } .num td + td, .num th + th { text-align: right; }
.dim { color: #666; font-size: 14px; } .scroll { overflow-x: auto; } a { color: #8523DB; }
"""


def _page(title, body):
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>{STYLE}</style></head><body>
{body}
</body></html>
"""


def build_site():
    SITE.mkdir(exist_ok=True)
    scores, forecasts, history = _read_csv("scores.csv"), _read_csv("forecasts.csv"), _read_csv("history.csv")
    weather, models = _read_csv("weather.csv"), _read_models()
    now = datetime.now(UK)

    forecast_chart(forecasts, now)
    today = today_chart(forecasts, now)
    yesterday_chart(scores, forecasts, history)
    daily_error_chart(scores, models)
    error_by_time_chart(scores, forecasts, history)
    weather_chart(history, weather)
    time_of_day_chart(history)

    updated = freshness(forecasts, history, now)

    (SITE / "index.html").write_text(_page("UK Demand Forecast", f"""
<h1>UK day ahead electricity demand forecast</h1>
<p>Made each evening for the next day, and compared against NESO's official forecast and a simple tomorrow = today baseline</p>
<p class="dim">{updated} <a href="details.html">More detail →</a> </p>
<img src="forecast.png" alt="Latest forecast from my model and official forecast">
{'<img src="today.png" alt="Today so far: actual demand against each forecast">' if today else ''}
<h2>Average error: Last {ACCURACY_DAYS} days</h2>
<div class="scroll"><table class="num"><tr><th>Forecast</th><th>Average error (MW)</th><th>Peak error (MW)</th><th>Lowest error (MW)</th><th>Highest error (MW)</th><th>Days scored</th></tr>{accuracy_rows(scores, now.date())}</table></div>
<img src="yesterday.png" alt="Latest scored day: actual demand against each forecast">
<p><a href="details.html">More detail →</a></p>
"""))

    live_model = current_model(models)
    (SITE / "details.html").write_text(_page("Forecast Details", f"""
<p><a href="index.html">← Back to the forecast</a></p>
<h1>Forecast Stats</h1>
<h2>Last {TABLE_DAYS} days (MW)</h2>
<div class="scroll"><table class="num">
<tr><th>Day</th><th>Model</th><th>My error</th><th>NESO error</th><th>Baseline error</th><th>My peak</th><th>NESO peak</th><th>Actual peak</th></tr>
{week_rows(scores)}</table></div>
<img src="daily_error.png" alt="Daily error of my model, the official forecast and the baseline">
<img src="error_by_time.png" alt="Average error at each half-hour of the day">
<h2>Inputs for the latest forecast</h2>
<div class="scroll"><table>{inputs_rows(forecasts, live_model)}</table></div>
<h2>How demand behaves</h2>
<img src="weather_vs_load.png" alt="Daily mean temperature against average demand">
<img src="time_of_day.png" alt="Average demand through the day for Seasons, weekdays and weekends">
<p><a href="index.html">← Back to the forecast</a></p>
"""))
    print(f"Site written to {SITE}")

# Results website: a main page (index.html) and a details page (details.html), built from the files in live/

from datetime import datetime
from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
from plotly.offline import get_plotlyjs_version

from features import fetch_bank_holidays
from fetch_demand import fetch_day_so_far
from holidays import school_holiday_flags
from live import (
    PERIODS,
    SITE,
    UK,
    WEATHER,
    _read_csv,
    _read_models,
    current_model,
    label,
    tidy_label,
)
from weather import HEATING_BASE_C, daily_from_hourly

MODEL, OFFICIAL, ACTUAL = "#8523DB", "#E07B00", "#1d1a20"
TIMES = [f"{i // 2:02d}:{30 * (i % 2):02d}" for i in range(48)]    # slot 1 = 00:00, slot 48 = 23:30
ACCURACY_DAYS = 30
TABLE_DAYS = 7
REPO = "https://github.com/Onafuwadav/uk-electricity-demand-forecast"


def _values(row, prefix=""):
    columns = [f"{prefix}{p}" for p in PERIODS]
    if not all(c in row for c in columns) or pd.isna(row[columns[0]]):
        return None
    return row[columns].to_numpy(dtype=float)


def _line(y, name, colour, width=2, dash="solid", x=TIMES):
    return go.Scatter(x=x, y=y, name=name, mode="lines", line={"color": colour, "width": width, "dash": dash},
                      hovertemplate="%{y:,.0f} MW")


# Interactive chart as an HTML block: hover shows every line's value, drag to zoom, double-click to reset
def _chart(traces, title, y_title="Demand (MW)", x_title="Time (UK)", height=380, shapes=None, hover="x unified", labels=None):
    fig = go.Figure(traces)
    fig.update_layout(title={"text": title, "font": {"size": 16}}, height=height, template="plotly_white",
                      margin={"l": 60, "r": 20, "t": 50, "b": 50}, hovermode=hover,
                      legend={"orientation": "h", "y": -0.2}, yaxis={"title": y_title, "tickformat": ",.0f"},
                      xaxis={"title": x_title}, shapes=shapes or [], annotations=labels or [])
    if x_title == "Time (UK)":
        fig.update_xaxes(tickvals=TIMES[::6])
    return fig.to_html(full_html=False, include_plotlyjs=False, config={"displaylogo": False, "responsive": True})


# Label just inside the top of the chart, to the right of a dashed line
def _line_label(x, text, colour):
    return {"x": x, "y": 1, "xref": "x", "yref": "paper", "text": text, "showarrow": False, "xanchor": "left",
            "yanchor": "top", "xshift": 3, "font": {"size": 11, "color": colour}}


def _mw(value):
    return "–" if pd.isna(value) else f"{value:,.0f}"


def _pct(value):
    return "–" if pd.isna(value) else f"{value:.2f}%"


def _actual_so_far(day):
    try:
        return fetch_day_so_far(day.date())
    except (requests.RequestException, OSError, ValueError, KeyError) as error:
        print(f"No demand so far for {day:%Y-%m-%d}: {error}")
        return None


def _error_so_far(actual, predicted):
    if actual is None or predicted is None or np.isnan(actual).all():
        return ""
    known = ~np.isnan(actual)
    return f", {np.sqrt(np.mean((actual[known] - predicted[known]) ** 2)):,.0f} MW off so far"


# Shaded 80% range around my forecast (forecasts made before it existed have none)
def _range(row):
    low, high = _values(row, "l"), _values(row, "u")
    if low is None or high is None:
        return []
    edge = {"color": "rgba(133, 35, 219, 0)"}
    return [go.Scatter(x=TIMES, y=high, line=edge, showlegend=False, hoverinfo="skip"),
            go.Scatter(x=TIMES, y=low, line=edge, fill="tonexty", fillcolor="rgba(133, 35, 219, 0.15)",
                       name="My 80% range", hoverinfo="skip")]


def range_note(scores, today):
    recent = scores[scores.index > pd.Timestamp(today) - pd.Timedelta(days=ACCURACY_DAYS)]
    if "in_range" not in recent or recent["in_range"].isna().all():
        return ""
    held = recent["in_range"].dropna()
    return (f'<p class="dim">My 80% range held {held.mean() * 100:.0f}% of half-hours over the last {len(held)} '
            f'scored days (80% means it is the right width).</p>')


def _day_chart(row, day, so_far=False):
    actual = _actual_so_far(day) if so_far else None
    model, official = _values(row), _values(row, "o")
    traces = _range(row)
    if actual is not None:
        traces.append(_line(actual, "Actual so far", ACTUAL, 2.5))
    traces.append(_line(model, f"My model{_error_so_far(actual, model)}", MODEL, 2))
    if official is not None:
        traces.append(_line(official, f"NESO{_error_so_far(actual, official)}", OFFICIAL, 1.5, "dash"))
    title = f"Forecasts vs actual so far: {day:%A %d %B %Y}" if so_far else f"Forecast for {day:%A %d %B %Y}"
    return _chart(traces, title)


def forecast_chart(forecasts, now):
    if not len(forecasts):
        return ""
    day = forecasts.index.max()
    return _day_chart(forecasts.loc[day], day, so_far=day.date() == now.date())


def today_chart(forecasts, now):
    day = pd.Timestamp(now.date())
    if day not in forecasts.index or forecasts.index.max() == day:
        return ""
    return _day_chart(forecasts.loc[day], day, so_far=True)


def yesterday_chart(scores, forecasts, history):
    if not len(scores):
        return ""
    day = scores.index.max()
    row, s = forecasts.loc[day], scores.loc[day]
    traces = [*_range(row), _line(history.loc[day, PERIODS].to_numpy(dtype=float), "Actual", ACTUAL, 2.5),
              _line(_values(row), f"My model, {_mw(s['rmse_model'])} MW off", MODEL, 1.5)]
    if (official := _values(row, "o")) is not None:
        traces.append(_line(official, f"NESO, {_mw(s.get('rmse_official'))} MW off", OFFICIAL, 1.5, "dash"))
    return _chart(traces, f"{day:%A %d %B %Y}: forecasts vs actual")


def daily_error_chart(scores, models):
    if not len(scores):
        return ""
    traces = []
    if "rmse_official" in scores and scores["rmse_official"].notna().any():
        traces.append(_line(scores["rmse_official"], "NESO", OFFICIAL, 1.5, "dash", x=scores.index))
    traces.append(_line(scores["rmse_model"], "My model", MODEL, 2, x=scores.index))
    for t in traces:
        t.mode = "lines+markers"
    # Dashed line where each new model version went live
    shown = [m for m in models if m["accepted"] and pd.Timestamp(m["created"]) >= scores.index.min()]
    shapes = [{"type": "line", "x0": m["created"], "x1": m["created"], "yref": "paper", "y0": 0, "y1": 1,
               "line": {"color": MODEL, "dash": "dash", "width": 1}} for m in shown]
    labels = [_line_label(m["created"], f"v{label(m)}", MODEL) for m in shown]
    html = _chart(traces, "Daily error of each forecast", "Daily error, RMSE (MW)", "Day", shapes=shapes, labels=labels)
    return html + '<p class="dim">Dashed lines: a new model version went live.</p>'


def error_by_time_chart(scores, forecasts, history):
    days = [d for d in scores.index if d in forecasts.index and d in history.index]
    if not days:
        return ""
    actual = history.loc[days, PERIODS].to_numpy(dtype=float)
    rows = [forecasts.loc[d] for d in days]
    traces = []
    with_official = [(r, a) for r, a in zip(rows, actual) if _values(r, "o") is not None]
    if with_official:
        off = np.array([_values(r, "o") for r, _ in with_official])
        act = np.array([a for _, a in with_official])
        traces.append(_line(np.abs(off - act).mean(axis=0), f"NESO ({len(with_official)} days)", OFFICIAL, 1.5, "dash"))
    traces.append(_line(np.abs(np.array([_values(r) for r in rows]) - actual).mean(axis=0),
                        f"My model ({len(days)} days)", MODEL, 2))
    return _chart(traces, "Where in the day the forecasts go wrong", "Average error (MW)")


def weather_chart(history, weather):
    days = history.index.intersection(weather.index)
    if not len(days):
        return ""
    temp, load = weather.loc[days, "temp"], history.loc[days, PERIODS].mean(axis=1)
    weekend = days.dayofweek >= 5
    traces = [go.Scatter(x=temp[mask], y=load[mask], mode="markers", name=name,
                         marker={"color": colour, "size": 6, "opacity": 0.6}, text=days[mask].strftime("%d %b %Y"),
                         hovertemplate="%{text}: %{x:.1f} °C, %{y:,.0f} MW<extra></extra>")
              for mask, name, colour in [(~weekend, "Weekday", MODEL), (weekend, "Weekend", OFFICIAL)]]
    shapes = [{"type": "line", "x0": HEATING_BASE_C, "x1": HEATING_BASE_C, "yref": "paper", "y0": 0, "y1": 1,
               "line": {"color": ACTUAL, "dash": "dash", "width": 1}}]
    labels = [_line_label(HEATING_BASE_C, f"{HEATING_BASE_C} °C heating threshold", ACTUAL)]
    return _chart(traces, f"Average demand against mean temperature ({len(days)} days)", "Average demand (MW)",
                  "Daily mean temperature, forecast the day before (°C)", 420, shapes, hover="closest", labels=labels)


def time_of_day_chart(history):
    recent = history[history.index > history.index.max() - pd.Timedelta(days=365)]
    if not len(recent):
        return ""
    winter = recent.index.month.isin([9, 10, 11, 12, 1, 2])
    weekend = recent.index.dayofweek >= 5
    traces = []
    for is_winter, is_weekend, colour, style in [(True, False, MODEL, "solid"), (True, True, MODEL, "dash"),
                                                 (False, False, OFFICIAL, "solid"), (False, True, OFFICIAL, "dash")]:
        days = recent[(winter == is_winter) & (weekend == is_weekend)]
        if len(days):
            name = f"{'Autumn/Winter' if is_winter else 'Spring/Summer'} {'weekend' if is_weekend else 'weekday'}, {len(days)} days"
            traces.append(_line(days[PERIODS].mean().to_numpy(), name, colour, 1.5, style))
    return _chart(traces, "Average demand through the day, last 12 months", "Average demand (MW)")


def _day_error(values, day):
    return f"{_mw(values[day])} <span class=\"dim\">({day:%d %b})</span>"


def accuracy_rows(scores, today):
    recent = scores[scores.index > pd.Timestamp(today) - pd.Timedelta(days=ACCURACY_DAYS)]
    if "rmse_official" in recent and recent["rmse_official"].notna().any():
        recent = recent[recent["rmse_official"].notna()]
        names = [("My model", "model", "predicted"), ("NESO", "official", "official")]
    else:
        names = [("My model", "model", "predicted")]
    rows = ""
    for name, error, peak in names:
        values = recent[f"rmse_{error}"].dropna()
        if not len(values):
            continue
        # How far the forecast's highest half-hour was from the real one, on the same days
        peak_error = (recent[f"peak_{peak}"] - recent["peak_actual"]).abs().mean() if f"peak_{peak}" in recent else np.nan
        mape = recent[f"mape_{error}"].mean() if f"mape_{error}" in recent else np.nan
        rows += (f"<tr><td>{name}</td><td>{_mw(values.mean())}</td><td>{_pct(mape)}</td><td>{_mw(peak_error)}</td>"
                 f"<td>{_day_error(values, values.idxmin())}</td>"
                 f"<td>{_day_error(values, values.idxmax())}</td><td>{len(values)}</td></tr>")
    return rows


def week_rows(scores):
    rows = ""
    for day, s in scores.sort_index(ascending=False).head(TABLE_DAYS).iterrows():
        rows += (f"<tr><td>{day:%a %d %b}</td><td>v{tidy_label(s['model_version'])}</td>"
                 f"<td>{_mw(s['rmse_model'])}</td><td>{_mw(s.get('rmse_official'))}</td>"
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
             ("Solar", f"{float(row['solar_forecast']):.1f} MJ/m²")]
    if "wind_forecast" in row and not pd.isna(row["wind_forecast"]):
        items.append(("Wind at 100 m", f"{float(row['wind_forecast']):.0f} km/h"))
    if "embedded_wind" in row and not pd.isna(row["embedded_wind"]):
        items += [("Embedded wind (NESO forecast, average)", f"{float(row['embedded_wind']):,.0f} MW"),
                  ("Embedded solar (NESO forecast, peak)", f"{float(row['embedded_solar']):,.0f} MW")]
    return "".join(f"<tr><td>{k}</td><td>{escape(str(v))}</td></tr>" for k, v in items)
    

def freshness(forecasts, history, now):
    latest = forecasts.index.max() if len(forecasts) else None
    text = (f"Last updated {now:%d %b %Y %H:%M} and "
            f"trained on data up to {history.index.max():%d %b %Y} " if len(history) else "")
    if latest is not None and latest.date() < now.date():
        text += f"<b>No forecast for today yet: the latest is for {latest:%d %b}.</b>"
    return text


STYLE = """
body { font-family: system-ui, sans-serif; max-width: 980px; margin: 0 auto; padding: 16px; color: #1d1a20; background: #fff; line-height: 1.5; }
img { width: 100%; height: auto; margin: 8px 0 16px; } table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; margin-bottom: 24px; }
th, td { text-align: left; padding: 4px 8px; border-bottom: 1px solid #ddd; } .num td + td, .num th + th { text-align: right; }
.dim { color: #666; font-size: 14px; } .scroll { overflow-x: auto; } a { color: #8523DB; }
header { display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 8px; }
footer { margin-top: 32px; padding-top: 12px; border-top: 1px solid #ddd; color: #666; font-size: 14px; }
"""

FOOTER = f"""<footer>
<p><a href="{REPO}">Source code on GitHub</a></p>
<p>Data: demand outturn and NESO day-ahead forecasts from the Elexon BMRS API
(<a href="https://www.elexon.co.uk/bsc/data/balancing-mechanism-reporting-agent/copyright-licence-bmrs-data/">BMRS data licence</a>) ·
Weather by <a href="https://open-meteo.com/">Open-Meteo.com</a> (CC BY 4.0) ·
Bank holidays from <a href="https://www.gov.uk/bank-holidays">GOV.UK</a> (Open Government Licence) ·
Embedded wind and solar forecasts from the <a href="https://www.neso.energy/data-portal/embedded-wind-and-solar-forecasts">NESO Data Portal</a>
(<a href="https://www.neso.energy/data-portal/neso-open-licence">NESO Open Data Licence</a>)</p>
</footer>"""


def _page(title, body):
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>{STYLE}</style>
<script src="https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js" charset="utf-8"></script></head><body>
{body}
{FOOTER}
</body></html>
"""


def build_site():
    SITE.mkdir(exist_ok=True)
    scores, forecasts, history = _read_csv("scores.csv"), _read_csv("forecasts.csv"), _read_csv("history.csv")
    hourly, models = _read_csv(WEATHER), _read_models()
    weather = daily_from_hourly(hourly) if len(hourly) else pd.DataFrame(columns=["temp", "solar", "wind"])
    now = datetime.now(UK)

    updated = freshness(forecasts, history, now)
    live_model = current_model(models)

    (SITE / "index.html").write_text(_page("UK Demand Forecast", f"""
<header><h1>UK day-ahead electricity demand forecast</h1><a href="details.html">More detail →</a></header>
<p>Made at noon the day before, against NESO's forecast published by the same time. {updated}</p>
{forecast_chart(forecasts, now)}
{today_chart(forecasts, now)}
{yesterday_chart(scores, forecasts, history)}
<h2>Average error: last {ACCURACY_DAYS} days</h2>
<div class="scroll"><table class="num"><tr><th>Forecast</th><th>RMSE (MW)</th><th>MAPE</th><th>Peak error (MW)</th><th>Lowest RMSE (MW)</th><th>Highest RMSE (MW)</th><th>Days scored</th></tr>{accuracy_rows(scores, now.date())}</table></div>
<p class="dim">RMSE: typical size of the half-hourly error. MAPE: average error as a percentage of demand.</p>
{range_note(scores, now.date())}
"""))

    (SITE / "details.html").write_text(_page("Forecast Details", f"""
<header><h1>Forecast details</h1><a href="index.html">← Back to the forecast</a></header>
<h2>Last {TABLE_DAYS} days (MW)</h2>
<div class="scroll"><table class="num">
<tr><th>Day</th><th>Model</th><th>My error</th><th>NESO error</th><th>My peak</th><th>NESO peak</th><th>Actual peak</th></tr>
{week_rows(scores)}</table></div>
{daily_error_chart(scores, models)}
{error_by_time_chart(scores, forecasts, history)}
<h2>Inputs for the latest forecast</h2>
<div class="scroll"><table>{inputs_rows(forecasts, live_model)}</table></div>
<h2>How demand behaves</h2>
{weather_chart(history, weather)}
{time_of_day_chart(history)}
"""))
    print(f"Site written to {SITE}")

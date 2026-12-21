# Weather from Open-Meteo for 12 GB regions.
# Live model: hourly forecasts. History = the forecast made the day before (Previous Runs API), so the model
# learns from the same kind of weather it gets live. Daily recorded weather (archive) is kept for the experiments.

import json
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
PREVIOUS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
PREVIOUS = "_previous_day1"        # forecast made 24 hours before each hour
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

DAILY = "temperature_2m_mean,shortwave_radiation_sum"
HOURLY = "temperature_2m,shortwave_radiation,wind_speed_100m"
HOURS = range(24)

# Weighted average of 12 major cities
REGIONS = {
    "London": (51.51, -0.13, 8.80),        # London
    "Southampton": (50.91, -1.40, 9.28),   # South East
    "Cambridge": (52.21, 0.12, 6.33),      # East of England
    "Bristol": (51.45, -2.59, 5.70),       # South West
    "Birmingham": (52.48, -1.90, 5.95),    # West Midlands
    "Nottingham": (52.95, -1.15, 4.88),    # East Midlands
    "Manchester": (53.48, -2.24, 7.42),    # North West
    "Leeds": (53.80, -1.55, 5.48),         # Yorkshire and the Humber
    "Newcastle": (54.97, -1.61, 2.65),     # North East
    "Cardiff": (51.48, -3.18, 3.11),       # Wales
    "Glasgow": (55.86, -4.25, 2.72),       # Scotland (half)
    "Edinburgh": (55.95, -3.19, 2.72),     # Scotland (half)
}

HEATING_BASE_C = 15.5  # If below this temp heating demand grows roughly linearly


def combine(frames, weights=None):
    weights = np.ones(len(frames)) if weights is None else np.asarray(weights, dtype=float)
    stacked = np.stack([f[["temp", "solar"]].to_numpy() for f in frames])
    mean = np.tensordot(weights / weights.sum(), stacked, axes=1)
    out = pd.DataFrame(mean, columns=["temp", "solar"], index=frames[0].index)
    out.index.name = "date"
    return out


def _request(url, params):
    coords = [(lat, lon) for lat, lon, _ in REGIONS.values()]
    weights = [pop for _, _, pop in REGIONS.values()]

    params = dict(params,
                  latitude=",".join(str(lat) for lat, _ in coords),
                  longitude=",".join(str(lon) for _, lon in coords),
                  daily=DAILY, timezone="Europe/London")
    
    for attempt in range(4):
        try:
            response = requests.get(url, params=params, timeout=60)
            response.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(5 * 2 ** attempt)

    places = response.json()
    frames = []
    for place in places:
        d = place["daily"]
        frames.append(pd.DataFrame({"temp": d["temperature_2m_mean"], "solar": d["shortwave_radiation_sum"]},
                                   index=pd.to_datetime(d["time"])))

    return combine(frames, weights)


# Hourly temperature and solar (weighted by population) and wind at 100 m (plain mean, since small wind farms
# aren't where people live), one row per day with 24 columns of each
def _request_hourly(url, params, suffix=""):
    variables = ",".join(f"{v}{suffix}" for v in HOURLY.split(","))
    params = dict(params,
                  latitude=",".join(str(lat) for lat, _, _ in REGIONS.values()),
                  longitude=",".join(str(lon) for _, lon, _ in REGIONS.values()),
                  hourly=variables, timezone="Europe/London")
    for attempt in range(4):
        try:
            response = requests.get(url, params=params, timeout=120)
            response.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(30 * 2 ** attempt)        # a 429 means wait for the next minute

    return parse_hourly(response.json(), suffix)


# One row per day: 24 columns each of temp_h*, solar_h*, wind_h*. `suffix` reads Previous Runs files
# ("_previous_day1": the forecast made a day before each hour)
def parse_hourly(places, suffix=""):
    weights = np.array([pop for _, _, pop in REGIONS.values()], dtype=float)
    times = pd.to_datetime(places[0]["hourly"]["time"])
    values = {name: np.stack([p["hourly"][f"{var}{suffix}"] for p in places]).astype(float)
              for name, var in [("temp", "temperature_2m"), ("solar", "shortwave_radiation"), ("wind", "wind_speed_100m")]}
    hourly = pd.DataFrame({"temp": weights @ values["temp"] / weights.sum(),
                           "solar": weights @ values["solar"] / weights.sum(),
                           "wind": values["wind"].mean(axis=0)}, index=times)
    hourly = hourly[~hourly.index.duplicated()]          # the repeated hour when the clocks go back
    hourly["date"], hourly["hour"] = hourly.index.normalize(), hourly.index.hour
    table = hourly.pivot_table(index="date", columns="hour", values=["temp", "solar", "wind"])
    table = table.reindex(columns=pd.MultiIndex.from_product([["temp", "solar", "wind"], HOURS]))
    table = table.interpolate(axis=1, limit=1, limit_area="inside")    # the missing hour when the clocks go forward
    table.columns = [f"{name}_h{hour}" for name, hour in table.columns]
    return table.dropna()


# Hourly weather saved as raw Open-Meteo files in data/weather_raw/ (archive_*.json or previous_day1_*.json)
def load_hourly_raw(source="archive"):
    files = sorted((DATA_DIR / "weather_raw").glob(f"{source}_*.json"))
    if not files:
        raise FileNotFoundError(f"No {source} files in {DATA_DIR / 'weather_raw'}")
    suffix = "" if source == "archive" else f"_{source}"
    table = pd.concat([parse_hourly(json.loads(f.read_text()), suffix) for f in files])
    return table[~table.index.duplicated()].sort_index()


# Daily temp (mean, °C), solar (MJ/m², like the daily API) and wind (mean, km/h) from the hourly table
def daily_from_hourly(hourly):
    def cols(name):
        return hourly[[f"{name}_h{h}" for h in HOURS]]
    return pd.DataFrame({"temp": cols("temp").mean(axis=1), "solar": cols("solar").sum(axis=1) * 0.0036,
                         "wind": cols("wind").mean(axis=1)}, index=hourly.index)


def fetch_hourly_history(start_date, end_date, use_cache=True):
    start_date, end_date = date.fromisoformat(str(start_date)), date.fromisoformat(str(end_date))
    cache_file = DATA_DIR / f"hourly_regions_{start_date}_{end_date}.json"
    if use_cache and cache_file.exists():
        df = pd.read_json(cache_file)
        df.index = pd.to_datetime(df.index)
        df.index.name = "date"
        return df
    chunks, first = [], start_date
    while first <= end_date:                    # in 6-month pieces, to stay inside Open-Meteo's per-minute limit
        last = min(first + timedelta(days=182), end_date)
        chunks.append(_request_hourly(ARCHIVE_URL, {"start_date": str(first), "end_date": str(last)}))
        first = last + timedelta(days=1)
    df = pd.concat(chunks)
    DATA_DIR.mkdir(exist_ok=True)
    cache_file.write_text(df.to_json())
    return df


def fetch_hourly_recent(past_days=7, forecast_days=2):
    return _request_hourly(FORECAST_URL, {"past_days": past_days, "forecast_days": forecast_days})


# Hourly forecasts as they were made the day before, in 3-month pieces (Open-Meteo has them from March 2024)
def fetch_forecast_history(start_date, end_date):
    start_date, end_date = date.fromisoformat(str(start_date)), date.fromisoformat(str(end_date))
    chunks, first = [], start_date
    while first <= end_date:
        last = min(first + timedelta(days=91), end_date)
        chunks.append(_request_hourly(PREVIOUS_URL, {"start_date": str(first), "end_date": str(last)}, PREVIOUS))
        first = last + timedelta(days=1)
    table = pd.concat(chunks)
    table.index.name = "date"
    return table[~table.index.duplicated(keep="last")]


def fetch_weather_history(start_date, end_date, use_cache=True):
    start_date, end_date = date.fromisoformat(str(start_date)), date.fromisoformat(str(end_date))
    cache_file = DATA_DIR / f"weather_regions_{start_date}_{end_date}.json"

    if use_cache and cache_file.exists():
        df = pd.read_json(cache_file)
        df.index = pd.to_datetime(df.index)
        df.index.name = "date"
        return df
    
    df = _request(ARCHIVE_URL, {"start_date": str(start_date), "end_date": str(end_date)})
    DATA_DIR.mkdir(exist_ok=True)
    cache_file.write_text(df.to_json())

    return df


def fetch_weather_recent(past_days=7, forecast_days=2):
    return _request(FORECAST_URL, {"past_days": past_days, "forecast_days": forecast_days})


# Daily mean temp, heating degrees and daily solar; with an hourly table, also all 24 hours of
# temperature, solar and wind (each half-hour's forecast can then use the weather at that time)
def weather_features(target_dates, weather):
    w = weather.reindex(pd.DatetimeIndex(target_dates).normalize())

    if w.isna().any().any():
        missing = w.index[w.isna().any(axis=1)]
        raise ValueError(f"No weather for {len(missing)} day(s), first {missing[0]:%Y-%m-%d}")

    hourly = "temp_h0" in w
    daily = daily_from_hourly(w) if hourly else w
    temp = daily["temp"].to_numpy()
    parts = [temp, np.clip(HEATING_BASE_C - temp, 0, None), daily["solar"].to_numpy()]
    if hourly:
        parts += [w[[f"{name}_h{h}" for h in HOURS]].to_numpy() for name in ("temp", "solar", "wind")]
    return np.column_stack(parts)

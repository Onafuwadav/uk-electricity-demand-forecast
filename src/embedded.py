# NESO's forecast of embedded wind and solar output (MW, half-hourly) from the NESO Data Portal.
# Embedded generators (rooftop solar, small wind farms) aren't metered by the grid, so they lower national demand.
# The model predicts demand + embedded output, then takes NESO's embedded forecast away again.

import io
import time

import pandas as pd
import requests

PACKAGE_URL = "https://api.neso.energy/api/3/action/package_show?id=embedded-wind-and-solar-forecasts"
CURRENT = "Embedded Solar and Wind Forecast"
WIND = [f"w{i}" for i in range(1, 49)]
SOLAR = [f"s{i}" for i in range(1, 49)]


def _get(url, retries=3):
    for attempt in range(retries):
        try:
            response = requests.get(url, timeout=120)
            response.raise_for_status()
            return response
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)


def _resource_url(name):
    resources = _get(PACKAGE_URL).json()["result"]["resources"]
    return next(r["url"] for r in resources if r["name"] == name)


# One row per day: w1-w48 embedded wind and s1-s48 embedded solar, by settlement period
def day_table(df):
    df = df.assign(date=pd.to_datetime(df["SETTLEMENT_DATE"].str[:10]))
    df = df.drop_duplicates(["date", "SETTLEMENT_PERIOD"], keep="last")
    parts = []
    for column, names in [("EMBEDDED_WIND_FORECAST", WIND), ("EMBEDDED_SOLAR_FORECAST", SOLAR)]:
        part = df.pivot_table(index="date", columns="SETTLEMENT_PERIOD", values=column)
        # Clock-change days have 46 or 50 periods: keep 48, filling any gap from its neighbours
        part = part.reindex(columns=range(1, 49)).ffill(axis=1).bfill(axis=1)
        part.columns = names
        parts.append(part)
    return pd.concat(parts, axis=1)


# The latest forecast, covering today and the next 13 days
def fetch_current():
    return day_table(pd.read_csv(io.StringIO(_get(_resource_url(CURRENT)).text)))


# Rebuild the history from NESO's yearly archives: for each day, the newest forecast made before noon UK the day before
def fetch_archive(years, chunk=2_000_000):
    kept = []
    for year in years:
        url = _resource_url(f"Embedded Solar and Wind Forecast Archive {year}")
        print(f"Reading embedded forecast archive {year} (large file)")
        with requests.get(url, stream=True, timeout=600) as response:
            response.raise_for_status()
            response.raw.decode_content = True
            for c in pd.read_csv(response.raw, chunksize=chunk):
                day = pd.to_datetime(c["SETTLEMENT_DATE"].str[:10])
                made = pd.to_datetime(c["Forecast_Datetime"].str[:19])
                cutoff = (day - pd.Timedelta(hours=12)).dt.tz_localize("Europe/London").dt.tz_convert("UTC").dt.tz_localize(None)
                keep = (made <= cutoff) & (made > cutoff - pd.Timedelta(hours=8))
                kept.append(c[keep].assign(made=made[keep], day=day[keep]))
    df = pd.concat(kept)
    df = df[df["made"] == df.groupby("day")["made"].transform("max")]
    return day_table(df)


def total(table, days):
    return table.loc[days, WIND].to_numpy() + table.loc[days, SOLAR].to_numpy()


def summary(table, day):
    return {"embedded_wind": float(table.loc[day, WIND].mean()), "embedded_solar": float(table.loc[day, SOLAR].max())}

# Solar generation and onshore wind (half-hourly MW) from the Elexon BMRS API (AGWS).
# Nearly all GB solar is on rooftops and small farms that the grid doesn't see, so it lowers national demand.

import json
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from fetch_demand import MAX_MISSING, PERIODS, clock_slots

API_URL = "https://data.elexon.co.uk/bmrs/api/v1/generation/actual/per-type/wind-and-solar"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MAX_DAYS = 6          # the API allows 7 days, and _get asks for one extra


def _get(start, end, retries=3):
    # "to" is read as midnight at the start of that day, so ask up to the next day to get all of `end`
    params = {"from": str(start), "to": str(end + timedelta(days=1)), "format": "json"}
    for attempt in range(retries):
        try:
            response = requests.get(API_URL, params=params, timeout=60)
            response.raise_for_status()
            return response.json()["data"]
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)


# One row per day, 48 clock-time columns, for "Solar" or "Wind Onshore"
def table(records, kind):
    df = pd.DataFrame([r for r in records if r["psrType"] == kind])
    if not len(df):
        return pd.DataFrame(columns=PERIODS)
    df = df.drop_duplicates(subset=["settlementDate", "settlementPeriod"], keep="last")
    df["settlementDate"] = pd.to_datetime(df["settlementDate"])
    df["slot"] = clock_slots(df)
    out = df.pivot_table(index="settlementDate", columns="slot", values="quantity", aggfunc="mean")
    out = out.reindex(columns=range(1, 49)).sort_index()
    out = out[out.isna().sum(axis=1) <= MAX_MISSING].interpolate(axis=1, limit_direction="both")
    out.columns = PERIODS
    out.index.name = "date"
    return out


def fetch_embedded(start_date, end_date, kind="Solar", use_cache=True):
    start_date, end_date = date.fromisoformat(str(start_date)), date.fromisoformat(str(end_date))
    records, chunk = [], start_date
    while chunk <= end_date:
        chunk_end = min(chunk + timedelta(days=MAX_DAYS - 1), end_date)
        cache_file = DATA_DIR / f"agws_{chunk}_{chunk_end}.json"
        if use_cache and cache_file.exists():
            part = json.loads(cache_file.read_text())
        else:
            part = _get(chunk, chunk_end)
            if chunk_end < datetime.now(ZoneInfo("Europe/London")).date() - timedelta(days=3):      # only cache finished days
                DATA_DIR.mkdir(exist_ok=True)
                cache_file.write_text(json.dumps(part))
        records.extend(part)
        chunk = chunk_end + timedelta(days=1)
    return table(records, kind)

# National demand outturn (published within the hour) from the Elexon BMRS API half-hourly in MW

import time
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests

API_URL = "https://data.elexon.co.uk/bmrs/api/v1/demand/outturn"
MAX_DAYS = 28
MAX_MISSING = 8
PERIODS = [f"p{i}" for i in range(1, 49)]
UK_TZONE = "Europe/London"


def _get(start, end, retries=3):
    params = {"settlementDateFrom": str(start), "settlementDateTo": str(end), "format": "json"}

    for attempt in range(retries):
        try:
            response = requests.get(API_URL, params=params, timeout=60)
            response.raise_for_status()
            return response.json()["data"]
        
        except requests.RequestException:

            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)



# Map record -> UK clock time slot, so clock change days line up normally
def clock_slots(df):
    if "startTime" not in df:
        return df["settlementPeriod"]
    
    local = pd.to_datetime(df["startTime"], utc=True).dt.tz_convert(UK_TZONE)
    return local.dt.hour * 2 + local.dt.minute // 30 + 1


def slot_table(records):
    if not records:
        return pd.DataFrame(columns=PERIODS)

    df = pd.DataFrame(records).drop_duplicates(subset=["settlementDate", "settlementPeriod"], keep="last")
    df["settlementDate"] = pd.to_datetime(df["settlementDate"])
    df["slot"] = clock_slots(df)

    table = df.pivot_table(index="settlementDate", columns="slot", values="initialDemandOutturn", aggfunc="mean")
    table = table.reindex(columns=range(1, 49)).sort_index()

    table.columns = PERIODS
    table.index.name = "date"

    return table


def clean(records):
    table = slot_table(records)
    return table[table.isna().sum(axis=1) <= MAX_MISSING].interpolate(axis=1, limit_direction="both")


def fetch_demand(start_date, end_date):
    start_date, end_date = date.fromisoformat(str(start_date)), date.fromisoformat(str(end_date))
    records, chunk = [], start_date

    while chunk <= end_date:
        chunk_end = min(chunk + timedelta(days=MAX_DAYS - 1), end_date)
        records.extend(_get(chunk, chunk_end))
        chunk = chunk_end + timedelta(days=1)

    return clean(records)

def fetch_day_so_far(day):
    day = date.fromisoformat(str(day))
    table = slot_table(_get(day, day))
    if pd.Timestamp(day) not in table.index:
        return np.full(48, np.nan)
    return table.loc[pd.Timestamp(day), PERIODS].to_numpy(dtype=float)

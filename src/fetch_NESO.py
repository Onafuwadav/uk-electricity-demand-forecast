# NESO forecast from Elexon take version published before a cut-off (22:00 UK time day before) for a fair comparison with my forecast

import json
import time
from datetime import date, datetime, timedelta
from datetime import time as clock
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from fetch_demand import MAX_MISSING, PERIODS, clock_slots

# NDF on its own: since 17 Dec 2026 NDF and TSDF publish at different minutes, so the combined
# /forecast/demand/day-ahead/history endpoint returns nationalDemand as null
API_URL = "https://data.elexon.co.uk/bmrs/api/v1/datasets/NDF"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
UK = ZoneInfo("Europe/London")
WINDOW = timedelta(hours=6)


def _get(publish_time, retries=3):
    params = {"publishDateTimeFrom": (publish_time - WINDOW).strftime("%Y-%m-%dT%H:%MZ"),
              "publishDateTimeTo": publish_time.strftime("%Y-%m-%dT%H:%MZ"), "format": "json"}
    for attempt in range(retries):
        try:
            response = requests.get(API_URL, params=params, timeout=60)
            response.raise_for_status()
            return [{**r, "nationalDemand": r["demand"]} for r in response.json()["data"]]
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)


def official_day(records, day):
    rows = [r for r in records if r["settlementDate"] == str(day) and r.get("nationalDemand") is not None]
    if not rows:
        return None
    # Newest version published before the cut-off
    newest = max(r.get("publishTime", "") for r in rows)
    df = pd.DataFrame([r for r in rows if r.get("publishTime", "") == newest])
    df["slot"] = clock_slots(df)
    values = df.groupby("slot")["nationalDemand"].mean().reindex(range(1, 49))
    if values.isna().sum() > MAX_MISSING:
        return None
    return values.interpolate(limit_direction="both").to_numpy()


def fetch_official(day, made_before=clock(22, 0), use_cache=True):
    day = date.fromisoformat(str(day))
    cutoff = datetime.combine(day - timedelta(days=1), made_before, tzinfo=UK).astimezone(ZoneInfo("UTC"))
    cache_file = DATA_DIR / f"ndf_{day}_{made_before:%H%M}.json"

    if use_cache and cache_file.exists():
        records = json.loads(cache_file.read_text())
    else:
        records = _get(cutoff)
        DATA_DIR.mkdir(exist_ok=True)
        cache_file.write_text(json.dumps(records))
    return official_day(records, day)


def fetch_official_latest(day):
    return official_day(_get(datetime.now(ZoneInfo("UTC"))), date.fromisoformat(str(day)))


def fetch_official_range(days, made_before=clock(22, 0)):
    rows = {}
    for d in days:
        values = fetch_official(pd.Timestamp(d).date(), made_before)
        if values is not None:
            rows[pd.Timestamp(d)] = values
    table = pd.DataFrame.from_dict(rows, orient="index", columns=PERIODS)
    table.index.name = "date"
    return table

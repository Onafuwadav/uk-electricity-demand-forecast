import pandas as pd

from fetch_NESO import official_day


# NESO forecast picks right day and puts values in clock slots
def test_official():
    start = pd.Timestamp("2026-12-01T00:00Z")
    rows = [{"settlementDate": "2026-12-01", "settlementPeriod": p,
             "startTime": (start + pd.Timedelta(minutes=30 * (p - 1))).strftime("%Y-%m-%dT%H:%M:%SZ"),
             "nationalDemand": 1000.0 * p} for p in range(1, 49)]
    rows.append({"settlementDate": "2026-12-02", "settlementPeriod": 1, "startTime": "2026-12-02T00:00:00Z",
                 "nationalDemand": -1.0})
    values = official_day(rows, "2026-12-01")
    assert len(values) == 48 and values[0] == 1000 and values[-1] == 48000


# No official forecast for the day gives None
def test_official_missing():
    assert official_day([], "2026-12-01") is None


# Only the newest version published before the cut-off is used
def test_official_newest():
    start = pd.Timestamp("2026-12-01T00:00Z")
    rows = [{"settlementDate": "2026-12-01", "settlementPeriod": p, "publishTime": publish,
             "startTime": (start + pd.Timedelta(minutes=30 * (p - 1))).strftime("%Y-%m-%dT%H:%M:%SZ"),
             "nationalDemand": value} for publish, value in [("2026-11-30T11:13:00Z", 1.0), ("2026-11-30T11:43:00Z", 2.0)]
            for p in range(1, 49)]
    assert (official_day(rows, "2026-12-01") == 2.0).all()

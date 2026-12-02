import numpy as np
import pandas as pd

import fetch_demand
from fetch_demand import clean, fetch_day_so_far


def records(day, n_periods, start_utc, value=lambda p: 1000.0 * p):
    start = pd.Timestamp(start_utc)
    return [{"settlementDate": day, "settlementPeriod": p,
             "startTime": (start + pd.Timedelta(minutes=30 * (p - 1))).strftime("%Y-%m-%dT%H:%M:%SZ"),
             "initialDemandOutturn": value(p)} for p in range(1, n_periods + 1)]


# Normal day has 48 periods and they are in order
def test_in_order():
    table = clean(records("2026-12-01", 48, "2026-12-01T00:00Z"))
    assert list(table.columns) == [f"p{i}" for i in range(1, 49)]
    assert table.loc["2026-12-01", "p1"] == 1000
    assert table.loc["2026-12-01", "p48"] == 48000


# Summer day uses UK clock time so period 1 starts at the day before
def test_summer_time():
    table = clean(records("2026-07-01", 48, "2026-06-30T23:00Z"))
    assert table.loc["2026-07-01", "p1"] == 1000
    assert table.loc["2026-07-01", "p48"] == 48000


# Duplicate periods should keep last revision
def test_duplicates():
    rows = records("2026-12-01", 48, "2026-12-01T00:00Z")
    rows.append(dict(rows[9], initialDemandOutturn=-1.0))
    assert clean(rows).loc["2026-12-01", "p10"] == -1


# Day missing more than 8 periods should be dropped less than 8 should be filled
def test_gaps():
    good = [r for r in records("2026-12-01", 48, "2026-12-01T00:00Z") if r["settlementPeriod"] not in (10, 11)]
    bad = [r for r in records("2026-12-02", 48, "2026-12-02T00:00Z") if r["settlementPeriod"] > 9]
    table = clean(good + bad)
    assert list(table.index) == [pd.Timestamp("2026-12-01")]
    assert table.loc["2026-12-01", "p10"] == 10000  # filled between p9 and p12
    assert not table.isna().any().any()


# Spring clock change (29 Mar, 46 periods): 01:00-02:00 never happens should get filled in
def test_spring_change():
    table = clean(records("2026-03-29", 46, "2026-03-29T00:00Z"))
    row = table.loc["2026-03-29"]
    assert len(row) == 48 and not row.isna().any()
    assert row["p1"] == 1000 and row["p2"] == 2000          # 00:00 and 00:30
    assert row["p5"] == 3000                                # 02:00 UK = settlement period 3
    assert row["p48"] == 46000                              # 23:30 = last settlement period
    assert row["p2"] < row["p3"] < row["p4"] < row["p5"]    # missing hour filled in between


# Autumn clock change (25 Oct, 50 periods): 01:00-02:00 happens twice should get averaged
def test_autumn_change():
    table = clean(records("2026-10-25", 50, "2026-10-24T23:00Z"))
    row = table.loc["2026-10-25"]
    assert len(row) == 48 and not row.isna().any()
    assert row["p3"] == (3000 + 5000) / 2
    assert row["p4"] == (4000 + 6000) / 2
    assert row["p5"] == 7000   
    assert row["p48"] == 50000


# No records gives an empty table
def test_empty():
    assert clean([]).empty


def test_day_so_far(monkeypatch):
    monkeypatch.setattr(fetch_demand, "_get", lambda *_: records("2026-12-01", 41, "2026-12-01T00:00Z"))
    values = fetch_day_so_far("2026-12-01")
    assert len(values) == 48 and values[40] == 41000
    assert np.isnan(values[41:]).all()


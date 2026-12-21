import pandas as pd

from embedded import day_table, summary


def _rows(day, periods):
    return pd.DataFrame({"SETTLEMENT_DATE": f"{day}T00:00:00", "SETTLEMENT_PERIOD": list(range(1, periods + 1)),
                         "EMBEDDED_WIND_FORECAST": [float(p) for p in range(1, periods + 1)],
                         "EMBEDDED_SOLAR_FORECAST": 0.0})


# NESO rows become one row per day with 48 wind and 48 solar columns, also on clock-change days
def test_day_table():
    table = day_table(pd.concat([_rows("2026-03-29", 46), _rows("2026-03-30", 48)]))
    assert table.shape == (2, 96)
    assert table.loc["2026-03-29", "w48"] == 46 and table.loc["2026-03-30", "w48"] == 48


# The page shows average embedded wind and peak embedded solar
def test_summary():
    table = day_table(_rows("2026-03-30", 48))
    assert summary(table, pd.Timestamp("2026-03-30")) == {"embedded_wind": 24.5, "embedded_solar": 0.0}

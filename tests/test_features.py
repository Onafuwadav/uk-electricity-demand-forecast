import numpy as np
import pandas as pd

from features import calendar_features


# Day of week, bank holiday today/yesterday and Christmas flags
def test_calendar(bank_holidays):
    days = pd.to_datetime(["2026-01-01", "2026-01-02", "2025-12-25", "2026-03-10"])
    f = calendar_features(days, bank_holidays)
    day_of_week, is_holiday, was_holiday, christmas = f[:, :7], f[:, 7], f[:, 8], f[:, 9]
    assert (day_of_week.sum(axis=1) == 1).all()
    assert day_of_week[3].argmax() == 1 
    assert list(is_holiday) == [1, 0, 0, 0]
    assert list(was_holiday) == [0, 1, 0, 0]
    assert list(christmas) == [1, 0, 1, 0]


# Time of year carries on smoothly from 31 Dec to 1 Jan
def test_new_year(bank_holidays):
    f = calendar_features(pd.to_datetime(["2025-12-31", "2026-01-01"]), bank_holidays)
    assert np.allclose(f[0, 10:], f[1, 10:], atol=0.05)

from datetime import datetime

import numpy as np
import pandas as pd

from pages import accuracy_rows


def test_accuracy_same_days():
    days = pd.DatetimeIndex(["2026-11-29", "2026-11-30", "2026-12-01"], name="date")
    scores = pd.DataFrame({"rmse_model": [1000, 2000, 9000], "rmse_official": [500, 700, np.nan],
                           "rmse_baseline": [3000, 3000, 3000]}, index=days)
    html = accuracy_rows(scores, datetime(2026, 12, 2).date())
    assert "<td>My model</td><td>1,500</td><td>2</td>" in html 
    assert "<td>NESO</td><td>600</td><td>2</td>" in html

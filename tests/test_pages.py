from datetime import date

import numpy as np
import pandas as pd

from pages import accuracy_rows, range_note


def test_accuracy_same_days():
    days = pd.DatetimeIndex(["2026-11-29", "2026-11-30", "2026-12-01"], name="date")
    scores = pd.DataFrame({"rmse_model": [1000, 2000, 9000], "rmse_official": [500, 700, np.nan],
                           "rmse_baseline": [3000, 3000, 3000]}, index=days)
    html = accuracy_rows(scores, date(2026, 12, 2))
    assert "<td>My model</td><td>1,500</td>" in html and "<td>2</td></tr>" in html
    assert "<td>NESO</td><td>600</td>" in html


def test_lowest_highest():
    days = pd.DatetimeIndex(["2026-11-29", "2026-11-30"], name="date")
    scores = pd.DataFrame({"rmse_model": [1000, 2000], "rmse_baseline": [3000, 2500]}, index=days)
    html = accuracy_rows(scores, date(2026, 12, 2))
    assert '<td>1,000 <span class="dim">(29 Nov)</span></td><td>2,000 <span class="dim">(30 Nov)</span></td>' in html


def test_peak_error():
    days = pd.DatetimeIndex(["2026-11-29", "2026-11-30"], name="date")
    scores = pd.DataFrame({"rmse_model": [1000, 2000], "rmse_baseline": [3000, 2500],
                           "peak_actual": [40000, 41000], "peak_predicted": [39000, 41500],
                           "peak_baseline": [42000, 41000]}, index=days)
    html = accuracy_rows(scores, date(2026, 12, 2))
    assert "<td>My model</td><td>1,500</td><td>–</td><td>750</td>" in html
    assert "Baseline" not in html
    

def test_mape_column():
    days = pd.DatetimeIndex(["2026-11-29", "2026-11-30"], name="date")
    scores = pd.DataFrame({"rmse_model": [1000, 2000], "rmse_baseline": [3000, 2500],
                           "mape_model": [2.0, 3.0], "mape_baseline": [8.0, 9.0]}, index=days)
    html = accuracy_rows(scores, date(2026, 12, 2))
    assert "<td>My model</td><td>1,500</td><td>2.50%</td>" in html


# The page reports how often the 80% range held, over the days that have one
def test_range_note():
    days = pd.DatetimeIndex(["2026-11-29", "2026-11-30", "2026-12-01"], name="date")
    scores = pd.DataFrame({"rmse_model": [1, 1, 1], "in_range": [np.nan, 0.75, 0.85]}, index=days)
    assert "held 80% of half-hours over the last 2 scored days" in range_note(scores, date(2026, 12, 2))
    assert range_note(scores.drop(columns="in_range"), date(2026, 12, 2)) == ""

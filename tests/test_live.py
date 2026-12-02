import subprocess
from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

import live
from live import PERIODS, training_pairs


# No leakage: changing the day being forecast doesn't change its inputs
def test_no_leakage(history, weather, bank_holidays):
    target = pd.Timestamp("2026-02-10")
    X1, _, _ = training_pairs(history, weather, bank_holidays, target, target)
    changed = history.copy()
    changed.loc[target, PERIODS] = 0          # change the day being forecast
    X2, Y2, _ = training_pairs(changed, weather, bank_holidays, target, target)
    assert np.array_equal(X1, X2)             # inputs don't see it
    assert (Y2 == 0).all()                    # only the answer changes


# The first 48 inputs are yesterday's demand
def test_yesterday(history, weather, bank_holidays):
    target = pd.Timestamp("2026-02-10")
    X, _, _ = training_pairs(history, weather, bank_holidays, target, target)
    assert np.array_equal(X[0, :48], history.loc[target - pd.Timedelta(days=1), PERIODS].to_numpy())


# A day after a missing day is skipped (it has no "yesterday")
def test_after_gap(history, weather, bank_holidays):
    gappy = history.drop(pd.Timestamp("2026-01-20"))
    _, _, days = training_pairs(gappy, weather, bank_holidays, pd.Timestamp("2026-01-15"), pd.Timestamp("2026-01-25"))
    assert pd.Timestamp("2026-01-21") not in days
    assert len(days) == 9


def _models():
    return [{"version": 1, "created": "2026-01-15", "train_start": "2026-01-02",
             "train_end": "2026-01-14", "accepted": True, "note": "first model"}]


# Retrain keeps whichever model is better on unseen days (run twice: new better, old better)
@pytest.mark.parametrize("new, old, accepted", [(900.0, 1000.0, True), (1100.0, 1000.0, False)])
def test_retrain(monkeypatch, history, weather, bank_holidays, new, old, accepted):
    monkeypatch.setattr(live, "code_tag", lambda: "1.0")
    scores = iter([new, old])
    monkeypatch.setattr(live, "rmse", lambda *_: next(scores))
    models = _models()
    live.retrain(datetime(2026, 3, 1).date(), history, weather, bank_holidays, models)
    attempt = models[-1]
    assert attempt["accepted"] is accepted
    assert attempt["version"] == ("1.0.1" if accepted else None)
    assert live.label(live.current_model(models)) == ("1.0.1" if accepted else "1.0.0")


# Retrain is skipped with fewer than 14 unseen days to compare on
def test_retrain_skipped(monkeypatch, history, weather, bank_holidays):
    monkeypatch.setattr(live, "code_tag", lambda: "1.0")
    models = _models()
    models[0]["train_end"] = "2026-02-20"
    live.retrain(datetime(2026, 3, 1).date(), history, weather, bank_holidays, models)
    assert models[-1]["accepted"] is False
    assert "skipped" in models[-1]["note"]
    

# A new tag goes live straight away and the retrain count goes back to 0 (v1.0.3 -> v1.1.0)
def test_new_tag(monkeypatch, history, weather, bank_holidays):
    monkeypatch.setattr(live, "code_tag", lambda: "1.1")
    models = _models()
    models.append(dict(models[0], code="1.0", retrain=3, version="1.0.3"))
    live.retrain(datetime(2026, 2, 10).date(), history, weather, bank_holidays, models)
    assert live.label(live.current_model(models)) == "1.1.0"
    assert "new code version v1.1" in models[-1]["note"]


# Tag names become X.Y
def test_tag_names():
    assert live.major_minor("v1.1") == "1.1"
    assert live.major_minor("v2") == "2.0"
    assert live.major_minor(1) == "1.0"                      # models saved before tags


# Old saved labels show in the new X.Y.retrain format
def test_old_labels():
    assert live.tidy_label("1") == "1.0.0"
    assert live.tidy_label("1.3") == "1.0.3"
    assert live.tidy_label("1.1.10") == "1.1.10"


# code_tag() reads the latest tag from a real (temporary) git repo
def test_code_tag(tmp_path, monkeypatch):
    
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "a")
    monkeypatch.setattr(live, "ROOT", tmp_path)
    assert live.code_tag() == "1.0"                          # no tags yet
    git("tag", "v1.1")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "daily forecast")
    assert live.code_tag() == "1.1"                          # later commits keep the last tag


# Score includes the official forecast, and adds it later if it arrives after the day was scored
def test_score_official(monkeypatch, tmp_path, history):
    monkeypatch.setattr(live, "LIVE", tmp_path)
    day = history.index[-1]
    row = {"model_version": "1.0.0"}
    row.update({p: v + 100 for p, v in zip(PERIODS, history.loc[day])})      # my model 100 MW off
    row.update({f"b{p}": v + 300 for p, v in zip(PERIODS, history.loc[day])})  # baseline 300 MW off
    forecasts = pd.DataFrame([row], index=pd.DatetimeIndex([day], name="date"))
    live.score(history, forecasts)
    assert pd.isna(live._read_csv("scores.csv").loc[day, "rmse_official"])     # no official yet
    forecasts[[f"o{p}" for p in PERIODS]] = history.loc[[day], PERIODS].to_numpy() - 50
    live.score(history, forecasts)
    scores = live._read_csv("scores.csv")
    assert scores.loc[day, "rmse_model"] == pytest.approx(100)
    assert scores.loc[day, "rmse_official"] == pytest.approx(50)
    assert scores.loc[day, "rmse_baseline"] == pytest.approx(300)


class _Clock(datetime):
    # Fake clock so the tests can pick what time "now" is
    now_value = None

    @classmethod
    def now(cls, tz=None):
        return cls.now_value.replace(tzinfo=tz)


def _fail(*_, **__):
    raise AssertionError("should not fetch data")


def test_not_run_time(monkeypatch, tmp_path):
    monkeypatch.setattr(live, "LIVE", tmp_path)
    monkeypatch.setattr(live, "update_history", _fail)
    _Clock.now_value = datetime(2026, 12, 1, 15, 0)
    monkeypatch.setattr(live, "datetime", _Clock)
    assert live.daily() is False


# Daily run does nothing if today is already forecast
def test_already_done(monkeypatch, tmp_path):
    monkeypatch.setattr(live, "LIVE", tmp_path)
    monkeypatch.setattr(live, "update_history", _fail)
    pd.DataFrame({"model_version": [1]}, index=pd.DatetimeIndex(["2026-12-01"], name="date")).to_csv(tmp_path / "forecasts.csv")
    _Clock.now_value = datetime(2026, 12, 1, 9, 0)
    monkeypatch.setattr(live, "datetime", _Clock)
    assert live.daily() is False


# Evening run does nothing if tomorrow is already forecast
def test_evening_already_done(monkeypatch, tmp_path):
    monkeypatch.setattr(live, "LIVE", tmp_path)
    monkeypatch.setattr(live, "update_history", _fail)
    pd.DataFrame({"model_version": [1]}, index=pd.DatetimeIndex(["2026-12-02"], name="date")).to_csv(tmp_path / "forecasts.csv")
    _Clock.now_value = datetime(2026, 12, 1, 22, 40)
    monkeypatch.setattr(live, "datetime", _Clock)
    assert live.daily() is False


# Evening forecasts tomorrow, a late run after midnight forecasts today, the afternoon does nothing
def test_target_day():
    assert live.target_day(datetime(2026, 12, 1, 22, 37, tzinfo=live.UK)) == date(2026, 12, 2)
    assert live.target_day(datetime(2026, 12, 2, 1, 37, tzinfo=live.UK)) == date(2026, 12, 2)
    assert live.target_day(datetime(2026, 12, 1, 15, 0, tzinfo=live.UK)) is None
    assert live.target_day(datetime(2026, 12, 1, 15, 0, tzinfo=live.UK), force=True) == date(2026, 12, 2)


# Gap is filled with today's forecast moved by its error over the last 4 known half-hours
def test_fill_gap():
    forecast = np.full(48, 30000.0)
    known = np.full(48, np.nan)
    known[:42] = 30500.0                                   # 500 MW above the forecast
    filled = live.fill_gap(known, forecast)
    assert np.allclose(filled[42:], 30500)
    assert np.array_equal(filled[:42], known[:42])


# Without a forecast for today, the gap uses the same half-hours the day before
def test_fill_gap_day_before():
    known = np.full(48, np.nan)
    known[:42] = 30000.0
    day_before = np.arange(48) * 100.0
    assert np.array_equal(live.fill_gap(known, None, day_before)[42:], day_before[42:])
    assert live.fill_gap(known) is None                    # nothing to fill with


# A missing half-hour in the middle is filled in between its neighbours
def test_fill_gap_inside():
    known = np.arange(48) * 100.0
    known[10] = np.nan
    assert live.fill_gap(known)[10] == 1000


# A complete day is used as it is, and too many unpublished half-hours means no forecast
def test_latest_loads(monkeypatch, history):
    day = history.index[-1]
    loads, filled = live.latest_loads(day, history, pd.DataFrame())
    assert np.array_equal(loads, history.loc[day].to_numpy()) and filled == 0
    today = day + pd.Timedelta(days=1)
    known = np.full(48, np.nan)
    known[:30] = 30000.0
    monkeypatch.setattr(live, "fetch_day_so_far", lambda _: known)
    loads, filled = live.latest_loads(today, history, pd.DataFrame())
    assert loads is None and filled == 18


# Retrain on the first run of each month, even if that isn't the 1st
def test_retrain_due():
    models = [{"created": "2026-11-21"}]
    assert live.retrain_due(models, date(2026, 12, 2))
    assert not live.retrain_due(models, date(2026, 11, 30))

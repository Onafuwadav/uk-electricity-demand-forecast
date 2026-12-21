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


# The first 48 inputs are the demand 2 days before (the last full day at noon the day before)
def test_input_day(history, weather, bank_holidays):
    target = pd.Timestamp("2026-02-10")
    X, _, _ = training_pairs(history, weather, bank_holidays, target, target)
    assert np.array_equal(X[0, :48], history.loc[target - pd.Timedelta(days=2), PERIODS].to_numpy())


# A day 2 days after a missing day is skipped (it has no input day)
def test_after_gap(history, weather, bank_holidays):
    gappy = history.drop(pd.Timestamp("2026-01-20"))
    _, _, days = training_pairs(gappy, weather, bank_holidays, pd.Timestamp("2026-01-15"), pd.Timestamp("2026-01-25"))
    assert pd.Timestamp("2026-01-22") not in days
    assert pd.Timestamp("2026-01-21") in days
    assert len(days) == 9


def _models():
    return [{"version": 1, "created": "2026-01-16", "train_start": "2026-01-02",
             "train_end": "2026-01-15", "accepted": True, "note": "first model"}]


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
    assert scores.loc[day, "peak_baseline"] == pytest.approx(history.loc[day].max() + 300)
    expected = np.mean(50 / history.loc[day].to_numpy()) * 100
    assert scores.loc[day, "mape_official"] == pytest.approx(expected, abs=0.01)


class _Clock(datetime):
    # Fake clock so the tests can pick what time "now" is
    now_value = None

    @classmethod
    def now(cls, tz=None):
        return cls.now_value.replace(tzinfo=tz)


def _fail(*_, **__):
    raise AssertionError("should not fetch data")


# Daily run does nothing if today is already forecast
def test_already_done(monkeypatch, tmp_path):
    monkeypatch.setattr(live, "LIVE", tmp_path)
    monkeypatch.setattr(live, "update_history", _fail)
    pd.DataFrame({"model_version": [1]}, index=pd.DatetimeIndex(["2026-12-01"], name="date")).to_csv(tmp_path / "forecasts.csv")
    _Clock.now_value = datetime(2026, 12, 1, 9, 0)
    monkeypatch.setattr(live, "datetime", _Clock)
    assert live.daily() is False


# Run after noon does nothing if tomorrow is already forecast
def test_noon_already_done(monkeypatch, tmp_path):
    monkeypatch.setattr(live, "LIVE", tmp_path)
    monkeypatch.setattr(live, "update_history", _fail)
    pd.DataFrame({"model_version": [1]}, index=pd.DatetimeIndex(["2026-12-02"], name="date")).to_csv(tmp_path / "forecasts.csv")
    _Clock.now_value = datetime(2026, 12, 1, 15, 7)
    monkeypatch.setattr(live, "datetime", _Clock)
    assert live.daily() is False


# From noon it forecasts tomorrow, a late run in the morning forecasts today
def test_target_day():
    assert live.target_day(datetime(2026, 12, 1, 12, 7, tzinfo=live.UK)) == date(2026, 12, 2)
    assert live.target_day(datetime(2026, 12, 1, 23, 50, tzinfo=live.UK)) == date(2026, 12, 2)
    assert live.target_day(datetime(2026, 12, 2, 8, 7, tzinfo=live.UK)) == date(2026, 12, 2)
    assert live.target_day(datetime(2026, 12, 2, 8, 7, tzinfo=live.UK), force=True) == date(2026, 12, 3)


# A complete day comes from history, a missing one gives None
def test_day_loads(history):
    day = history.index[-1]
    assert np.array_equal(live.day_loads(day, history), history.loc[day].to_numpy())
    assert live.day_loads(day + pd.Timedelta(days=1), history) is None


# Retrain on the first run of each month, even if that isn't the 1st
def test_retrain_due():
    models = [{"created": "2026-11-21"}]
    assert live.retrain_due(models, date(2026, 12, 2))
    assert not live.retrain_due(models, date(2026, 11, 30))


# Share of half-hours inside the 80% range, and None for forecasts made before ranges existed
def test_in_range():
    actual = np.full(48, 30000.0)
    row = pd.Series({**{f"l{p}": 29000.0 for p in PERIODS}, **{f"u{p}": 31000.0 for p in PERIODS}})
    row[[f"u{p}" for p in PERIODS[:12]]] = 29500.0          # first 12 half-hours: range too low
    assert live.in_range(row, actual) == 0.75
    assert live.in_range(pd.Series({"p1": 1.0}), actual) is None


def _embedded(days, wind=1000.0, solar=500.0):
    columns = [f"w{i}" for i in range(1, 49)] + [f"s{i}" for i in range(1, 49)]
    return pd.DataFrame([[wind] * 48 + [solar] * 48] * len(days), index=pd.DatetimeIndex(days, name="date"), columns=columns)


# With embedded forecasts the model learns demand + embedded output, and skips days without one
def test_pairs_embedded(history, weather, bank_holidays):
    embedded = _embedded(pd.date_range("2026-01-10", "2026-01-19"))
    _, Y, days = training_pairs(history, weather, bank_holidays, pd.Timestamp("2026-01-05"), pd.Timestamp("2026-01-25"), embedded)
    assert days.min() == pd.Timestamp("2026-01-10") and len(days) == 10
    assert np.allclose(Y, history.loc[days, PERIODS].to_numpy() + 1500)


# A missing embedded forecast falls back to the same day last week
def test_embedded_fallback():
    embedded = _embedded(["2026-01-01"], wind=2000.0)
    assert live.embedded_for(embedded, pd.Timestamp("2026-01-08"))[0] == 2500


# Saved embedded forecasts are not replaced by later ones, and today's is not added
def test_update_embedded(monkeypatch, tmp_path):
    monkeypatch.setattr(live, "LIVE", tmp_path)
    _embedded(["2026-12-02"], wind=1.0).to_csv(tmp_path / "embedded.csv")
    monkeypatch.setattr(live, "fetch_current", lambda: _embedded(["2026-12-01", "2026-12-02", "2026-12-03"], wind=9.0))
    table = live.update_embedded(date(2026, 12, 1))
    assert list(table.index.strftime("%d")) == ["02", "03"]
    assert table.loc["2026-12-02", "w1"] == 1 and table.loc["2026-12-03", "w1"] == 9

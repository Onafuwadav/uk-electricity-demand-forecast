import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import calendar_features
from holidays import school_holiday_flags
from weather import weather_features

RANDOM_SEED = 42
FOLDS = 5


def build_inputs(previous_day_loads, target_dates, bank_holidays, weather):
    return np.hstack([previous_day_loads,
                      calendar_features(target_dates, bank_holidays),
                      school_holiday_flags(target_dates),
                      weather_features(target_dates, weather)])


def make_ridge(n_rows):
    folds = TimeSeriesSplit(min(FOLDS, n_rows - 1))
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20), cv=folds, scoring="neg_mean_squared_error"))


def make_boosting():
    return MultiOutputRegressor(HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=RANDOM_SEED))


class RidgePlusBoosting:
    # Ridge, then gradient boosting on Ridge's errors.
    # The 80% range comes from how wrong the whole model was on the most recent fold of days it hadn't seen:
    # boosting is trained on the earlier folds' errors only, and the 10th and 90th percentile of what is
    # left on the last fold is added to each half-hour's forecast.

    def fit(self, X, Y):
        X, Y = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)

        errors = np.zeros_like(Y)
        folds = list(TimeSeriesSplit(FOLDS).split(X))

        for fit_rows, error_rows in folds:
            errors[error_rows] = Y[error_rows] - make_ridge(len(fit_rows)).fit(X[fit_rows], Y[fit_rows]).predict(X[error_rows])

        has_error = np.concatenate([rows for _, rows in folds])

        self.ridge = make_ridge(len(X)).fit(X, Y)
        self.boosting = make_boosting().fit(X[has_error], errors[has_error])

        earlier = np.concatenate([rows for _, rows in folds[:-1]])
        last = folds[-1][1]
        left = errors[last] - make_boosting().fit(X[earlier], errors[earlier]).predict(X[last])
        self.low, self.high = np.percentile(left, [10, 90], axis=0)

        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return self.ridge.predict(X) + self.boosting.predict(X)

    # Forecast with its 80% range: (10th percentile, forecast, 90th percentile), each one row per day x 48
    def predict_range(self, X):
        middle = self.predict(X)
        return middle + self.low, middle, middle + self.high


def make_model():
    return RidgePlusBoosting()


def rmse(actual, predicted):
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(predicted)) ** 2)))

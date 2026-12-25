"""Battery-drain anomaly detection (Isolation Forest on SIMULATED telemetry).

Feature: drain ratio = battery actually used / battery expected, for one physics step.
Normal flight is 1.0, or 1.3-1.9 in a simulated gust. An Isolation Forest cannot extrapolate, so a reading is an
anomaly only if the forest isolates it AND it is above the largest ratio seen in normal training data.
"""
from functools import lru_cache

import numpy as np
from sklearn.ensemble import IsolationForest

CONFIRM = 2          # consecutive abnormal steps before the controller reacts


@lru_cache(maxsize=1)
def _model():
    rng = np.random.default_rng(11)
    x = np.concatenate([rng.normal(1.0, 0.03, 1500), rng.uniform(1.3, 1.9, 500)])
    return IsolationForest(n_estimators=100, contamination=0.05, random_state=11).fit(x[:, None]), float(x.max())


def is_anomaly(ratio):
    forest, top = _model()
    return ratio > top * 1.02 and forest.predict([[ratio]])[0] == -1

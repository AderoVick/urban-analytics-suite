"""ARMA helpers for regularly spaced daily observations."""
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA


def fit_arma(ts: pd.Series, p: int = 1, q: int = 1):
    """Fit an ARMA(p, q) with an intercept. No differencing."""
    if not all(type(k) is int and 0 <= k <= 5 for k in (p, q)):
        raise ValueError("Choose integer lag orders between zero and five.")
    if len(ts) < max(8, 2 * (p + q + 1)) or not np.isfinite(ts.to_numpy(dtype=float)).all():
        raise ValueError("A complete numeric training series is required.")
    return ARIMA(ts, order=(p, 0, q)).fit(method_kwargs={"maxiter": 200})

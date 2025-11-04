import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

def fit_arma(ts: pd.Series, p:int=1, q:int=1):
    return ARIMA(ts, order=(p,0,q)).fit()

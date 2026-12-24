"""Train at a single origin, evaluate a full week, then refit for planning."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from src.arma_model import fit_arma
from src.generate import AREAS, DATA, SERVICES

HORIZON = 7
OUTPUT = DATA.with_name("forecasts.csv")


def load_data(path: Path = DATA) -> pd.DataFrame:
    """Check the complete city panel before allowing aggregate forecasts."""
    frame = pd.read_csv(path)
    required = ["date", "area", "category", "count"]
    if not set(required).issubset(frame):
        raise ValueError("Service data require date, area, category and count.")
    frame = frame[required].copy()
    frame["date"] = pd.to_datetime(frame["date"], format="%Y-%m-%d", errors="raise")
    counts = pd.to_numeric(frame["count"], errors="raise")
    if frame.empty or frame.isna().any().any() or not np.isfinite(counts).all():
        raise ValueError("All fields must be present and finite.")
    if not counts.between(0, 1_000_000).all() or (counts % 1 != 0).any():
        raise ValueError("Request counts must be integers from 0 to 1,000,000.")
    frame["count"] = counts.astype("int64")
    if set(frame.area) != set(AREAS) or set(frame.category) != set(SERVICES):
        raise ValueError("Missing or unexpected service group.")
    days = (frame.date.max() - frame.date.min()).days + 1
    if frame.duplicated(required[:3]).any() or len(frame) != days * len(AREAS) * len(SERVICES):
        raise ValueError("Expected exactly one count per date, area and category.")
    return frame.sort_values(required[:3]).reset_index(drop=True)


def daily(frame: pd.DataFrame, area: str = "All", category: str = "All") -> pd.Series:
    """Sum the chosen groups before fitting a single series."""
    for key, selection in (("area", area), ("category", category)):
        if selection != "All":
            frame = frame.loc[frame[key].eq(selection)]
    if frame.empty:
        raise ValueError("No records for this selection.")
    return frame.groupby("date")["count"].sum().asfreq("D")


def _week(history: pd.Series) -> pd.DataFrame:
    # Estimate seasonality afresh at each origin. No future values enter the fit.
    weekdays = history.groupby(history.index.dayofweek).mean()
    next_days = pd.date_range(history.index[-1], periods=HORIZON + 1)[1:]
    expected = weekdays.loc[next_days.dayofweek].to_numpy()
    deviations = history.astype(float) - weekdays.loc[history.index.dayofweek].to_numpy()
    if deviations.abs().max() > 1e-10:
        model = fit_arma(deviations, 1, 1)
        if not model.mle_retvals["converged"]:
            raise ValueError("The ARMA model did not converge.")
        expected += np.asarray(model.forecast(steps=HORIZON))
    if not np.isfinite(expected).all():
        raise ValueError("Invalid forecast values.")
    return pd.DataFrame({
        "date": next_days,
        "arma": np.maximum(expected, 0),
        "baseline": history.iloc[-HORIZON:].to_numpy(),
    })


def evaluate(series: pd.Series) -> pd.DataFrame:
    """Leave out the last week for scoring. Independently predict the week after."""
    if len(series) < 35 or not isinstance(series.index, pd.DatetimeIndex):
        raise ValueError("At least five complete weeks with a date index are required.")
    expected = pd.date_range(series.index[0], periods=len(series), freq="D")
    if not expected.equals(series.index) or not np.isfinite(series).all() or (series < 0).any():
        raise ValueError("Supply consecutive, nonnegative daily counts without gaps.")
    test = _week(series.iloc[:-HORIZON])
    test["actual"] = series.iloc[-HORIZON:].to_numpy()
    test["phase"] = "test"
    future = _week(series)
    future["phase"] = "forecast"
    return pd.concat([test, future], ignore_index=True)[["date", "phase", "actual", "arma", "baseline"]]


def scores(result: pd.DataFrame) -> dict:
    test = result.loc[result.phase.eq("test")]
    return {
        method: {
            "mae": float((test[method] - test.actual).abs().mean()),
            "rmse": float(np.sqrt(((test[method] - test.actual) ** 2).mean())),
        }
        for method in ("arma", "baseline")
    }


def export():
    frame = load_data()
    tables = []
    for area, category in product(["All", *AREAS], ["All", *SERVICES]):
        result = evaluate(daily(frame, area, category))
        result["area"] = area
        result["category"] = category
        tables.append(result)
        print(area, category, scores(result))
    pd.concat(tables).to_csv(
        OUTPUT, columns=["date", "area", "category", "phase", "actual", "arma", "baseline"],
        index=False, date_format="%Y-%m-%d", float_format="%.6f", lineterminator="\n",
    )


if __name__ == "__main__":
    export()

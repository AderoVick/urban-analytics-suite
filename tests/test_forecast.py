"""Checks on chronology, planning, and the CSV served to readers."""
from itertools import product

import numpy as np
import pandas as pd
import pytest

from src.arma_model import fit_arma
from src.forecast import OUTPUT, daily, evaluate, load_data, scores
from src.generate import AREAS, DATA, SERVICES, records


def test_generated_data_matches_fixture():
    assert list(records()) == list(pd.read_csv(DATA).itertuples(index=False, name=None))


@pytest.mark.parametrize("problem", ["duplicate", "missing", "negative", "fractional", "bad_area"])
def test_refuse_bad_panels(tmp_path, problem):
    frame = pd.read_csv(DATA)
    if problem == "duplicate":
        frame = pd.concat([frame, frame.iloc[:1]])
    elif problem == "missing":
        frame = frame.iloc[1:]
    elif problem == "negative":
        frame.loc[0, "count"] = -2
    elif problem == "fractional":
        frame["count"] = 0.5
    else:
        frame.loc[0, "area"] = "Unexpected"
    fixture = tmp_path / "invalid.csv"
    frame.to_csv(fixture, index=False)
    with pytest.raises(ValueError):
        load_data(fixture)


def test_baseline_origin_dates_and_errors():
    history = daily(load_data())
    forecast = evaluate(history)
    assert len(history) == 84
    assert list(forecast.date) == list(pd.date_range("2025-03-24", periods=14))
    assert forecast.baseline.tolist() == history.iloc[-14:].tolist()
    assert forecast.actual.iloc[:7].tolist() == history.iloc[-7:].tolist()
    assert forecast.actual.iloc[7:].isna().all()
    errors = np.abs(history.iloc[-7:].values - history.iloc[-14:-7].values)
    assert scores(forecast)["baseline"]["mae"] == pytest.approx(errors.mean())
    assert scores(forecast)["baseline"]["rmse"] == pytest.approx(np.sqrt((errors ** 2).mean()))


def test_no_holdout_values_in_training():
    series = daily(load_data(), "West", "Roads")
    before = evaluate(series)
    series.iloc[-7:] += 5
    after = evaluate(series)
    for method in ("arma", "baseline"):
        assert list(before[method][:7]) == pytest.approx(list(after[method][:7]))
    assert before.actual[0] + 5 == after.actual[0]


def test_regular_cadence_and_minimum_history():
    series = daily(load_data())
    for sample in (series.iloc[:17], series.drop(series.index[8]), -series):
        with pytest.raises(ValueError):
            evaluate(sample)
    with pytest.raises(ValueError):
        fit_arma(series, -1, 0)


def test_deterministic_weekday_pattern():
    series = pd.Series(list(range(7)) * 6, index=pd.date_range("2025-01-01", periods=42))
    result = evaluate(series)
    assert result.arma.tolist() == list(range(7)) * 2
    assert scores(result)["arma"]["mae"] == 0


def test_web_export_is_consistent():
    panel = load_data()
    export = pd.read_csv(OUTPUT, parse_dates=["date"])
    assert len(export) == 224
    for area, category in product(["All", *AREAS], ["All", *SERVICES]):
        subset = export[(export.area == area) & (export.category == category)]
        history = daily(panel, area, category)
        assert subset.phase.tolist() == ["test"] * 7 + ["forecast"] * 7
        assert subset.actual.iloc[:7].tolist() == history.iloc[-7:].tolist()
        assert subset.actual.iloc[7:].isna().all()
        assert subset.baseline.tolist() == history.iloc[-14:].tolist()
        assert subset.arma.ge(0).all()

"""Checks on the known-truth study: generator, forecast columns, oracle and capacity rules."""
import numpy as np
import pandas as pd
import pytest

from experiments import study, summarize
from src.forecast import HORIZON, OUTPUT, daily, evaluate, forecast_week, load_data
from src.generate import AREAS, PHI, SERVICES, records, simulate


def test_simulate_reproduces_bundled_records():
    assert [row[:4] for row in simulate()] == list(records())


def test_simulate_expected_follows_the_model():
    rows = pd.DataFrame(simulate(seed=7, days=28),
                        columns=["date", "area", "category", "count", "expected", "effect"])
    day = pd.to_datetime(rows.date).dt.day_of_week
    base = rows.category.map(lambda c: SERVICES[c][0])
    weekly = [SERVICES[c][1][d] for c, d in zip(rows.category, day)]
    scale = rows.area.map(AREAS)
    assert np.allclose(rows.expected, scale * (base * weekly + rows.effect))
    assert rows["count"].ge(0).all()
    # One shared effect per service and day, whatever the area.
    assert rows.groupby(["date", "category"]).effect.nunique().eq(1).all()


def test_forecast_week_columns_and_agreement_with_evaluate():
    history = daily(load_data(), "East", "Water")
    week = forecast_week(history)
    assert list(week.columns) == ["date", "arma", "baseline", "weekday", "arma_raw", "sd"]
    assert len(week) == HORIZON
    assert week.sd.gt(0).all()
    assert (week.arma == week.arma_raw.clip(lower=0)).all()
    assert week.date.iloc[0] == history.index[-1] + pd.Timedelta(days=1)
    result = evaluate(history)
    assert list(result.columns) == ["date", "phase", "actual", "arma", "baseline", "sd"]
    future = result[result.phase == "forecast"].reset_index(drop=True)
    assert future.arma.tolist() == pytest.approx(week.arma.tolist())
    assert future.sd.tolist() == pytest.approx(week.sd.tolist())


def test_forecast_sd_grows_with_horizon():
    week = forecast_week(daily(load_data()))
    assert week.sd.is_monotonic_increasing


def test_web_export_has_nonnegative_sd():
    export = pd.read_csv(OUTPUT)
    assert "sd" in export.columns
    assert export.sd.ge(0).all()


@pytest.fixture(scope="module")
def small_run():
    """One city and one origin with fewer oracle paths, to keep the test fast."""
    saved = study.ORIGINS, study.PATHS
    study.ORIGINS, study.PATHS = [84], 3000
    try:
        yield study.run_seed(5), study.panel(5)
    finally:
        study.ORIGINS, study.PATHS = saved


def test_run_seed_shape_and_actuals(small_run):
    rows, panel = small_run
    assert len(rows) == len(study.COMBOS) * HORIZON
    assert rows.failed.eq("").all()
    for (area, category), part in rows.groupby(["area", "category"]):
        truth = study.series(panel, area, category).iloc[84:84 + HORIZON]
        assert part.actual.tolist() == truth.astype(int).tolist()
        assert part.mean28.iloc[0] == pytest.approx(study.series(panel, area, category).iloc[56:84].mean())
    quantiles = rows[[c for c in rows.columns if c.startswith("o_q")]].to_numpy()
    assert (np.diff(quantiles, axis=1) >= 0).all()


def test_oracle_paths_add_up_and_match_the_true_mean(small_run):
    rows, panel = small_run
    means = rows.pivot_table(index="h", columns=["area", "category"], values="o_mean")
    city = means[("All", "All")]
    assert np.allclose(city, sum(means[(a, "All")] for a in AREAS))
    assert np.allclose(city, sum(means[("All", c)] for c in SERVICES))
    # The oracle starts from the true effects on the last observed day.
    last = panel[panel.date == panel.date.unique()[83]].groupby("category").effect.first()
    first_day = pd.Timestamp(panel.date.unique()[84])
    for area, scale in AREAS.items():
        for category, (base, weekly) in SERVICES.items():
            for h in (1, 4, 7):
                day = (first_day + pd.Timedelta(days=h - 1)).day_of_week
                mean = scale * (base * weekly[day] + PHI ** h * last[category])
                assert means[(area, category)][h] == pytest.approx(mean, abs=0.6)


def test_capacity_rules_on_a_toy_week():
    week = pd.DataFrame({
        "seed": 1, "origin": 84, "area": "East", "category": "Water", "h": range(1, 8),
        "actual": [10, 12, 8, 9, 11, 3, 2], "mean28": 7.4,
        "arma": [9.6, 11.2, 8.4, 8.5, 10.1, 3.2, 2.4], "arma_raw": [9.6, 11.2, 8.4, 8.5, 10.1, 3.2, 2.4],
        "sd": [1.0] * 7, "o_wmax90": 13.2, "o_q900": [11.1, 13.0, 10.2, 10.3, 12.0, 4.9, 4.0],
    })
    rules = summarize.capacity_rules(week)
    assert rules["default"].eq(7).all()
    assert rules["peak_point"].eq(11).all()
    assert rules["daily_point"].tolist() == [10, 11, 8, 9, 10, 3, 2]
    assert rules["peak_q90"].eq(np.ceil(11.2 + summarize.ZQ[90])).all()
    assert rules["oracle_flat90"].eq(14).all()
    assert rules["daily_q90"].tolist() == np.ceil(week.arma_raw + summarize.ZQ[90]).tolist()

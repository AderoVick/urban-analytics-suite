"""Known-truth study of the planner's forecasts, its one-week check and capacity rules.

Each replicate city is a fresh run of the suite's own generator (``src.generate``):
the same three areas, three services, weekday pattern, shared service effects and
two-day interruption as the bundled panel, but a different random seed and 168 days
instead of 84. At 12 weekly origins (after 84, 91, ..., 161 days of history) every
one of the 16 area-and-service selections the planner offers is forecast seven days
ahead with the suite's own code (``src.forecast.forecast_week``). The generator's
hidden state at each origin is known, so an oracle forecast is simulated from it:
4,000 future paths of the true process give its predictive distribution.

    python experiments/study.py              # all seeds, in parallel
    python experiments/study.py --seeds 3    # a quick check

Per-seed files go to results/work/ (not committed); ``combine()`` joins them into
results/study_forecasts.csv.gz. summarize.py reads that file.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.forecast import HORIZON, forecast_week  # noqa: E402
from src.generate import AREAS, PHI, SERVICES, SIGMA, simulate  # noqa: E402

RESULTS = ROOT / "results"
WORK = RESULTS / "work"
SEEDS = range(1, 101)          # replicate cities
DAYS = 168                     # 24 weeks per city
ORIGINS = list(range(84, DAYS - HORIZON + 1, 7))   # 12 weekly origins
PATHS = 4000                   # oracle simulation paths per origin
QUANTILES = (0.025, 0.1, 0.5, 0.8, 0.9, 0.95, 0.975)
WEEK_MAX_Q = (0.8, 0.9, 0.95)
COMBOS = [(a, c) for a in ["All", *AREAS] for c in ["All", *SERVICES]]
AREA_LIST, SERVICE_LIST = list(AREAS), list(SERVICES)


def panel(seed: int) -> pd.DataFrame:
    rows = list(simulate(seed, DAYS))
    frame = pd.DataFrame(rows, columns=["date", "area", "category", "count", "expected", "effect"])
    frame["date"] = pd.to_datetime(frame["date"])
    return frame


def series(frame: pd.DataFrame, area: str, category: str) -> pd.Series:
    sel = frame
    if area != "All":
        sel = sel[sel.area == area]
    if category != "All":
        sel = sel[sel.category == category]
    return sel.groupby("date")["count"].sum().asfreq("D")


def oracle_paths(effects: np.ndarray, first_day: pd.Timestamp, rng: np.random.Generator) -> np.ndarray:
    """Simulate PATHS futures of seven days from the true process.

    ``effects`` holds each service's shared effect on the last observed day. Returns
    counts with shape (PATHS, 7, areas, services). The interruption lies in the first
    84 days, so it never falls inside a forecast week.
    """
    scales = np.array([AREAS[a] for a in AREA_LIST])
    base = np.array([SERVICES[c][0] for c in SERVICE_LIST])
    weekly = np.array([SERVICES[c][1] for c in SERVICE_LIST])          # (services, 7)
    eff = np.tile(effects, (PATHS, 1))                                  # (PATHS, services)
    out = np.empty((PATHS, HORIZON, len(AREA_LIST), len(SERVICE_LIST)))
    for h in range(HORIZON):
        wd = (first_day + pd.Timedelta(days=h)).day_of_week
        eff = PHI * eff + rng.normal(0, SIGMA, size=eff.shape)
        mean = scales[None, :, None] * (base[None, None, :] * weekly[None, None, :, wd] + eff[:, None, :])
        draw = rng.normal(mean, np.sqrt(np.maximum(mean, 1)))
        out[:, h] = np.maximum(0, np.rint(draw))
    return out


def aggregate(paths: np.ndarray, area: str, category: str) -> np.ndarray:
    a = slice(None) if area == "All" else AREA_LIST.index(area)
    c = slice(None) if category == "All" else SERVICE_LIST.index(category)
    sub = paths[:, :, a, c]
    while sub.ndim > 2:
        sub = sub.sum(axis=-1)
    return sub                                                         # (PATHS, 7)


def run_seed(seed: int) -> pd.DataFrame:
    warnings.simplefilter("ignore")
    frame = panel(seed)
    eff = frame.pivot_table(index="date", columns="category", values="effect", aggfunc="first")[SERVICE_LIST]
    rng = np.random.default_rng(1_000_000 + seed)
    dates = pd.DatetimeIndex(sorted(frame.date.unique()))
    full = {combo: series(frame, *combo) for combo in COMBOS}
    rows = []
    for origin in ORIGINS:
        first_day = dates[origin]
        paths = oracle_paths(eff.iloc[origin - 1].to_numpy(), first_day, rng)
        for area, category in COMBOS:
            s = full[(area, category)]
            history, future = s.iloc[:origin], s.iloc[origin:origin + HORIZON]
            sim = aggregate(paths, area, category)
            q = np.quantile(sim, QUANTILES, axis=0)                   # (quantiles, 7)
            wmax = np.quantile(sim.max(axis=1), WEEK_MAX_Q)
            try:
                fc = forecast_week(history)
                failed = ""
            except ValueError as err:                                   # e.g. ARMA did not converge
                fc = None
                failed = str(err)
            for h in range(HORIZON):
                row = {"seed": seed, "origin": origin, "area": area, "category": category, "h": h + 1,
                       "date": future.index[h].date().isoformat(), "dow": future.index[h].day_of_week,
                       "actual": int(future.iloc[h]),
                       "mean28": float(history.iloc[-28:].mean()),
                       "o_mean": float(sim[:, h].mean()), "failed": failed}
                for qq, val in zip(QUANTILES, q[:, h]):
                    row[f"o_q{round(qq * 1000):03d}"] = float(val)
                for qq, val in zip(WEEK_MAX_Q, wmax):
                    row[f"o_wmax{round(qq * 100)}"] = float(val)
                if fc is not None:
                    for col in ("arma", "baseline", "weekday", "arma_raw", "sd"):
                        row[col] = float(fc[col].iloc[h])
                rows.append(row)
    return pd.DataFrame(rows)


def combine() -> Path:
    parts = sorted(WORK.glob("seed_*.csv.gz"))
    data = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    out = RESULTS / "study_forecasts.csv.gz"
    data.to_csv(out, index=False, float_format="%.4f", compression={"method": "gzip", "mtime": 0})
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=len(SEEDS))
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    todo = [s for s in list(SEEDS)[:args.seeds] if not (WORK / f"seed_{s:03d}.csv.gz").exists()]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(run_seed, s): s for s in todo}
        for done, job in enumerate(as_completed(jobs), 1):
            seed = jobs[job]
            job.result().to_csv(WORK / f"seed_{seed:03d}.csv.gz", index=False,
                                compression={"method": "gzip", "mtime": 0})
            print(f"seed {seed} done ({done}/{len(todo)}, {time.time() - t0:.0f} s)", flush=True)
    print("combined:", combine(), f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()

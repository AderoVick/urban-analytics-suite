"""Turn results/study_forecasts.csv.gz into the tables and numbers the paper reports.

    python experiments/summarize.py

Writes results/summary_*.csv and results/key_numbers.json. Every number in the paper,
the brief, the README and the site's research section is read from these files.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT))
from experiments.study import DAYS, ORIGINS, PATHS, SEEDS  # noqa: E402

LEVELS = ["city", "area", "service", "team"]
LEVEL_LABEL = {"city": "City total (1 series)", "area": "Area totals (3)", "service": "Service totals (3)",
               "team": "Area × service teams (9)"}
METHODS = ["arma", "weekday", "baseline", "o_mean"]
Z80, Z95, Z90 = norm.ppf(0.9), norm.ppf(0.975), norm.ppf(0.9)
ZQ = {80: norm.ppf(0.8), 90: norm.ppf(0.9), 95: norm.ppf(0.95)}
APP_WEEK = {"arma": 26.69404296540508, "baseline": 35.57142857142857}   # README's single test week


def level(area: str, category: str) -> str:
    if area == "All" and category == "All":
        return "city"
    if category == "All":
        return "area"
    if area == "All":
        return "service"
    return "team"


def load() -> pd.DataFrame:
    d = pd.read_csv(RESULTS / "study_forecasts.csv.gz", keep_default_na=False, na_values=[""])
    d["level"] = [level(a, c) for a, c in zip(d.area, d.category)]
    d["failed"] = d["failed"].fillna("")
    return d


# ---------------------------------------------------------------- experiment 1
def accuracy(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for lev in LEVELS:
        x = d[d.level == lev]
        base_mae = np.abs(x.baseline - x.actual).mean()
        base_rmse = np.sqrt(((x.baseline - x.actual) ** 2).mean())
        for m in METHODS:
            e = x[m] - x.actual
            rows.append({"level": lev, "method": m, "mae": np.abs(e).mean(), "rmse": np.sqrt((e ** 2).mean()),
                         "bias": e.mean(), "rel_mae": np.abs(e).mean() / base_mae,
                         "rel_rmse": np.sqrt((e ** 2).mean()) / base_rmse, "mean_actual": x.actual.mean(),
                         "n": len(x)})
    return pd.DataFrame(rows)


def by_horizon(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for lev in LEVELS:
        for h, x in d[d.level == lev].groupby("h"):
            for m in METHODS:
                rows.append({"level": lev, "h": h, "method": m, "mae": np.abs(x[m] - x.actual).mean()})
    return pd.DataFrame(rows)


def bottom_up(d: pd.DataFrame) -> pd.DataFrame:
    """Direct forecasts of totals against sums of the nine team forecasts."""
    teams = d[d.level == "team"]
    rows = []
    for lev, keys in [("city", []), ("area", ["area"]), ("service", ["category"])]:
        summed = teams.groupby(["seed", "origin", "h", *keys])["arma"].sum().rename("bu")
        direct = d[d.level == lev].set_index(["seed", "origin", "h", *keys])[["arma", "actual"]]
        j = direct.join(summed)
        rows.append({"level": lev, "mae_direct": np.abs(j.arma - j.actual).mean(),
                     "mae_bottom_up": np.abs(j.bu - j.actual).mean(),
                     "mean_gap": np.abs(j.arma - j.bu).mean()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- experiment 2
def weekly_mae(d: pd.DataFrame) -> pd.DataFrame:
    keys = ["seed", "origin", "area", "category", "level"]
    w = d.assign(**{f"ae_{m}": np.abs(d[m] - d.actual) for m in METHODS}).groupby(keys)[
        [f"ae_{m}" for m in METHODS]].mean()
    return w.reset_index()


def evidence(w: pd.DataFrame, a: str, b: str, ks=(1, 2, 4, 8, 12)) -> pd.DataFrame:
    """How often k weeks of checking agree with the long-run verdict between methods a and b."""
    w = w.assign(diff=w[f"ae_{a}"] - w[f"ae_{b}"])
    truth = np.sign(w.groupby(["area", "category"])["diff"].mean())
    rows = []
    for k in ks:
        agree = []
        for (seed, area, cat), g in w.groupby(["seed", "area", "category"]):
            v = g.sort_values("origin")["diff"].to_numpy()
            if len(v) < k:
                continue
            means = np.convolve(v, np.ones(k) / k, mode="valid")        # every run of k consecutive weeks
            lev = g.level.iloc[0]
            agree += [(lev, np.sign(m) == truth[(area, cat)]) for m in means]
        frame = pd.DataFrame(agree, columns=["level", "agree"])
        rows.append({"pair": f"{a}_vs_{b}", "k": k, "level": "all", "agree": frame.agree.mean(),
                     "n": len(frame)})
        for lev, g in frame.groupby("level"):
            rows.append({"pair": f"{a}_vs_{b}", "k": k, "level": lev, "agree": g.agree.mean(), "n": len(g)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- experiment 3
def intervals(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for lev in LEVELS + ["all"]:
        x = d if lev == "all" else d[d.level == lev]
        for name, lo, hi, nominal in [
            ("arma80", np.maximum(x.arma_raw - Z80 * x.sd, 0), x.arma_raw + Z80 * x.sd, 0.8),
            ("arma95", np.maximum(x.arma_raw - Z95 * x.sd, 0), x.arma_raw + Z95 * x.sd, 0.95),
            ("oracle80", x.o_q100, x.o_q900, 0.8),
            ("oracle95", x.o_q025, x.o_q975, 0.95),
        ]:
            inside = (x.actual >= lo) & (x.actual <= hi)
            rows.append({"level": lev, "interval": name, "nominal": nominal, "coverage": inside.mean(),
                         "width": (hi - lo).mean(), "below": (x.actual < lo).mean(), "above": (x.actual > hi).mean()})
        up = x.arma_raw + Z90 * x.sd
        rows.append({"level": lev, "interval": "arma_upper90", "nominal": 0.9, "coverage": (x.actual <= up).mean(),
                     "width": np.nan, "below": np.nan, "above": (x.actual > up).mean()})
    return pd.DataFrame(rows)


def coverage_by_horizon(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for h, x in d.groupby("h"):
        for name, z, nominal in [("arma80", Z80, 0.8), ("arma95", Z95, 0.95)]:
            lo, hi = np.maximum(x.arma_raw - z * x.sd, 0), x.arma_raw + z * x.sd
            rows.append({"h": h, "interval": name, "coverage": ((x.actual >= lo) & (x.actual <= hi)).mean()})
        for name, lo, hi in [("oracle80", x.o_q100, x.o_q900), ("oracle95", x.o_q025, x.o_q975)]:
            rows.append({"h": h, "interval": name, "coverage": ((x.actual >= lo) & (x.actual <= hi)).mean()})
    return pd.DataFrame(rows)


def capacity_rules(x: pd.DataFrame) -> dict[str, pd.Series]:
    """Daily capacity under each rule, aligned with the rows of x (one week per group)."""
    g = x.groupby(["seed", "origin", "area", "category"])
    js_round = np.floor(x.arma + 0.5)                       # the planner rounds with Math.round
    rules = {
        "default": np.floor(x.mean28 + 0.5),                # planner default: mean of the last 28 days
        "peak_point": js_round.groupby([x.seed, x.origin, x.area, x.category]).transform("max"),
    }
    for q, z in ZQ.items():
        rules[f"peak_q{q}"] = np.ceil(x.arma_raw + z * x.sd).groupby(
            [x.seed, x.origin, x.area, x.category]).transform("max")
    rules["oracle_flat90"] = np.ceil(x.o_wmax90)
    rules["daily_point"] = js_round
    rules["daily_q90"] = np.ceil(x.arma_raw + ZQ[90] * x.sd)
    rules["daily_oracle90"] = np.ceil(x.o_q900)
    del g
    return {k: pd.Series(np.maximum(v, 0), index=x.index) for k, v in rules.items()}


def capacity(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for lev in ["team", "city"]:
        x = d[d.level == lev].sort_values(["seed", "origin", "area", "category", "h"])
        keys = [x.seed, x.origin, x.area, x.category]
        for rule, cap in capacity_rules(x).items():
            excess = np.maximum(x.actual - cap, 0)
            idle = np.maximum(cap - x.actual, 0)
            over = x.actual > cap
            week_over = over.groupby(keys).any()
            # carry-over: unserved requests wait for the next day; spare capacity expires
            backlog = []
            for _, g in pd.DataFrame({"a": x.actual, "c": cap}).groupby(keys, sort=False):
                b = 0.0
                for a, c in zip(g.a, g.c):
                    b = max(0.0, b + a - c)
                backlog.append(b)
            rows.append({"level": lev, "rule": rule, "overload_day": over.mean(), "overload_week": week_over.mean(),
                         "excess_week": excess.groupby(keys).sum().mean(),
                         "capacity_week": cap.groupby(keys).sum().mean(),
                         "demand_week": x.actual.groupby(keys).sum().mean(),
                         "idle_share": idle.sum() / cap.sum(),
                         "capacity_ratio": cap.sum() / x.actual.sum(),
                         "backlog_end": float(np.mean(backlog)),
                         "backlog_week_share": float(np.mean(np.array(backlog) > 0))})
    return pd.DataFrame(rows)


def planner_probability(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Check the overload chance the planner shows: P(count > capacity) from the ARMA forecast and its SD."""
    rows, rel = [], []
    edges = np.array([0, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, 1.0000001])
    for lev in ["team", "city"]:
        x = d[d.level == lev].sort_values(["seed", "origin", "area", "category", "h"])
        keys = [x.seed, x.origin, x.area, x.category]
        caps = capacity_rules(x)
        for rule in ["default", "peak_point", "peak_q90"]:
            cap = caps[rule]
            p = pd.Series(1 - norm.cdf((cap + 0.5 - x.arma) / x.sd.clip(lower=1e-9)), index=x.index)
            over = (x.actual > cap).astype(float)
            rows.append({"level": lev, "rule": rule, "predicted": p.mean(), "observed": over.mean(),
                         "days_predicted": p.groupby(keys).sum().mean(), "days_observed": over.groupby(keys).sum().mean(),
                         "brier": ((p - over) ** 2).mean()})
            b = pd.cut(p, edges, right=False, labels=False)
            for i, g in pd.DataFrame({"p": p, "o": over, "b": b}).groupby("b"):
                rel.append({"level": lev, "rule": rule, "bin": int(i), "lo": edges[int(i)], "predicted": g.p.mean(),
                            "observed": g.o.mean(), "n": len(g)})
    return pd.DataFrame(rows), pd.DataFrame(rel)


# ---------------------------------------------------------------- key numbers
def fmt(x: float, d: int = 2) -> str:
    return f"{x:,.{d}f}".replace("-", "\u2212")


def main() -> None:
    d = load()
    failed = int((d.failed != "").sum() // 7)
    d = d[d.failed == ""].copy()
    acc, hor, bu = accuracy(d), by_horizon(d), bottom_up(d)
    w = weekly_mae(d)
    ev = pd.concat([evidence(w, "arma", "baseline"), evidence(w, "arma", "weekday")], ignore_index=True)
    iv, ch = intervals(d), coverage_by_horizon(d)
    cap = capacity(d)
    pp, rel = planner_probability(d)
    for name, t in [("planner_probability", pp), ("planner_reliability", rel), ("accuracy", acc), ("horizon", hor), ("bottom_up", bu), ("evidence", ev),
                    ("intervals", iv), ("coverage_horizon", ch), ("capacity", cap)]:
        t.to_csv(RESULTS / f"summary_{name}.csv", index=False, float_format="%.6f", lineterminator="\n")

    w[w.level == "city"].to_csv(RESULTS / "weekly_city.csv", index=False, float_format="%.4f", lineterminator="\n")
    k: dict[str, str] = {}
    n_seeds = d.seed.nunique()
    k.update(seeds=str(n_seeds), origins=str(len(ORIGINS)), days=str(DAYS), paths=f"{PATHS:,}",
             weeks_scored=f"{n_seeds * len(ORIGINS):,}", series=str(d.groupby(['area', 'category']).ngroups),
             forecasts_scored=f"{len(d):,}", week_forecasts=f"{len(d) // 7:,}", failed_weeks=str(failed),
             all_seeds=str(len(SEEDS)))
    for _, r in acc.iterrows():
        m = r.method.replace("o_mean", "oracle")
        k[f"mae_{r.level}_{m}"] = fmt(r.mae)
        k[f"rmse_{r.level}_{m}"] = fmt(r.rmse)
        k[f"relmae_{r.level}_{m}"] = fmt(r.rel_mae)
        k[f"bias_{r.level}_{m}"] = fmt(r.bias)
        k[f"pctmae_{r.level}_{m}"] = fmt(100 * r.mae / r.mean_actual, 1)
        k[f"mean_{r.level}"] = fmt(r.mean_actual, 1)
    for _, r in acc[acc.method == "arma"].iterrows():
        oracle = acc[(acc.level == r.level) & (acc.method == "o_mean")].mae.iloc[0]
        base = acc[(acc.level == r.level) & (acc.method == "baseline")].mae.iloc[0]
        k[f"gapclosed_{r.level}"] = fmt(100 * (base - r.mae) / (base - oracle), 0)
        k[f"excessmae_{r.level}"] = fmt(100 * (r.mae / oracle - 1), 1)
    for _, r in bu.iterrows():
        k[f"bu_ratio_{r.level}"] = fmt(r.mae_bottom_up / r.mae_direct, 3)
        k[f"bu_direct_{r.level}"] = fmt(r.mae_direct)
        k[f"bu_sum_{r.level}"] = fmt(r.mae_bottom_up)
        k[f"bu_gap_{r.level}"] = fmt(r.mean_gap)
    for _, r in ev.iterrows():
        k[f"agree_{r.pair}_{r.level}_{r.k}"] = fmt(100 * r.agree, 1)
        k[f"wrong_{r.pair}_{r.level}_{r.k}"] = fmt(100 * (1 - r.agree), 1)
    # long-run verdict per selection, as used for the checks
    lr = w.groupby(["area", "category"])[["ae_arma", "ae_baseline", "ae_weekday"]].mean()
    k["longrun_arma_beats_baseline"] = str(int((lr.ae_arma < lr.ae_baseline).sum()))
    k["longrun_arma_beats_weekday"] = str(int((lr.ae_arma < lr.ae_weekday).sum()))
    # the single week the README reports, placed in the distribution of city weeks
    city = w[w.level == "city"]
    ratio = city.ae_arma / city.ae_baseline
    k["city_ratio_p05"], k["city_ratio_p50"], k["city_ratio_p95"] = (fmt(q) for q in ratio.quantile([.05, .5, .95]))
    k["city_ratio_longrun"] = fmt(city.ae_arma.mean() / city.ae_baseline.mean())
    k["app_week_ratio"] = fmt(APP_WEEK["arma"] / APP_WEEK["baseline"])
    k["app_week_pct"] = fmt(100 * (ratio <= APP_WEEK["arma"] / APP_WEEK["baseline"]).mean(), 0)
    pct = int(k["app_week_pct"])
    suffix = "th" if 10 <= pct % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(pct % 10, "th")
    k["app_week_pct_ord"] = f"{pct}{suffix}"
    k["city_week_mae_arma_p05"], k["city_week_mae_arma_p95"] = (fmt(q) for q in city.ae_arma.quantile([.05, .95]))
    k["city_baseline_wins"] = fmt(100 * (city.ae_baseline < city.ae_arma).mean(), 1)
    team = w[w.level == "team"]
    k["team_baseline_wins"] = fmt(100 * (team.ae_baseline < team.ae_arma).mean(), 1)
    k["team_weekday_wins"] = fmt(100 * (team.ae_weekday < team.ae_arma).mean(), 1)
    for _, r in iv.iterrows():
        k[f"cov_{r.interval}_{r.level}"] = fmt(100 * r.coverage, 1)
        if not np.isnan(r.width):
            k[f"width_{r.interval}_{r.level}"] = fmt(r.width, 1)
            k[f"above_{r.interval}_{r.level}"] = fmt(100 * r.above, 1)
            k[f"below_{r.interval}_{r.level}"] = fmt(100 * r.below, 1)
    for _, r in ch.iterrows():
        k[f"covh_{r.interval}_{r.h}"] = fmt(100 * r.coverage, 1)
    for _, r in cap.iterrows():
        p = f"{r.level}_{r.rule}"
        k[f"oday_{p}"] = fmt(100 * r.overload_day, 1)
        k[f"oweek_{p}"] = fmt(100 * r.overload_week, 1)
        k[f"excess_{p}"] = fmt(r.excess_week, 1)
        k[f"capwk_{p}"] = fmt(r.capacity_week, 0)
        k[f"capratio_{p}"] = fmt(r.capacity_ratio, 2)
        k[f"idle_{p}"] = fmt(100 * r.idle_share, 1)
        k[f"backlog_{p}"] = fmt(r.backlog_end, 1)
        k[f"backlogwk_{p}"] = fmt(100 * r.backlog_week_share, 1)
    for _, r in pp.iterrows():
        p = f"{r.level}_{r.rule}"
        k[f"pp_pred_{p}"] = fmt(100 * r.predicted, 1)
        k[f"pp_obs_{p}"] = fmt(100 * r.observed, 1)
        k[f"pp_dpred_{p}"] = fmt(r.days_predicted, 2)
        k[f"pp_dobs_{p}"] = fmt(r.days_observed, 2)
    # the two-day surge (East Water, days 43-44 of every history: a Tuesday and a Wednesday) lifts two weekday means
    tm = d[d.level == "team"]
    surge = (tm.area == "East") & (tm.category == "Water") & tm.dow.isin([1, 2])
    for m in ("weekday", "arma"):
        k[f"bias_surge_{m}"] = fmt((tm[m] - tm.actual)[surge].mean())
        k[f"bias_other_{m}"] = fmt((tm[m] - tm.actual)[~surge].mean())
    err = tm.arma - tm.actual
    k["bias_surge_share"] = fmt(100 * err[surge].sum() / err.sum(), 0)
    # the oracle's point forecast is the true mean; the true median minimises absolute error
    gaps = []
    for lev in LEVELS:
        x = d[d.level == lev]
        mae_mean, mae_median = np.abs(x.o_mean - x.actual).mean(), np.abs(x.o_q500 - x.actual).mean()
        gaps.append(100 * abs(mae_mean - mae_median) / mae_mean)
    k["oracle_median_maxdiff"] = fmt(max(gaps), 2)
    # the ARMA standard error barely changes over the week
    sdh = d[d.level == "team"].groupby("h").sd.mean()
    k["sd_team_h1"], k["sd_team_h7"] = fmt(sdh.loc[1]), fmt(sdh.loc[7])
    # every forecast week runs Monday to Sunday, so h is also the day of the week
    hp = hor.pivot_table(index=["level", "h"], columns="method", values="mae").reset_index()
    for _, r in hp.iterrows():
        k[f"gainwd_{r.level}_{int(r.h)}"] = fmt(100 * (r.weekday - r.arma) / r.weekday, 1)
    good = rel[(rel.rule == "default") & (rel.n >= 1000)]
    for lev in ("team", "city"):
        g = good[good.level == lev]
        k[f"pp_maxgap_{lev}"] = fmt(100 * (g.predicted - g.observed).abs().max(), 1)
    k["demand_week_team"] = fmt(cap[cap.level == "team"].demand_week.iloc[0], 0)
    k["demand_week_city"] = fmt(cap[cap.level == "city"].demand_week.iloc[0], 0)
    (RESULTS / "key_numbers.json").write_text(json.dumps(k, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(acc.round(3).to_string(), "\n", bu.round(3).to_string(), "\n",
          ev[ev.level.isin(["all", "city", "team"])].round(3).to_string(), "\n",
          iv.round(3).to_string(), "\n", cap.round(3).to_string(), "\n", pp.round(3).to_string(), "\n",
          rel[rel.rule == "default"].round(3).to_string())


if __name__ == "__main__":
    main()

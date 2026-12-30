"""Fill the paper's numbers and tables from the study's outputs.

    python experiments/build_paper.py [--draft]

Reads paper/paper.template.md and results/ (summarize.py writes it), and writes
paper/paper.md, the version people read on GitHub and the one build_site.py turns into
the web page and PDF, and the key-results block of README.md. Every number comes through
a named placeholder, the same ones the website uses, so the paper cannot drift from the
study. Edit the template, not paper.md.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT))
from src.forecast import daily, load_data, scores, evaluate  # noqa: E402
from src.generate import AREAS, PHI, SERVICES, SHOCK_SIZE, SIGMA  # noqa: E402

PAPER_TITLE = ("Good forecasts, overloaded teams: a known-truth evaluation of the forecasts, one-week checks and "
               "capacity rules of a municipal service planner")
SHORT_TITLE = "Good forecasts, overloaded teams"
DATE_ISO, DATE_TEXT = "2026-12-30", "30 December 2026"
NAME = "urban-analytics-suite"
BASE_URL = f"https://aderovick.github.io/{NAME}/"
REPO_URL = f"https://github.com/AderoVick/{NAME}"
MINUS = "\u2212"
METHOD = {"arma": "Weekday means + ARMA(1,1) (planner)", "weekday": "Weekday means only",
          "baseline": "Previous week (planner)", "o_mean": "Oracle (true process)"}
LEVEL = {"team": "Area × service teams (9 series)", "area": "Area totals (3)", "service": "Service totals (3)",
         "city": "City total (1)"}
RULE = {
    "default": ("Flat", "Planner default: mean of the last 28 days"),
    "peak_point": ("Flat", "Largest of the seven point forecasts"),
    "peak_q80": ("Flat", "Largest upper 80% bound (forecast + 0.84 SE)"),
    "peak_q90": ("Flat", "Largest upper 90% bound (forecast + 1.28 SE)"),
    "peak_q95": ("Flat", "Largest upper 95% bound (forecast + 1.64 SE)"),
    "oracle_flat90": ("Flat", "Oracle: 90th percentile of the week's largest count"),
    "daily_point": ("By day", "Each day's point forecast"),
    "daily_q90": ("By day", "Each day's upper 90% bound"),
    "daily_oracle90": ("By day", "Oracle: each day's 90th percentile"),
}


def fill(template: str, values: dict) -> str:
    def sub(m):
        key = m.group(1)
        if key not in values:
            raise KeyError(f"template placeholder {{{{{key}}}}} has no value")
        return str(values[key])

    return re.sub(r"\{\{(\w+)\}\}", sub, template)


def num(x: float, d: int = 2) -> str:
    text = f"{x:,.{d}f}"
    if float(text.replace(",", "")) == 0:
        text = text.lstrip("-")  # no "−0" for values that round to zero
    return text.replace("-", MINUS)


def md_table(header, align, rows) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def table_design() -> str:
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    rows = []
    for service, (base, weekly) in SERVICES.items():
        peak = days[max(range(7), key=lambda i: weekly[i])]
        low = days[min(range(7), key=lambda i: weekly[i])]
        rows.append([service, str(base), f"{peak} ×{weekly[days.index(peak)]:.2f}",
                     f"{low} ×{weekly[days.index(low)]:.2f}"] +
                    [num(scale * base * sum(weekly) / 7, 1) for scale in AREAS.values()])
    head = ["Service", "Base mean", "Busiest day", "Quietest day"] + [f"{a} (×{s:.2f})" for a, s in AREAS.items()]
    return md_table(head, ["---", "---:", "---", "---"] + ["---:"] * len(AREAS), rows)


def table_accuracy(acc: pd.DataFrame) -> str:
    rows = []
    for lev in ("team", "area", "service", "city"):
        for i, m in enumerate(("arma", "weekday", "baseline", "o_mean")):
            r = acc[(acc.level == lev) & (acc.method == m)].iloc[0]
            rows.append([LEVEL[lev] if i == 0 else "", METHOD[m], num(r.mae), num(r.rmse), num(r.rel_mae),
                         num(r.bias)])
    return md_table(["Series", "Method", "MAE", "RMSE", "MAE relative to previous week", "Mean error"],
                    ["---", "---"] + ["---:"] * 4, rows)


def table_evidence(ev: pd.DataFrame) -> str:
    rows = []
    for pair, lab in (("arma_vs_baseline", "ARMA vs previous week"), ("arma_vs_weekday", "ARMA vs weekday means")):
        for lev, ll in (("team", "Teams"), ("city", "City total"), ("all", "All 16 series")):
            s = ev[(ev.pair == pair) & (ev.level == lev)].set_index("k")
            rows.append([lab if lev == "team" else "", ll] + [num(100 * s.agree[k], 1) for k in (1, 2, 4, 8, 12)])
    return md_table(["Comparison", "Series", "1 week", "2 weeks", "4 weeks", "8 weeks", "12 weeks"],
                    ["---", "---"] + ["---:"] * 5, rows)


def table_intervals(iv: pd.DataFrame) -> str:
    rows = []
    for lev in ("team", "area", "service", "city"):
        s = iv[iv.level == lev].set_index("interval")
        rows.append([LEVEL[lev], num(100 * s.coverage["arma80"], 1), num(100 * s.coverage["oracle80"], 1),
                     num(s.width["arma80"], 1), num(100 * s.coverage["arma95"], 1),
                     num(100 * s.coverage["oracle95"], 1), num(s.width["arma95"], 1),
                     num(100 * s.above["arma95"], 1)])
    return md_table(["Series", "80%: ARMA coverage", "80%: oracle", "80%: ARMA width", "95%: ARMA coverage",
                     "95%: oracle", "95%: ARMA width", "Above the 95% range"], ["---"] + ["---:"] * 7, rows)


def table_capacity(cap: pd.DataFrame, level: str) -> str:
    rows = []
    for rule, (kind, lab) in RULE.items():
        r = cap[(cap.level == level) & (cap.rule == rule)].iloc[0]
        rows.append([kind, lab, num(100 * (r.capacity_ratio - 1), 0), num(100 * r.overload_day, 1),
                     num(100 * r.overload_week, 1), num(r.excess_week, 1), num(100 * r.idle_share, 1),
                     num(r.backlog_end, 1)])
    return md_table(["Shape", "Rule", "Capacity above demand (%)", "Days overloaded (%)",
                     "Weeks with an overload (%)", "Excess requests per week", "Idle share of capacity (%)",
                     "Backlog at week end"], ["---", "---"] + ["---:"] * 6, rows)


def table_probability(pp: pd.DataFrame) -> str:
    rows = []
    for lev, ll in (("team", "Teams"), ("city", "City total")):
        for rule in ("default", "peak_point", "peak_q90"):
            r = pp[(pp.level == lev) & (pp.rule == rule)].iloc[0]
            rows.append([ll if rule == "default" else "", RULE[rule][1], num(100 * r.predicted, 1),
                         num(100 * r.observed, 1), num(r.days_predicted, 2), num(r.days_observed, 2),
                         num(r.brier, 3)])
    return md_table(["Series", "Capacity", "Mean overload chance shown (%)", "Days overloaded (%)",
                     "Expected overloaded days per week", "Observed per week", "Brier score"],
                    ["---", "---"] + ["---:"] * 5, rows)


def site_values() -> dict:
    project = json.loads((ROOT / "project.json").read_text(encoding="utf-8"))
    doi = project.get("paperDoi", "")
    return {
        "paper_title": PAPER_TITLE, "short_title": SHORT_TITLE, "date_iso": DATE_ISO, "date_text": DATE_TEXT,
        "date_slash": DATE_ISO.replace("-", "/"), "base_url": BASE_URL, "repo_url": REPO_URL, "paper_doi": doi,
        "doi_line": f"[DOI {doi}](https://doi.org/{doi}) · " if doi else "",
    }


def app_values() -> dict:
    """The planner's own test week and planning week for all areas and services, as the page shows them."""
    series = daily(load_data())
    r = evaluate(series)
    s = scores(r)
    f = r[r.phase == "forecast"]
    cap = int(np.floor(series.iloc[-28:].sum() / 28 + 0.5))            # the planner's default (Math.round)
    point = np.floor(f.arma + 0.5)
    chance = 1 - norm.cdf((cap + 0.5 - f.arma) / f.sd)
    return {"app_mae_arma": num(s["arma"]["mae"]), "app_mae_baseline": num(s["baseline"]["mae"]),
            "app_days": str(len(series)), "app_cap": f"{cap:,}", "app_peak": f"{int(point.max()):,}",
            "app_over_point": str(int((point > cap).sum())), "app_over_expected": num(chance.sum(), 1),
            "app_safe": f"{int(np.ceil(f.arma + 1.2816 * f.sd).max()):,}",
            "app_chance_max": f"{100 * chance.max():.0f}", "app_sd_min": num(f.sd.min(), 1),
            "app_sd_max": num(f.sd.max(), 1)}


def paper_values() -> dict:
    k = json.loads((RESULTS / "key_numbers.json").read_text(encoding="utf-8"))
    v = dict(k)
    v.update(site_values())
    v.update(app_values())
    v.update(phi=f"{PHI:.2f}", sigma=f"{SIGMA:.1f}", shock=str(SHOCK_SIZE),
             effect_sd=num(SIGMA / np.sqrt(1 - PHI ** 2)), phi2=num(PHI ** 2), phi7=num(PHI ** 7))
    acc = pd.read_csv(RESULTS / "summary_accuracy.csv")
    ev = pd.read_csv(RESULTS / "summary_evidence.csv")
    iv = pd.read_csv(RESULTS / "summary_intervals.csv")
    cap = pd.read_csv(RESULTS / "summary_capacity.csv")
    pp = pd.read_csv(RESULTS / "summary_planner_probability.csv")
    v.update(table_design_md=table_design(), table_accuracy_md=table_accuracy(acc),
             table_evidence_md=table_evidence(ev), table_intervals_md=table_intervals(iv),
             table_capacity_team_md=table_capacity(cap, "team"), table_capacity_city_md=table_capacity(cap, "city"),
             table_probability_md=table_probability(pp))
    for key in list(v):
        if isinstance(v[key], str) and v[key].startswith(MINUS):
            v[f"{key}_abs"] = v[key][1:]
    checks(acc, ev, iv, cap)
    for h in (4, 5, 6, 7):
        if abs(float(k[f"gainwd_city_{h}"].replace(MINUS, "-"))) >= 1 or abs(float(k[f"gainwd_team_{h}"].replace(MINUS, "-"))) >= 1:
            raise SystemExit("ARMA changes the error by 1% or more after day 3; revise the abstract and Section 5.1")
    if float(k["oracle_median_maxdiff"]) >= 0.5:
        raise SystemExit("the oracle's median and mean differ in MAE; revise Section 4.2")
    if not 30 <= int(k["bias_surge_share"]) <= 70:
        raise SystemExit("the surge's share of the bias is no longer about half; revise Section 5.1")
    if k["longrun_arma_beats_baseline"] != "16":
        raise SystemExit("ARMA does not beat the previous week for every selection; revise Section 5.2")
    return v


def checks(acc, ev, iv, cap) -> None:
    """Stop the build if a sentence in the paper no longer matches the results."""
    a = acc.set_index(["level", "method"])
    for lev in ("team", "area", "service", "city"):
        if not a.loc[(lev, "arma"), "mae"] < a.loc[(lev, "baseline"), "mae"]:
            raise SystemExit(f"{lev}: ARMA no longer beats the previous week; revise Section 5.1")
        if not a.loc[(lev, "o_mean"), "mae"] <= a.loc[(lev, "arma"), "mae"]:
            raise SystemExit(f"{lev}: the oracle lost to ARMA; check the study")
    e = ev[ev.level == "all"].set_index(["pair", "k"]).agree
    if not e[("arma_vs_baseline", 1)] > e[("arma_vs_weekday", 1)]:
        raise SystemExit("one-week checks: the order of the two comparisons changed; revise Section 5.2")
    c = cap[cap.level == "team"].set_index("rule")
    if not (c.overload_week["default"] > .9 and c.overload_week["peak_point"] > c.overload_week["peak_q90"]):
        raise SystemExit("capacity: the ordering of the rules changed; revise Section 5.4")
    rel = {lev: round(a.loc[(lev, "arma"), "rel_mae"], 2) for lev in ("team", "area", "service", "city")}
    if len(set(rel.values())) != 1:
        raise SystemExit(f"relative MAE differs across levels {rel}; revise Section 5.1")
    if max(a.loc[(lev, "weekday"), "mae"] / a.loc[(lev, "arma"), "mae"] for lev in rel) >= 1.015:
        raise SystemExit("weekday means alone are no longer within 1.5% of ARMA; revise Sections 5.1 and 5.2")
    if not .12 < 1 - e[("arma_vs_baseline", 1)] < .2:
        raise SystemExit("the one-week check is no longer wrong about one week in six; revise Section 5.2")
    if not (c.capacity_ratio["daily_q90"] < c.capacity_ratio["peak_point"]
            and c.overload_day["daily_q90"] < .6 * c.overload_day["peak_point"]):
        raise SystemExit("the 90% bound each day no longer halves overload with less capacity; revise Section 5.4")
    i = iv.set_index(["level", "interval"]).coverage
    if abs(i[("all", "arma95")] - .95) > .02 or abs(i[("all", "arma80")] - .8) > .03:
        raise SystemExit("ARMA intervals are no longer close to nominal; revise Section 5.3")


README_RESULTS = """A known-truth simulation ({{seeds}} synthetic cities × {{origins}} weekly forecasts × {{series}} series, {{forecasts_scored}} daily forecasts per method) scored the planner's two forecasts, weekday means alone and an oracle that knows the true process, and nine ways of setting capacity, against the process that generated the data.

| Series | ARMA: MAE vs previous week | Weekday means only: MAE vs previous week | One week's check names the better of ARMA and previous week | ARMA 80% / 95% range coverage |
|---|---:|---:|---:|---:|
| Area × service teams | {{relmae_team_arma}} | {{relmae_team_weekday}} | {{agree_arma_vs_baseline_team_1}}% | {{cov_arma80_team}}% / {{cov_arma95_team}}% |
| City total | {{relmae_city_arma}} | {{relmae_city_weekday}} | {{agree_arma_vs_baseline_city_1}}% | {{cov_arma80_city}}% / {{cov_arma95_city}}% |

* **The planner's forecast is sound.** Weekday means plus ARMA cut the error of the previous-week forecast by about a quarter at every level, and stayed within {{excessmae_team}}% of the oracle's error for teams.
* **The ARMA term adds little to the weekday means.** Weekday means alone were almost as accurate; a single week's check could not tell the two apart ({{agree_arma_vs_weekday_all_1}}% of one-week checks named the long-run winner, close to a coin toss).
* **The default capacity overloads nearly every week.** Setting capacity to the mean of the last 28 days left a team with at least one overloaded day in {{oweek_team_default}}% of weeks. Covering the largest point forecast cut that to {{oweek_team_peak_point}}%; covering the largest upper 90% bound cut it to {{oweek_team_peak_q90}}%, for {{capratio_team_peak_q90}}× the average demand in capacity.
* **The ranges are slightly narrow but usable.** ARMA's 80% and 95% ranges held the count {{cov_arma80_all}}% and {{cov_arma95_all}}% of the time, falling shortest on busy weekdays. The overload chances they imply matched what happened ({{pp_dpred_team_default}} predicted against {{pp_dobs_team_default}} observed overloaded days per team-week at the default capacity), so the planner now shows each day's chance of overload.

All data are synthetic. The oracle knows the true process and shows the error no method can remove."""


def fill_readme(values: dict) -> None:
    path = ROOT / "README.md"
    text = path.read_text(encoding="utf-8")
    pattern = re.compile(r"(<!-- key-results:start -->).*?(<!-- key-results:end -->)", re.S)
    if not pattern.search(text):
        raise SystemExit("README.md is missing the key-results markers")
    body = fill(README_RESULTS, values)
    text = pattern.sub(lambda m: m.group(1) + "\n" + body + "\n" + m.group(2), text, count=1)
    path.write_text(text, encoding="utf-8", newline="\n")


def main() -> None:
    src = (ROOT / "paper" / "paper.template.md").read_text(encoding="utf-8")
    values = paper_values()
    fill_readme(values)
    out = fill(src, values)
    left = re.findall(r"\{\{\w+\}\}|\[\[CHECK[^\]]*\]\]", out)
    if left and "--draft" not in sys.argv:
        raise SystemExit(f"unfilled placeholders or unchecked claims: {sorted(set(left))}")
    banner = ("<!-- Generated by experiments/build_paper.py from paper/paper.template.md and results/. "
              "Edit the template, not this file. -->\n")
    out = re.sub(r"\A(---\n.*?\n---\n)", lambda m: m.group(1) + banner, out, flags=re.S)
    (ROOT / "paper" / "paper.md").write_text(out, encoding="utf-8", newline="\n")
    body = re.sub(r"\A---\n.*?\n---\n", "", out, flags=re.S)
    body = body.split("## References")[0]
    print("paper/paper.md written,", len(out.split()), "words in all,", len(body.split()), "before the references")


if __name__ == "__main__":
    main()

"""Draw the paper's figures from results/ and the planner's own data.

    python experiments/make_figures.py

Writes figures/fig1_week.png ... fig5_calibration.png. Colours: ARMA blue, previous week
orange, weekday means aqua; the oracle, which knows the true process, is a dashed grey
reference. Text stays in the two ink greys.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.forecast import daily, forecast_week, load_data  # noqa: E402

RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS, REF = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#8a8a8a"
COLOR = {"arma": BLUE, "baseline": ORANGE, "weekday": AQUA, "o_mean": REF}
LABEL = {"arma": "Weekday means + ARMA (planner)", "baseline": "Previous week (planner)",
         "weekday": "Weekday means only", "o_mean": "Oracle (true process)"}
LEVEL = {"team": "Area × service\nteams (9)", "area": "Area totals (3)", "service": "Service totals (3)",
         "city": "City total (1)"}
LW = 1.8
# every forecast week runs Monday to Sunday, so days ahead and day of the week coincide
DAYS = ["Mon\n1", "Tue\n2", "Wed\n3", "Thu\n4", "Fri\n5", "Sat\n6", "Sun\n7"]

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": AXIS, "axes.linewidth": .8, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "legend.fontsize": 8.5, "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "savefig.dpi": 200, "figure.dpi": 100,
})


def save(fig, name: str) -> None:
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / name, bbox_inches="tight", facecolor="white", metadata={"Software": None})
    plt.close(fig)
    print("wrote figures/" + name)


def fig1_week() -> None:
    """The planner's own test week, all areas and services: forecast, intervals and outcome."""
    series = daily(load_data())
    origin = len(series) - 7
    fc = forecast_week(series.iloc[:origin])
    hist = series.iloc[origin - 21:origin]
    actual = series.iloc[origin:]
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    ax.plot(hist.index, hist.values, color=INK, lw=LW, label="Requests (history)")
    for z, a in ((norm.ppf(.975), .13), (norm.ppf(.9), .22)):
        ax.fill_between(fc.date, fc.arma_raw - z * fc.sd, fc.arma_raw + z * fc.sd, color=BLUE, alpha=a, lw=0)
    ax.plot(fc.date, fc.arma, color=BLUE, lw=LW, label=LABEL["arma"] + ", 80% and 95% ranges")
    ax.plot(fc.date, fc.baseline, color=ORANGE, lw=LW, label=LABEL["baseline"])
    ax.plot(actual.index, actual.values, "o", color=INK, ms=5.5, mec="white", mew=1, zorder=5,
            label="Requests in the test week")
    ax.axvline(series.index[origin] - pd.Timedelta(hours=12), color=AXIS, lw=1, ls=(0, (3, 3)))
    ax.text(series.index[origin] - pd.Timedelta(hours=10), ax.get_ylim()[1], " forecast made here",
            color=INK2, fontsize=8, va="top")
    ax.set_ylabel("Requests per day, all areas and services")
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.13), ncol=2)
    save(fig, "fig1_week.png")


def fig2_accuracy() -> None:
    acc = pd.read_csv(RESULTS / "summary_accuracy.csv")
    hor = pd.read_csv(RESULTS / "summary_horizon.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.3), gridspec_kw={"width_ratios": [1.15, 1]})
    levels = ["team", "area", "service", "city"]
    y = np.arange(len(levels))[::-1]
    for i, m in enumerate(["arma", "weekday", "o_mean"]):
        v = [acc[(acc.level == lev) & (acc.method == m)].rel_mae.iloc[0] for lev in levels]
        a.plot(v, y + (i - 1) * .18, "o" if m != "o_mean" else "D", color=COLOR[m], ms=7 if m != "o_mean" else 5.5,
               mec="white", mew=1, label=LABEL[m], ls="none", zorder=3)
    a.axvline(1, color=ORANGE, lw=LW)
    a.text(.993, y[0] + .55, "previous week = 1", color=INK2, fontsize=8, ha="right", va="bottom")
    a.set_yticks(y, [LEVEL[lev] for lev in levels])
    a.set_xlabel("Mean absolute error relative to previous week")
    a.set_title("a  Accuracy by level")
    a.set_ylim(-.6, len(levels) - .25)
    a.grid(axis="y", visible=False)
    for m in ["baseline", "weekday", "arma", "o_mean"]:
        s = hor[(hor.level == "team") & (hor.method == m)]
        b.plot(s.h, s.mae, color=COLOR[m], lw=LW, ls="--" if m == "o_mean" else "-", marker="o", ms=4,
               label=LABEL[m])
    b.set_xticks(range(1, 8), DAYS)
    b.set_xlabel("Day of the forecast week (days ahead)")
    b.set_ylabel("Mean absolute error (requests per day)")
    b.set_title("b  Teams, by day")
    b.set_ylim(bottom=0)
    h, lab = b.get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(.5, .02), ncol=2)
    fig.tight_layout()
    save(fig, "fig2_accuracy.png")


def fig3_evidence() -> None:
    ev = pd.read_csv(RESULTS / "summary_evidence.csv")
    w = pd.read_csv(RESULTS / "weekly_city.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.2))
    for pair, color, lab in [("arma_vs_baseline", ORANGE, "ARMA against previous week"),
                             ("arma_vs_weekday", AQUA, "ARMA against weekday means")]:
        s = ev[(ev.pair == pair) & (ev.level == "all")]
        a.plot(s.k, 100 * s.agree, color=color, lw=LW, marker="o", ms=5, label=lab)
    a.axhline(50, color=AXIS, lw=1, ls=(0, (3, 3)))
    a.text(12, 51, "coin toss", color=INK2, fontsize=8, ha="right", va="bottom")
    a.set_xscale("log", base=2)
    a.set_xticks([1, 2, 4, 8, 12], ["1", "2", "4", "8", "12"])
    a.set_ylim(40, 101)
    a.set_xlabel("Weeks of checking")
    a.set_ylabel("Checks naming the long-run winner (%)")
    a.set_title("a  How often a check picks the better method")
    a.legend(loc="center right", bbox_to_anchor=(1, .52))
    ratio = (w.ae_arma / w.ae_baseline).clip(upper=3)
    counts, _, _ = b.hist(ratio, bins=np.arange(0, 3.01, .1), color=BLUE, alpha=.85, edgecolor="white",
                          linewidth=.8)
    app = float(pd.read_json(RESULTS / "key_numbers.json", typ="series")["app_week_ratio"])
    longrun = w.ae_arma.mean() / w.ae_baseline.mean()
    b.axvline(1, ymax=.66, color=AXIS, lw=1, label="Methods equal (1.00)")
    b.axvline(longrun, ymax=.66, color=INK, lw=1.2, label=f"Long-run ratio ({longrun:.2f})")
    b.axvline(app, ymax=.66, color=INK, lw=1.2, ls=(0, (2, 2)), label=f"Planner's own test week ({app:.2f})")
    b.set_ylim(0, counts.max() * 1.55)  # headroom so the key sits above the bars
    b.legend(loc="upper right", fontsize=8)
    b.set_xlim(0, 2.5)
    b.set_xlabel("One-week MAE, ARMA ÷ previous week (city total)")
    b.set_ylabel("Weeks")
    b.set_title("b  One week's verdict varies widely")
    b.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "fig3_evidence.png")


RULE = {"default": "Planner default\n(4-week mean)", "peak_point": "Peak of point\nforecasts",
        "peak_q80": "Peak 80% bound", "peak_q90": "Peak 90% bound", "peak_q95": "Peak 95% bound",
        "oracle_flat90": "Oracle flat 90%", "daily_point": "Point forecast\neach day",
        "daily_q90": "90% bound\neach day", "daily_oracle90": "Oracle 90%\neach day"}


def fig4_capacity() -> None:
    cap = pd.read_csv(RESULTS / "summary_capacity.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.5), sharey=True)
    both = "Planner default and\npoint forecast each day"
    labels = {  # (rule placing the label, text, offset in points); near-identical points share a label
        "team": [("default", both, (8, -6)), ("peak_point", "Peak of point forecasts", (8, 0)),
                 ("daily_q90", "90% bound each day\n(ARMA ≈ oracle)", (-9, -12)),
                 ("peak_q80", "Peak 80% bound", (8, 0)), ("peak_q90", "Peak 90% bound", (-9, 3)),
                 ("peak_q95", "Peak 95% bound ≈\noracle flat 90%", (-9, -8))],
        "city": [("default", both, (8, -6)), ("peak_point", "Peak of point forecasts", (8, 0)),
                 ("daily_q90", "90% bound each day\n(ARMA ≈ oracle)", (-9, -13)),
                 ("peak_q80", "Peak 80% bound", (8, 0)), ("peak_q90", "Peak 90% bound ≈ oracle flat 90%", (-9, 2)),
                 ("peak_q95", "Peak 95% bound", (8, -3))],
    }
    for ax, lev, title in [(axes[0], "team", "a  Area × service teams"), (axes[1], "city", "b  City total")]:
        s = cap[cap.level == lev].set_index("rule")
        flat = ["peak_point", "peak_q80", "peak_q90", "peak_q95"]
        ax.plot(100 * (s.loc[flat].capacity_ratio - 1), 100 * s.loc[flat].overload_week, color=BLUE, lw=1.2,
                zorder=2)
        ax.plot(100 * (s.loc[["daily_point", "daily_q90"]].capacity_ratio - 1),
                100 * s.loc[["daily_point", "daily_q90"]].overload_week, color=AQUA, lw=1.2, zorder=2)
        for rule, r in s.iterrows():
            if rule == "default":
                style = dict(marker="s", color=ORANGE)
            elif rule.startswith("oracle") or rule.startswith("daily_oracle"):
                style = dict(marker="D", color=REF)
            elif rule.startswith("daily"):
                style = dict(marker="o", color=AQUA)
            else:
                style = dict(marker="o", color=BLUE)
            ax.plot(100 * (r.capacity_ratio - 1), 100 * r.overload_week, ls="none", ms=7.5, mec="white", mew=1,
                    zorder=3, **style)
        for rule, text, (dx, dy) in labels[lev]:
            r = s.loc[rule]
            ax.annotate(text, (100 * (r.capacity_ratio - 1), 100 * r.overload_week), xytext=(dx, dy),
                        textcoords="offset points", fontsize=7.2, color=INK2, va="center",
                        ha="left" if dx > 0 else "right", linespacing=.95)
        ax.set_title(title)
        ax.set_xlabel("Capacity above average demand (%)")
        ax.set_ylim(-3, 105)
        ax.set_xlim(-8, 78 if lev == "team" else 62)
    axes[0].set_ylabel("Weeks with at least one overloaded day (%)")
    handles = [plt.Line2D([], [], ls="none", marker="s", color=ORANGE, ms=7, label="Planner default"),
               plt.Line2D([], [], marker="o", color=BLUE, ms=7, lw=1.2, label="One level all week, from ARMA"),
               plt.Line2D([], [], marker="o", color=AQUA, ms=7, lw=1.2, label="A level for each day, from ARMA"),
               plt.Line2D([], [], ls="none", marker="D", color=REF, ms=6, label="Oracle (true process)")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .02), ncol=2)
    fig.tight_layout()
    save(fig, "fig4_capacity.png")


def fig5_calibration() -> None:
    ch = pd.read_csv(RESULTS / "summary_coverage_horizon.csv")
    rel = pd.read_csv(RESULTS / "summary_planner_reliability.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.3))
    for name, nominal, ls in [("80", .8, "-"), ("95", .95, "-")]:
        s = ch[ch.interval == f"arma{name}"]
        a.plot(s.h, 100 * s.coverage, color=BLUE, lw=LW, ls=ls, marker="o", ms=4.5)
        o = ch[ch.interval == f"oracle{name}"]
        a.plot(o.h, 100 * o.coverage, color=REF, lw=1.4, ls="--")
        a.axhline(100 * nominal, color=AXIS, lw=1.1, ls=(0, (1, 2)))
        a.text(7.15, 100 * nominal, f"{name}%\nrange", color=INK2, fontsize=8, va="center")
    a.set_xticks(range(1, 8), DAYS)
    a.set_xlim(.7, 7.9)
    a.set_xlabel("Day of the forecast week (days ahead)")
    a.set_ylabel("Counts inside the range (%)")
    a.set_title("a  Range coverage, all series")
    a.legend(handles=[plt.Line2D([], [], color=BLUE, lw=LW, marker="o", ms=4.5, label="Weekday means + ARMA"),
                      plt.Line2D([], [], color=REF, lw=1.4, ls="--", label="Oracle (true process)")],
             loc="center left", bbox_to_anchor=(0, .58))
    b.plot([0, 1], [0, 1], color=AXIS, lw=1, ls=(0, (3, 3)))
    for lev, color, marker, lab in [("team", BLUE, "o", "Teams"), ("city", INK2, "s", "City total")]:
        s = rel[(rel.level == lev) & (rel.rule == "default") & (rel.n >= 20)]
        b.plot(s.predicted, s.observed, color=color, lw=1.4 if lev == "team" else 1, marker=marker,
               ms=6 if lev == "team" else 5, mec="white", mew=.8, label=lab)
    b.set_xlim(0, 1)
    b.set_ylim(0, 1)
    b.set_xlabel("Overload chance the planner would show")
    b.set_ylabel("Share of days overloaded")
    b.set_title("b  Overload chance at the default capacity")
    b.set_aspect("equal")
    b.legend(loc="upper left")
    fig.tight_layout()
    save(fig, "fig5_calibration.png")


def main() -> None:
    fig1_week()
    fig2_accuracy()
    fig3_evidence()
    fig4_capacity()
    fig5_calibration()


if __name__ == "__main__":
    main()

"""Rebuild the fictional service log without calling a data provider.

``records()`` yields the bundled 84-day panel in ``data/requests.csv``. ``simulate()``
runs the same process for any seed and length and also returns the hidden truth
(each cell's expected count and the shared service effects), which the research study
in ``experiments/`` uses to score forecasts against known values.
"""
from csv import writer
from datetime import date, timedelta
from pathlib import Path
from random import Random

DATA = Path(__file__).resolve().parents[1] / "data" / "requests.csv"
SEED = 20250106
START = date(2025, 1, 6)  # a Monday
DAYS = 84
AREAS = {"Central": 1.35, "East": 1.05, "West": 0.82}
SERVICES = {
    # Mean requests on a typical workday, followed by Monday to Sunday factors.
    "Waste": (37, [1.25, 0.95, 1.05, 1, 1.15, 0.65, 0.55]),
    "Water": (24, [1.05, 1.10, 1, 1, 0.95, 0.85, 0.80]),
    "Roads": (17, [1.35, 1.10, 0.95, 1.05, 1, 0.45, 0.35]),
}
# Each service has a citywide effect that follows an AR(1) process and is shared by all areas.
PHI, SIGMA = 0.68, 1.8
# A two-day interruption creates a local spike in demand.
SHOCK_AREA, SHOCK_SERVICE, SHOCK_DAYS, SHOCK_SIZE = "East", "Water", (43, 44), 24


def simulate(seed: int = SEED, days: int = DAYS, start: date = START):
    """Yield (date, area, category, count, expected, effect) for each day and group.

    ``expected`` is the mean the count is drawn around and ``effect`` the service's
    shared effect on that day. With the default arguments the counts are exactly those
    of ``records()``.
    """
    rng = Random(seed)
    effects = {category: 0.0 for category in SERVICES}
    for day in range(days):
        current = start + timedelta(days=day)
        for category in SERVICES:
            effects[category] = PHI * effects[category] + rng.gauss(0, SIGMA)
        for area, scale in AREAS.items():
            for category, (base, weekly) in SERVICES.items():
                average = scale * (base * weekly[current.weekday()] + effects[category])
                if area == SHOCK_AREA and category == SHOCK_SERVICE and day in SHOCK_DAYS:
                    average += SHOCK_SIZE
                count = max(0, round(rng.gauss(average, max(average, 1) ** 0.5)))
                yield current.isoformat(), area, category, count, average, effects[category]


def records():
    for row in simulate():
        yield row[:4]


if __name__ == "__main__":
    with DATA.open("w", encoding="utf-8", newline="") as out:
        csv = writer(out, lineterminator="\n")
        csv.writerow(["date", "area", "category", "count"])
        csv.writerows(records())

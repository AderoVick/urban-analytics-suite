"""Rebuild the fictional service log without calling a data provider."""
from csv import writer
from datetime import date, timedelta
from pathlib import Path
from random import Random

DATA = Path(__file__).resolve().parents[1] / "data" / "requests.csv"
AREAS = {"Central": 1.35, "East": 1.05, "West": 0.82}
SERVICES = {
    # Mean requests on a typical workday, followed by Monday to Sunday factors.
    "Waste": (37, [1.25, 0.95, 1.05, 1, 1.15, 0.65, 0.55]),
    "Water": (24, [1.05, 1.10, 1, 1, 0.95, 0.85, 0.80]),
    "Roads": (17, [1.35, 1.10, 0.95, 1.05, 1, 0.45, 0.35]),
}


def records():
    rng = Random(20250106)
    effects = {category: 0.0 for category in SERVICES}
    for day in range(84):
        current = date(2025, 1, 6) + timedelta(days=day)
        for category in SERVICES:
            effects[category] = 0.68 * effects[category] + rng.gauss(0, 1.8)
        for area, scale in AREAS.items():
            for category, (base, weekly) in SERVICES.items():
                average = scale * (base * weekly[current.weekday()] + effects[category])
                # A two-day interruption creates a local spike in demand.
                if area == "East" and category == "Water" and day in (43, 44):
                    average += 24
                count = max(0, round(rng.gauss(average, max(average, 1) ** 0.5)))
                yield current.isoformat(), area, category, count


if __name__ == "__main__":
    with DATA.open("w", encoding="utf-8", newline="") as out:
        csv = writer(out, lineterminator="\n")
        csv.writerow(["date", "area", "category", "count"])
        csv.writerows(records())

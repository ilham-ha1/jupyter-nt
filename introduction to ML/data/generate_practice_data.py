"""Regenerate the two synthetic project datasets without downloading any data."""

from pathlib import Path
from datetime import date, timedelta
import csv
import math
import random

DATA = Path(__file__).resolve().parent


def write_csv(name, rows):
    with (DATA / name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def make_passengers():
    rng = random.Random(42)
    rows = []
    for passenger_id in range(800):
        ticket_class = rng.choices([1, 2, 3], weights=[0.2, 0.25, 0.55])[0]
        sex = rng.choice(["female", "male"])
        age = max(1, min(80, rng.gauss(31, 15)))
        family_size = rng.choices([1, 2, 3, 4, 5], weights=[0.4, 0.3, 0.17, 0.09, 0.04])[0]
        fare = max(5, (4 - ticket_class) * 24 + rng.gauss(0, 10))
        logit = -0.8 + 1.6 * (sex == "female") - 0.55 * (ticket_class - 1)
        logit += 0.7 * (age < 12) - 0.012 * age - 0.12 * (family_size > 3)
        survived = int(rng.random() < 1 / (1 + math.exp(-logit)))
        rows.append({
            "passenger_id": passenger_id,
            "ticket_class": ticket_class,
            "sex": sex,
            "age": "" if rng.random() < 0.07 else round(age, 1),
            "family_size": family_size,
            "fare": "" if rng.random() < 0.03 else round(fare, 2),
            "port": rng.choice(["north", "south", "east"]),
            "survived": survived,
        })
    return rows


def make_weather():
    rng = random.Random(97)
    rows = []
    for day in range(420):
        for station, offset in [("coastal", 1.5), ("urban", 0.5), ("hill", -3.0)]:
            season = math.sin(2 * math.pi * day / 365)
            temperature = 25 + offset + 3 * season + rng.gauss(0, 1.2)
            humidity = max(25, min(100, 65 - 6 * season + rng.gauss(0, 12)))
            pressure = 1012 + rng.gauss(0, 6)
            wind = max(0, rng.gauss(12, 5))
            cloud = max(0, min(1, (humidity - 35) / 70 + rng.gauss(0, 0.15)))
            rain_today = max(0, rng.gauss((humidity - 60) / 4, 3))
            logit = -2.2 + 0.055 * (humidity - 55) - 0.10 * (pressure - 1012)
            logit += 1.3 * cloud + 0.05 * rain_today + 0.15 * (station == "coastal")
            rain_tomorrow = int(rng.random() < 1 / (1 + math.exp(-logit)))
            rows.append({
                "date": (date(2024, 1, 1) + timedelta(days=day)).isoformat(),
                "station": station,
                "temperature_c": round(temperature, 2),
                "humidity_pct": "" if rng.random() < 0.025 else round(humidity, 2),
                "pressure_hpa": "" if rng.random() < 0.015 else round(pressure, 2),
                "wind_kmh": round(wind, 2),
                "cloud_fraction": round(cloud, 3),
                "rain_today_mm": round(rain_today, 2),
                "rain_tomorrow": rain_tomorrow,
            })
    return rows


if __name__ == "__main__":
    write_csv("passenger_survival_practice.csv", make_passengers())
    write_csv("weather_practice.csv", make_weather())
    print("Generated 800 synthetic passenger records and 1,260 synthetic station-day records.")

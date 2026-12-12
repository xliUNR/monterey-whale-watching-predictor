"""Forecast daily Monterey Bay Whale Watch sightings by species."""
import argparse
import calendar
import csv
from datetime import date
from pathlib import Path
import re

import cupy as cp
from cupyx.scipy.special import expit


DATA = Path(__file__).resolve().parent / "data"
MODEL_NAMES = ("Monthly baseline", "Seasonal logistic regression")


def normalize_species(label):
    """Canonicalize spelling variants without splitting combined labels."""
    name = re.sub(r"\s*\([^)]*\)", "", label.casefold())
    name = " ".join(name.replace("’", "'").split())
    name = re.sub(r"\b(orca|whale|dolphin|porpoise|seal|shark)s\b", r"\1", name)
    if name == "killer whale":
        return "orca"
    return name


def daily_species(data_dir):
    """Map eligible dates to sets of animal labels reported on those dates."""
    reports = {}
    animals_by_day = {}
    with (data_dir / "reports.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if row["status"] != "sightings_reported" or not row["year"]:
                continue
            year = int(row["year"])
            if year < 2022:
                continue
            day = date(year, int(row["month"]), int(row["day"]))
            reports[row["report_id"]] = day
            animals_by_day.setdefault(day, set())

    with (data_dir / "sightings.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            day = reports.get(row["report_id"])
            if day is not None:
                name = normalize_species(row["animal_label"])
                if name:
                    animals_by_day[day].add(name)
    return animals_by_day


def available_species(animals_by_day):
    """Return the normalized animal labels supported by the dataset."""
    return sorted({name for names in animals_by_day.values() for name in names})


def daily_outcomes(data_dir, species="orca"):
    """Build one date and binary sighting outcome per eligible day."""
    name = normalize_species(species)
    animals_by_day = daily_species(data_dir)
    if name not in available_species(animals_by_day):
        raise ValueError(f"Unknown species {species!r}. Use --list-species to see available labels.")
    return sorted((day, name in names) for day, names in animals_by_day.items())


def season_features(days):
    phase = cp.asarray(
        [(day - date(day.year, 1, 1)).days / (365 + calendar.isleap(day.year))
         for day in days],
        dtype=cp.float64,
    ) * (2 * cp.pi)
    return cp.column_stack((cp.ones_like(phase), cp.sin(phase), cp.cos(phase)))


def months_of(days):
    return cp.asarray([day.month - 1 for day in days], dtype=cp.int32)


def fit_models(records):
    days, outcomes = zip(*records)
    y = cp.asarray(outcomes, dtype=cp.float64)
    months = months_of(days)

    # Add one sighting and one non-sighting to each month.
    monthly = (cp.bincount(months, weights=y, minlength=12) + 1) / (
        cp.bincount(months, minlength=12) + 2
    )

    # Newton iterations for binomial log loss with an L2 penalty of 1
    # on the seasonal coefficients. Leave the intercept unpenalized.
    x = season_features(days)
    positives = y.sum()
    coefficients = cp.zeros(3, dtype=cp.float64)
    coefficients[0] = cp.log((positives + 0.5) / (len(days) - positives + 0.5))
    penalty = cp.asarray([0.0, 1.0, 1.0])
    if 0 < positives.item() < len(days):
        for _ in range(50):
            probabilities = expit(x @ coefficients)
            gradient = x.T @ (probabilities - y) + penalty * coefficients
            curvature = probabilities * (1 - probabilities)
            hessian = x.T @ (x * curvature[:, None]) + cp.diag(penalty)
            step = cp.linalg.solve(hessian, gradient)
            coefficients -= step
            if cp.max(cp.abs(step)).item() < 1e-9:
                break
        else:
            raise RuntimeError("Seasonal logistic regression did not converge.")
    return monthly, coefficients


def predict(models, days):
    """Return monthly and logistic CuPy arrays in the supplied date order."""
    days = list(days)
    monthly, coefficients = models
    return monthly[months_of(days)], expit(season_features(days) @ coefficients)


def brier_scores(models, records):
    days, outcomes = zip(*records)
    y = cp.asarray(outcomes, dtype=cp.float64)
    return [cp.mean((probability - y) ** 2).item() for probability in predict(models, days)]


def compare(records, show_scores):
    training = [(day, seen) for day, seen in records if day.year <= 2024]
    validation = [(day, seen) for day, seen in records if day.year == 2025]
    test = [(day, seen) for day, seen in records if day.year == 2026]
    if not (training and validation and test):
        raise ValueError("Need eligible days in 2022-2024, 2025, and 2026.")
    validation_scores = brier_scores(fit_models(training), validation)
    selected = min(range(len(MODEL_NAMES)), key=validation_scores.__getitem__)
    if show_scores:
        test_scores = brier_scores(fit_models(training + validation), test)
        print("Brier score (lower is better)")
        print(f"{'Model':<30} {'2025 validation':>16} {'2026 test':>12}")
        for name, valid, held_out in zip(MODEL_NAMES, validation_scores, test_scores):
            print(f"{name:<30} {valid:>16.6f} {held_out:>12.6f}")
        print(f"Eligible days: {len(training)} training, {len(validation)} validation, "
              f"{len(test)} test (reports through {test[-1][0]}).")
        print(f"Default model: {MODEL_NAMES[selected]} (selected on 2025).")
    return selected


def parse_date(value):
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError("Enter a date as YYYY-MM-DD.")
    return date.fromisoformat(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("date", nargs="?", help="forecast date as YYYY-MM-DD")
    parser.add_argument("--evaluate", action="store_true", help="show held-out Brier scores")
    parser.add_argument("--species", default="orca", help="animal label (default: orca)")
    parser.add_argument("--list-species", action="store_true", help="show available animal labels")
    args = parser.parse_args()
    try:
        if args.list_species:
            print("\n".join(available_species(daily_species(DATA))))
            return
        target = parse_date(args.date) if args.date is not None else None
        if target is None and not args.evaluate:
            target = parse_date(input("Enter a date (YYYY-MM-DD): ").strip())
        records = daily_outcomes(DATA, args.species)
        selected = compare(records, show_scores=args.evaluate)
        if target is not None:
            predictions = predict(fit_models(records), [target])
            print(f"{target} | Estimated chance of a reported sighting on an operating day ({normalize_species(args.species)})")
            for index, (name, probability) in enumerate(zip(MODEL_NAMES, predictions)):
                default = " (selected)" if index == selected else ""
                print(f"  {name}{default}: {probability.item():.1%}")
    except (EOFError, OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()

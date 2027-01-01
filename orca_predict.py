"""Forecast daily Monterey Bay Whale Watch sightings by species."""
import argparse
import calendar
import csv
from datetime import date, timedelta
from pathlib import Path
import re

import numpy as np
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

    return monthly, fit_logistic(season_features(days), y)


def fit_logistic(x, y):
    """Newton iterations with unit L2 penalty except on the first (bias) column."""
    positives = y.sum()
    coefficients = cp.zeros(x.shape[1], dtype=cp.float64)
    coefficients[0] = cp.log((positives + 0.5) / (len(y) - positives + 0.5))
    penalty = cp.ones_like(coefficients)
    penalty[0] = 0
    if 0 < positives.item() < len(y):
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
            raise RuntimeError("Logistic regression did not converge.")
    return coefficients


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


def compare_recent(records, species, target, show_scores):
    from recent_features import boosted_predictions, daily_ocean, feature_row

    reports = daily_species(DATA)
    ocean = daily_ocean(DATA / "mbari" / "m1")
    features = {day: feature_row(day, species, reports, ocean) for day in reports}
    names = (*MODEL_NAMES, "XGBoost + sightings + M1", "XGBoost + sightings only")
    if show_scores:
        for year in (2025, 2026):
            train = [(day, seen) for day, seen in records if day.year < year]
            held_out = [(day, seen) for day, seen in records if day.year == year]
            if not train or not held_out:
                raise ValueError(f"Need both training and evaluation dates for {year}.")
            days, labels = zip(*held_out)
            y = np.asarray(labels, dtype=float)
            baseline, logistic = predict(fit_models(train), days)
            estimates = [
                baseline.get(), logistic.get(),
                boosted_predictions(train, days, features),
                boosted_predictions(train, days, features, include_ocean=False),
            ]
            print_scores(f"{year} through {days[-1]}", y, dict(zip(names, estimates)))
    if target is None:
        return

    training = [(day, seen) for day, seen in records if day < target]
    if not training:
        raise ValueError("No training reports before this date.")
    features[target] = feature_row(target, species, reports, ocean)
    monthly, logistic = predict(fit_models(training), [target])
    print(f"{target} | Daily reported sighting probability ({species})")
    print(f"  Monthly baseline: {monthly.item():.1%}")
    print(f"  Seasonal logistic regression: {logistic.item():.1%}")
    if target > max(ocean[0]) + timedelta(days=1) or target > max(reports) + timedelta(days=7):
        print("  XGBoost unavailable. Refresh M1 and sightings data for this forecast date.")
        return
    if np.isnan(features[target]).any():
        print("  Some recent inputs are missing. XGBoost uses learned defaults for them.")
    probability = boosted_predictions(training, [target], features)[0]
    print(f"  XGBoost + sightings + M1: {probability:.1%}")


def matched_predictions(train, days, blocks):
    """Use exactly the same feature matrices for both learners within each fold."""
    from recent_features import fit_boosted, prepare_block

    train_days, labels = zip(*train)
    x = season_features(train_days).get()
    test = season_features(days).get()
    baseline, seasonal = predict(fit_models(train), days)
    estimates = {"Monthly baseline": baseline.get()}
    for index, name in enumerate(("Season", "Season + sightings", "Season + sightings + M1")):
        if index:
            a, b = prepare_block(
                np.asarray([blocks[d][index - 1] for d in train_days], dtype=float),
                np.asarray([blocks[d][index - 1] for d in days], dtype=float),
            )
            x = np.column_stack((x, a))
            test = np.column_stack((test, b))
            coef = fit_logistic(cp.asarray(x), cp.asarray(labels, dtype=cp.float64))
            logistic = expit(cp.asarray(test) @ coef)
        else:
            logistic = seasonal
        estimates[f"{name} / logistic"] = logistic.get()
        estimates[f"{name} / XGBoost"] = fit_boosted(x, labels, test)
    return estimates


def print_scores(title, y, estimates):
    print(f"\n{title} | {len(y)} days | observed {y.mean():.1%}")
    print(f"{'Model':<36} {'Brier':>10} {'Log loss':>10} {'Mean forecast':>15}")
    for name, values in estimates.items():
        p = np.clip(values.astype(float), 1e-12, 1 - 1e-12)
        brier = np.mean((values - y) ** 2)
        loss = -np.mean(y * np.log(p) + (1 - y) * np.log1p(-p))
        print(f"{name:<36} {brier:>10.6f} {loss:>10.6f} {p.mean():>14.1%}")


def compare_features(records, species):
    from recent_features import daily_ocean, feature_blocks

    years = sorted({day.year for day, _ in records})
    if len(years) < 2:
        raise ValueError("Need at least two years of reports.")
    reports = daily_species(DATA)
    ocean = daily_ocean(DATA / "mbari" / "m1")
    blocks = {d: feature_blocks(d, species, reports, ocean) for d, _ in records}
    outcomes, folds = [], []
    print(f"Annual walk-forward comparison for {species}")
    for year in years[1:]:
        train = [(d, seen) for d, seen in records if d.year < year]
        days, labels = zip(*[(d, seen) for d, seen in records if d.year == year])
        y = np.asarray(labels, dtype=float)
        estimates = matched_predictions(train, days, blocks)
        print_scores(f"{year} through {days[-1]}", y, estimates)
        outcomes.append(y)
        folds.append(estimates)
    pooled = {key: np.concatenate([fold[key] for fold in folds]) for key in folds[0]}
    print_scores("All evaluation days", np.concatenate(outcomes), pooled)


def parse_date(value):
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError("Enter a date as YYYY-MM-DD.")
    return date.fromisoformat(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("date", nargs="?", help="forecast date as YYYY-MM-DD")
    parser.add_argument("--evaluate", action="store_true", help="show held-out Brier scores")
    parser.add_argument("--compare-features", action="store_true",
                        help="backtest logistic regression and XGBoost with matched inputs")
    parser.add_argument("--species", default="orca", help="animal label (default: orca)")
    parser.add_argument("--list-species", action="store_true", help="show available animal labels")
    parser.add_argument("--xgboost", action="store_true",
                        help="include prior-day M1 and recent reports in a short-range forecast")
    args = parser.parse_args()
    try:
        if args.list_species:
            print("\n".join(available_species(daily_species(DATA))))
            return
        target = parse_date(args.date) if args.date is not None else None
        if args.compare_features and (target or args.xgboost):
            parser.error("Use --compare-features separately from date forecasts and --xgboost.")
        if target is None and not (args.evaluate or args.compare_features):
            target = parse_date(input("Enter a date (YYYY-MM-DD): ").strip())
        records = daily_outcomes(DATA, args.species)
        if args.compare_features:
            compare_features(records, normalize_species(args.species))
            return
        if args.xgboost:
            compare_recent(records, normalize_species(args.species), target, args.evaluate)
            return
        selected = compare(records, show_scores=args.evaluate)
        if target is not None:
            predictions = predict(fit_models(records), [target])
            print(f"{target} | Estimated chance of a reported sighting on an operating day ({normalize_species(args.species)})")
            for index, (name, probability) in enumerate(zip(MODEL_NAMES, predictions)):
                default = " (selected)" if index == selected else ""
                print(f"  {name}{default}: {probability.item():.1%}")
    except (EOFError, ImportError, OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()

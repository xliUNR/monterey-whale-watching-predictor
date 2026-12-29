"""Prior-day M1 and recent sighting features for short-range forecasts."""
import csv
from collections import defaultdict
from datetime import datetime, timedelta
from math import nan
from statistics import fmean
from zoneinfo import ZoneInfo

import numpy as np
import xgboost as xgb


def daily_ocean(directory):
    """Average valid one-meter observations by hour, then by Monterey day."""
    zone = ZoneInfo("America/Los_Angeles")
    files = sorted(directory.glob("*.csv"))
    if not files:
        raise ValueError(f"No M1 observations found under {directory}")
    temperature = defaultdict(lambda: defaultdict(list))
    salinity = defaultdict(lambda: defaultdict(list))
    for path in files:
        with path.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.reader(source)
            header = next(reader)
            next(reader)  # ERDDAP units
            depth = header.index("z")
            time = header.index("time")
            temp = header.index("sea_water_temperature")
            salt = header.index("sea_water_practical_salinity")
            temp_qc = header.index("sea_water_temperature_qc_agg")
            salt_qc = header.index("sea_water_practical_salinity_qc_agg")
            for row in reader:
                if float(row[depth]) != -1:
                    continue
                timestamp = datetime.fromisoformat(row[time]).astimezone(zone)
                day, hour = timestamp.date(), timestamp.hour
                if row[temp_qc] == "1" and 0 < float(row[temp]) < 30:
                    temperature[day][hour].append(float(row[temp]))
                if row[salt_qc] == "1" and 0 < float(row[salt]) < 45:
                    salinity[day][hour].append(float(row[salt]))

    def means(series):
        return {day: fmean(fmean(samples) for samples in hours.values())
                for day, hours in series.items() if len(hours) >= 18}

    daily_temp = means(temperature)
    if not daily_temp:
        raise ValueError("No M1 days with 18 hours of valid one-meter temperatures.")
    return daily_temp, means(salinity)


def feature_blocks(day, species, reports, ocean):
    """Use only calendar days strictly before the prediction date."""
    previous = day - timedelta(days=1)
    week = [reports[day - timedelta(days=i)] for i in range(1, 8)
            if day - timedelta(days=i) in reports]
    yesterday = float(species in reports[previous]) if previous in reports else nan
    features = [yesterday, len(week)]
    for animal in dict.fromkeys([species, "gray whale", "humpback whale"]):
        features.append(sum(animal in names for names in week) / len(week) if week else nan)
    temperatures, salinities = ocean
    temp = temperatures.get(previous, nan)
    week_ago = temperatures.get(previous - timedelta(days=7), nan)
    return features, [temp, temp - week_ago, salinities.get(previous, nan)]


def feature_row(day, species, reports, ocean):
    recent, buoy = feature_blocks(day, species, reports, ocean)
    return [day.month, day.timetuple().tm_yday] + recent + buoy


def prepare_block(train, test):
    """Scale observed values using training days only. Flag missing inputs."""
    valid = np.isfinite(train)
    means = np.where(valid, train, 0).sum(axis=0) / valid.sum(axis=0).clip(min=1)
    centered = np.where(valid, train - means, 0)
    scale = np.sqrt((centered ** 2).sum(axis=0) / valid.sum(axis=0).clip(min=1))
    scale[scale < 1e-10] = 1

    def transform(values):
        missing = ~np.isfinite(values)
        return np.column_stack((np.where(missing, 0, (values - means) / scale), missing))

    return transform(train), transform(test)


def boosted_predictions(training, days, features, *, include_ocean=True):
    """Fit shallow CPU trees and return probabilities in the requested order."""
    train_days, labels = zip(*training)
    def matrix(dates):
        rows = np.asarray([features[day] for day in dates], dtype=np.float32)
        return rows if include_ocean else rows[:, :-3]

    return fit_boosted(matrix(train_days), labels, matrix(days))


def fit_boosted(train, labels, test):
    if len(set(labels)) == 1:
        return np.full(len(test), (sum(labels) + 1) / (len(labels) + 2))

    inputs = xgb.DMatrix(train, nthread=2)
    inputs.set_label(np.asarray(labels, dtype=np.float32))
    params = {
        "objective": "binary:logistic",
        "tree_method": "hist",
        "max_depth": 2,
        "eta": 0.05,
        "min_child_weight": 5,
        "lambda": 5,
        "seed": 42,
        "nthread": 2,
    }
    model = xgb.train(params, inputs, num_boost_round=60)
    return model.predict(xgb.DMatrix(test, nthread=2))

# Monterey Bay orca sighting predictor

Estimate the chance that Monterey Bay Whale Watch reports at least one orca on an operating day. The calendar models use historical sighting rates. The optional short-range model adds recent reports and buoy measurements. It describes the day across reports from the operator.

## Why logistic regression?

For next-day orca forecasts, we recommend **logistic regression with seasonality and recent sightings**. It had the lowest average error across 1,188 evaluation days and can run without buoy data. See the [model comparison and reasoning](MODEL_CHOICE.md) for the results and how this recommendation differs from the current CLI default.

## Run on Windows

From the repository directory, use the local Python environment if it is already set up. Otherwise, create one with Python 3.12 and install CuPy for your CUDA version. This example uses CUDA 13 and includes the CUDA libraries.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install "cupy-cuda13x[ctk]==14.2.0"
```

Set the CUDA and CuPy caches to the writable local environment, then run the date prompt, pass a date directly, or run the held-out comparison.

```powershell
$env:CUPY_CACHE_DIR = Join-Path (Resolve-Path .venv) 'cupy-cache'
$env:CUDA_CACHE_PATH = Join-Path (Resolve-Path .venv) 'cuda-cache'
.\.venv\Scripts\python.exe orca_predict.py
.\.venv\Scripts\python.exe orca_predict.py 2027-09-07
.\.venv\Scripts\python.exe orca_predict.py --evaluate
```

## Forecast other species

Pass an animal label with `--species` and use `--list-species` to see the available labels.

```powershell
.\.venv\Scripts\python.exe orca_predict.py 2027-09-07 --species "Humpback Whales"
.\.venv\Scripts\python.exe orca_predict.py --evaluate --species "Gray Whale"
.\.venv\Scripts\python.exe orca_predict.py --list-species
```

The CLI defaults to orca and compares the models separately for each requested animal. Common singular and plural labels, capitalization, and straight or curly apostrophes are normalized. Combined labels remain separate from the individual species they mention.

For a dashboard, fit once for the selected species, then predict all the dates you want to plot. Both returned arrays contain probabilities from 0 to 1 in the same order as the input dates.

```python
from datetime import date, timedelta

from orca_predict import DATA, daily_outcomes, fit_models, predict

species = "humpback whale"
year = 2027
start = date(year, 1, 1)
num_days = (date(year + 1, 1, 1) - start).days
days = [start + timedelta(days=offset) for offset in range(num_days)]

models = fit_models(daily_outcomes(DATA, species))
monthly, logistic = predict(models, days)

# Transfer the CuPy arrays to the CPU for a plotting library.
monthly_percent = (100 * monthly).get()
logistic_percent = (100 * logistic).get()
```


## Short-range forecasts with XGBoost

Use the local M1 extracts under `data/mbari/m1/*.csv` and the two sightings CSVs. Install these extra dependencies in a fresh environment after the CuPy setup above. The existing local project environment already has them.

```powershell
.\.venv\Scripts\python.exe -m pip install xgboost==3.4.1 scipy tzdata
.\.venv\Scripts\python.exe orca_predict.py --xgboost --evaluate
.\.venv\Scripts\python.exe orca_predict.py --xgboost 2026-12-08 --species orca
```

The trees start with month and day of year. They use yesterday's target sighting status, the number of reporting days in the previous seven calendar days, and the fraction of those days reporting the target, gray whales and humpbacks. Unknown days stay out of the fractions. For example, two orca sightings on separate days among four reporting days give a rate of 0.5.

[Feature preparation](recent_features.py) converts M1 timestamps to Monterey time and selects the one-meter sensor. It keeps passing quality flags and applies broad plausibility filters (temperature between 0 and 30 °C, practical salinity between 0 and 45). Each daily mean weights sampled hours equally and requires 18 distinct local hours. The model uses yesterday's temperature and salinity and the change in temperature from seven days earlier. Missing values follow a branch learned by each tree. The CLI falls back to calendar forecasts when the requested date exceeds the available temperature or recent reporting window.

The CPU model fits 60 shallow trees of depth two with a learning rate of 0.05. Each tree adjusts the previous estimate to reduce binary log loss. The comparison also trains the same trees without the three ocean features to measure their contribution.

### Feature engineering and a fair model comparison

Feature engineering turns raw observations into inputs a model can use. Think of a
function that runs each morning and returns one row for the forecast date. Suppose
five of the past seven days had reports, two mentioned orcas, and yesterday had
no report. The row includes these values.

```python
reported_days_7d = 5
orca_rate_7d = 2 / 5
orca_yesterday = float("nan")  # unknown
```

The 40% rate describes recent history. The model learns how much that rate
should change today's probability. Today's orca report is the answer used
to score the forecast. Including it in the inputs would leak the answer.

Run the paired comparison with the same dependencies and local data as above.

```powershell
.\.venv\Scripts\python.exe orca_predict.py --compare-features --species orca
```

Both algorithms get the same columns at each step.

1. **Season** uses sine and cosine to place the date on a circle so December 31 and January 1 are neighbors.
2. **Add sightings** using yesterday's target sighting, the number of reported days in the prior seven calendar days, and the fraction of those days mentioning the selected species, gray whales and humpbacks. Each species appears once.
3. **Add M1** using yesterday's temperature, its change from a week earlier and yesterday's salinity.

For the added columns, [prepare_block](recent_features.py) subtracts the training
mean and divides by the training standard deviation, using 1 for a zero spread.
Missing inputs get a zero after scaling and a separate missing flag. This gives
both learners the same representation. The original `--xgboost` command below
uses month and day of year and lets trees handle missing values directly.

The first fit uses 2022 to predict 2023. Each January the training set expands
to include the previous year. Inputs update daily using earlier observations,
assuming they were available the next morning. The archive lacks publication
times. These are retrospective one-day forecasts on reported days.

| Inputs | Logistic Brier | XGBoost Brier | Logistic log loss | XGBoost log loss |
|---|---:|---:|---:|---:|
| Season | 0.143653 | 0.141057 | 0.465129 | 0.457692 |
| Season + sightings | **0.131768** | 0.134595 | **0.426610** | 0.435812 |
| Season + sightings + M1 | 0.132815 | 0.134665 | 0.428365 | 0.436439 |

These orca scores weight each of the 1,188 evaluation days equally from 2023
through December 7, 2026. The monthly baseline scored 0.142705 Brier and
0.460256 log loss. Lower is better. Recent sightings improved both algorithms
in every year. M1 helped logistic regression in 2026 (0.155132 to 0.154318
Brier), but the advantage did not hold across all years. These comparisons
inform model selection. Future reports will provide a fresh test.

### Original orca backtest with recent reports

Each year's model trains on preceding years. For each day being scored, the inputs include earlier reports from that year. This simulates a forecast updated each morning and assumes prior observations were available by then. The archive lacks publication timestamps, so real reporting delays could reduce performance. All four models score the same 281 days in 2025 and 303 days through December 7 in 2026.

| Model | 2025 Brier | 2026 Brier | 2025 log loss | 2026 log loss |
|---|---:|---:|---:|---:|
| Monthly baseline | 0.120883 | 0.171649 | 0.400113 | 0.527750 |
| Seasonal logistic regression | 0.122599 | 0.180571 | 0.407922 | 0.557952 |
| XGBoost with recent sightings and M1 | 0.118063 | 0.160767 | 0.395838 | 0.494064 |
| XGBoost with recent sightings only | 0.117554 | 0.160585 | 0.393928 | 0.493095 |

Lower scores are better for both metrics. XGBoost improved on the calendar models in both years. The M1 features added no measurable improvement in this run. In 2026 the full model predicted 16.6% on average and the observed rate was 22.4%.

## Calendar models and orca backtest

The CSVs are joined by report ID and combined into one binary outcome per reported date from 2022 onward. Orca and killer whale labels count as positives regardless of the animal count. Dates without an eligible sightings report are left out. See the [data notes](data/README.md) for source details.

- The monthly baseline adds one positive and one negative pseudo-observation to each month's historical tally.
- Logistic regression learns a smooth annual curve from sine and cosine features. The fit applies an L2 penalty to the two seasonal coefficients. CuPy handles both model fits, predictions, and scores on the GPU.

For orcas, the baseline won selection on 2025, after fitting both models on 2022–2024. Both models were then refit through 2025 for the separate 2026 test, which ends December 7. Lower Brier scores are better.

| Model | 2025 validation | 2026 test |
| --- | ---: | ---: |
| Monthly baseline | 0.120883 | 0.171649 |
| Seasonal logistic regression | 0.122599 | 0.180571 |

The CLI shows both probabilities and marks the validation winner. Forecasts refit both models using all eligible dates in the current CSVs.

## How the models fit a curve

Imagine a plot with dates along the horizontal axis. Each eligible day contributes a point at `1` if any report lists an orca, or `0` otherwise. Several orca reports on the same day still produce one positive point. A fitted curve runs between those rows of points. A value of 20% means the model expects an orca report on about one in five comparable operating days.

### Monthly baseline

The baseline fits a step function with one probability per month. It adds one imaginary positive day and one imaginary negative day to each month's tally. For example, 8 positives in 100 eligible April days gives `(8 + 1) / (100 + 2)`, or about 8.8%. This smoothing has its greatest effect when a month has few observations. Every date in April gets the same estimate.

### Seasonal logistic regression

Picture the calendar as a clock face. Every date has an angle around the clock, and the sine and cosine of that angle give the model two coordinates. This puts December 31 and January 1 next to each other.

```python
score = intercept + sin_weight * sin(angle) + cos_weight * cos(angle)
probability = sigmoid(score)
```

The intercept shifts the curve up or down. The two weights together set the timing and size of the seasonal swing. The sigmoid (called `expit` in the code) maps any score to a probability. A score of zero gives 50%, a score of −2 gives about 12%, and a score of 2 gives about 88%. This feature set allows one peak and one trough per year when the seasonal weights are nonzero.

### How the fit learns the weights

The fit starts with a flat curve near the overall sighting rate. It predicts a probability for each training date and uses **log loss** to score the fit. On a positive day, a prediction of 80% costs about 0.22, while a prediction of 1% costs about 4.61. Both values come from `-log(p)`, where `p` is the predicted probability. For a negative day, the formula uses `1 - p`, the probability assigned to that outcome. The fit adds a penalty for large seasonal weights to discourage sharp swings.

[The fitting loop](orca_predict.py) uses Newton's method to update the coefficients:

```python
step = cp.linalg.solve(hessian, gradient)
coefficients -= step
```

The gradient measures how the loss changes as each coefficient moves. The Hessian measures how that slope changes as the coefficients move together. Newton's method combines them to choose a step, then repeats until the updates are tiny.

### How the backtest measures forecasts

The backtest uses the **Brier score**, the average of `(probability - outcome) ** 2` on held-out dates. A 20% prediction costs 0.04 on a negative day and 0.64 on a positive day. Averaging across many dates gives a comparison of probability forecasts.

The logistic curve's single seasonal peak is a modeling assumption. The monthly baseline can assign high probabilities to several separate months. The held-out results above show which of these two fits gave better forecasts on this dataset.

## Data acknowledgments

Meteorological data were collected and made freely available by NOAA/NDBC, station 46042. [NOAA NDBC archive](https://dods.ndbc.noaa.gov/thredds/catalog/data/stdmet/46042/catalog.html)

Whale sightings originate from Monterey Bay Whale Watch. Killer whale identifications are credited to the California Killer Whale Project where noted in the source. The archive requests permission for reuse. [Monterey Bay Whale Watch](https://montereybaywhalewatch.com/sightings/) · [California Killer Whale Project](https://www.californiakillerwhaleproject.org/)

The [M1 buoy data](https://www.cencoos.org/observations/sensor-platforms/buoys/m1-buoy-data-plots-last-7-days/) are provided by the Monterey Bay Aquarium Research Institute (MBARI) through the Central and Northern California Ocean Observing System (CeNCOOS). In accordance with the source page, we acknowledge Francisco Chavez and MBARI. The optional XGBoost model uses these M1 observations.

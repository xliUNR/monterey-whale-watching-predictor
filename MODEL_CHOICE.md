# Choosing a model for next-day orca sightings

**Use logistic regression with seasonality and recent sightings** to estimate the chance that Monterey Bay Whale Watch will report at least one orca on an operating day.

We trained on prior years and scored each following year from 2023 through December 7, 2026. Both algorithms received the same inputs in each comparison. Across 1,188 reported days, lower Brier scores mean smaller average squared errors in the daily probabilities.

| Inputs | Logistic regression | XGBoost |
|---|---:|---:|
| Season | 0.143653 | 0.141057 |
| Season + recent sightings | **0.131768** | 0.134595 |
| Season + recent sightings + MBARI M1 | 0.132815 | 0.134665 |

Recent sightings improved both models every year. With those inputs, logistic regression reduced average Brier error by **7.7%** versus the monthly baseline (0.142705) and narrowly beat XGBoost. Its coefficients also make it easier to inspect how each input affects the forecast.

M1 improved logistic regression in 2026, but slightly increased error across all four years combined. Leaving it out removes a daily data dependency.

The comparison assumes prior reports are available each morning. For dates too far ahead to know recent sightings, the CLI still defaults to the monthly baseline for orcas. The recommended model is currently available in the [comparison](README.md#feature-engineering-and-a-fair-model-comparison) only.

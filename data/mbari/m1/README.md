# MBARI M1 ocean observations

Monthly CSV extracts for 2022-01-01 through 2026-12-14 UTC, downloaded from CeNCOOS ERDDAP. The files contain 3,308,151 rows across 1,807 UTC dates. Coverage and valid measurements vary by variable and depth.

## Sources

- [M1 historic data](https://erddap.cencoos.org/erddap/tabledap/m1-mooring-historic-data-montere.html) for January 2022 through June 27, 2024.
- [M1 real-time data](https://erddap.cencoos.org/erddap/tabledap/org_mbari_m1.html) for June 28, 2024 onward. Real-time data may change as quality checks are updated.

Filenames identify the inclusive UTC start date of each extract. The June 2024 file is split at the source change. Each request used an exclusive end date.

## Columns

Each row includes UTC time, latitude, longitude, vertical coordinate `z` in meters (positive upward), water temperature in Celsius, practical salinity, eastward and northward water velocity in meters per second, and aggregate quality flags for each measurement. ERDDAP includes a units row immediately after the header.

For surface temperature analysis, select near-surface depths, retain passing temperature quality flags (1), remove missing or invalid values, then aggregate by the desired local date. Different depths can share a timestamp.

## Acknowledgments

We acknowledge Francisco Chavez and the Monterey Bay Aquarium Research Institute (MBARI) for M1 data, and the Central and Northern California Ocean Observing System (CeNCOOS) for data access. [M1 attribution guidance](https://www.cencoos.org/observations/sensor-platforms/buoys/m1-buoy-data-plots-last-7-days/)

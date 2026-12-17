# NOAA buoy 46042

Standard meteorological NetCDF snapshots downloaded from NOAA NDBC THREDDS.

- 46042h2022.nc: 2022 annual archive.
- 46042h2023.nc: 2023 archive, ending November 25 UTC.

- 46042h2026.nc: annual file, 32,980 timestamps from 2026-04-14 21:40 UTC to 2026-11-30 23:50 UTC.
- 46042h9999.nc: rolling file, 9,940 timestamps from 2026-10-06 00:10 UTC to 2026-12-15 04:50 UTC. Overlaps the annual file. Deduplicate by timestamp before analysis.

The NOAA catalog has no 2024 or 2025 annual files for this station. The 2026 file starts April 14. Individual measurements may also be missing within the timestamp ranges.

Source: https://dods.ndbc.noaa.gov/thredds/catalog/data/stdmet/46042/catalog.html

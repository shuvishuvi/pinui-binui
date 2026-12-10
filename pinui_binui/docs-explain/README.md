# Dataset explained

Material for understanding and checking the Tel Aviv renewal dataset (`data/tlv/export/`).

- **Data check doc:** [Tel Aviv Renewal Dataset: Data Check](https://claude.ai/artifact/9YENSEhufxyZiJ4yiX3HRK) (private).
  It covers the tables, the target, every column's median and range, the outliers, and what to clean.
- **Charts:** `charts/`, rebuilt from the export CSVs with `python docs-explain/make_charts.py` (run from `pinui_binui/`).

| Chart | What it shows | What to take from it |
|---|---|---|
| [01_histograms](charts/01_histograms.png) | Every feature, with median (dashed) and 3xIQR outlier fences (orange), log count axis | Long tails in height, est_units, parcel_m2, n_bldg_parcel |
| [02_missing](charts/02_missing.png) | % missing per column | pillars is the most missing (9%); height is at 4% after blanking impossible values |
| [03_by_target](charts/03_by_target.png) | Box plots, y=1 vs y=0 | Positives: bigger plots, closer to rail and to earlier renewals, cheaper areas, more activity nearby |
| [04_target_over_time](charts/04_target_over_time.png) | Renewal events per year; positive rate per snapshot | The target grows over time over the snapshot years; 2026 is incomplete, so the last target window ends in 2025 |
| [05_height_vs_floors](charts/05_height_vs_floors.png) | Height against floor count | 664 buildings under 2.5 m per floor or over 4 m per floor + 12 m: bad height or floor data |
| [06_parcel_far](charts/06_parcel_far.png) | Built area / plot area against plot size | 3 buildings above 15, impossible values from a wrong plot match |
| [07_year_built](charts/07_year_built.png) | Year built | 80 buildings at exactly 1900, a placeholder; 1,538 missing |
| [08_correlation](charts/08_correlation.png) | Spearman correlation between features, target y in the first row | Redundant pairs: footprint/est_units (0.9), floors/height (0.8) |
| [09_flags_by_target](charts/09_flags_by_target.png) | Positive rate for each value of the 0/1 and code columns | Missing asbestos has the highest rate (1.2%), so missingness itself carries signal; arnona zone 5 is lowest (only 734 rows), then zone 1 |
| [10_target_correlation](charts/10_target_correlation.png) | Spearman correlation of each feature with y | All small (at most 0.05), expected with a 0.9% target |
| [11_rate_by_decile](charts/11_rate_by_decile.png) | Renewal rate in each tenth of each feature | The real shapes: year and height peak in the middle; rail and event distance fall; nearby activity rises |

Charts use the export CSVs (leak-free data, height rule of 2026-12-08). After model changes, rerun `python tlv/export.py`, then this script (needs matplotlib, not in .venv: use a Python that has it).

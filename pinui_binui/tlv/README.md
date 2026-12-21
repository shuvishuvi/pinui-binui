# Tel Aviv Renewal Radar

Which residential buildings in Tel Aviv-Yafo will **enter urban renewal** in the next 3 years?
University data science project. Map: https://claude.ai/artifact/JeykPEJxSBeR79n8WfyVyw (private; ask its owner for access).

## What it predicts

A building **enters renewal** in the first year either happens:
- it falls inside a declared Pinui Binui complex (declaration date), or
- a new plan that **adds housing units** is submitted over it while it is still the old building (plan submission date).

In Tel Aviv the plan usually comes first (200 of 204 buildings with both). Buildings already in a
process are left out, so the model looks for **new** entries, not projects already under way.
Only buildings on residential land at the snapshot year (`landuse` contains מגורים, zoning as of *T*) are scored: 32% of plan events were on
public or commercial lots, which is other redevelopment, not Pinui Binui.

## Results

Each snapshot year *T* sees only data from before *T*. The target is entering renewal in *T+1 … T+3*.
A renewal project (complex or plan) counts as **found** if one of its buildings is in the city's top 5%.
Rerun on 2026-12-21 after the oversized-complex fix below (`python tlv/model.py eval`).

| Test window | Projects | Random | Simple rule | v1-style features | No land use | **Tel Aviv model** | Top-100 hits (v1-style / model) |
|---|---|---|---|---|---|---|---|
| 2016 → 2017–19 | 24 | 5 | 5 | 4 | 5 | **5** | 0 / 1 |
| 2019 → 2020–22 | 29 | 8 | 3 | 8 | 12 | **12** | 4 / 3 |
| 2022 → 2023–25 | 22 | 8 | 2 | 7 | 6 | **7** | 22 / 6 |
| **Total** | **75** | **21** | **10** | **19** | **23** | **24 (32%)** | **26 / 10** |

- AUC 0.51 / 0.78 / 0.76. At the top 10% the model finds 35 of 75 projects (no land use 34, v1-style 31, random 24).
- **Honest reading:** the model ranks the city better than chance (AUC) but finds only a few more projects than
  random, and in the top 100 the 8 v1-style features do better. The 2016 window is no better than random.
- Benchmark (`tlv/benchmark.py`, 3 seeds, 75 projects, 2026-12-21): found in the top 5% random 17.7, v1-style 21.3, HistGradientBoosting 22.7,
  XGBoost 24.7, LightGBM 23.7; top-100 hits 2.0 / 12.7 / 9.0 / 8.3 / 8.0; mean AUC 0.50 / 0.66 / 0.68 / 0.68 / 0.69.
  TabPFN (22.7 found, top-100 11.3, AUC 0.61) is from before the height and oversized-complex fixes, not rerun.
  The simple rule has the best mean AUC (0.74) but finds the fewest projects. TabPFN trains on a 10k-row sample (Colab).
- **Confidence ranges** (2026-11-30, 1,000 bootstrap draws of projects and buildings, `data/tlv/benchmark/ci.csv`): every model
  beats random on AUC and AP (the 95% range of the difference stays above 0), but no model clearly beats random on projects
  found in the top 5% or 10%: those differences could be luck (LightGBM top 5%: 25, range 18-33; random 17; rerun 2026-12-21).
  On the top 100, LightGBM and v1-style now beat random narrowly (range of the difference 1-15 and 1-26); HistGradientBoosting and XGBoost start at 0.
- **Train vs test** (`tlv/train_vs_test.py`, rerun 2026-12-21): the models memorize the training years. AUC 0.99-1.00 and recall at the
  top 5% of 94-100% on train, against AUC 0.50-0.80 and recall 7-31% on the next snapshot (lift 1.4-6.2x).
  Tree size (`train_vs_test.py sizes`, LightGBM depth 1-8, 25-1,000 trees): train AUC goes from 0.86 to 1.00, test stays at
  0.61-0.68 in every setting (2026-11-30, not rerun). Smaller trees overfit less but do not do better on new years.
- **Tuning did not help** (2026-11-23, `tlv/tune.py`, GridSearchCV on time windows, 48 settings per model: depth, learning rate, trees).
  Average precision in the search rose from about 0.02 to 0.05, but on the untouched 2022 window it fell for all three models
  (HistGradientBoosting 0.0285 to 0.0262, XGBoost 0.0301 to 0.0270, LightGBM 0.0294 to 0.0266; projects @5% 7.0 to 5.0, 9.0 to 6.3,
  8.7 to 6.7). The defaults stay.
- **Yearly instead of 3-year snapshots** (2026-12-14, `tlv/yearly.py`): one row per building per year 2010-2024, target =
  renewal in *T+1*, train on every year whose outcome is known, test each year 2013-2024 (89 projects, 3 seeds; before the oversized-complex fix, not rerun).
  Found in the top 5%: random 23, v1-style 25, HistGradientBoosting 28.3, XGBoost 31.7, LightGBM 29.7; mean AUC 0.52 /
  0.65 / 0.68 / 0.65 / 0.64. About the same as the snapshots; no model clearly beats random on projects found (`data/tlv/yearly/ci.csv`).
- **MiniRocket did not help** (2026-12-21, before the oversized-complex fix, `tlv/rocket.py`, yearly setup, test years 2013-2024, 89 projects, 1 seed):
  each row gets the last 10 years of the 5 features that change by year as a time series. MiniRocket alone: AUC 0.51,
  16 projects in the top 5% (random 25). MiniRocket features + static features in LightGBM: AUC 0.68 (LightGBM 0.65)
  but 21 projects in the top 5% against LightGBM 30 and XGBoost 31. Results in `data/tlv/yearly/rocket/`.
- **Oversized complex** (2026-12-21): declared complex 8003493 (Arlozorov, declared 2025) is the polygon of plan תא/4474, the
  whole street plan (201 dunam, 154 buildings, about 1,800 estimated apartments against 57 in the registry). It made 141 of the
  319 positives (44%) in the 2022 snapshot. Complexes now follow the plan rule: a polygon of `PLAN_MAX_DUNAM` (100 dunam) or more
  is flagged `oversized_complex` and its buildings are left out of every snapshot, like undated complexes (neither positive nor
  negative; another event over the same building would still count, none does). Only 8003493 is caught; the next largest is 81 dunam.
  2022 snapshot: 178 positives in 22 projects (was 319 in 23). LightGBM 2023-25: AUC 0.65 to 0.77, top-5% lift 2.0 to 3.4x,
  average precision 0.029 to 0.026, projects found 9.0 to 7.3 of 22.
  Every model gains 0.10-0.12 AUC in 2023-25 and finds slightly fewer projects (random too); all models, before and after:
  `data/tlv/benchmark/before_after_2026-12-21.csv`. **This is the version in use from 2026-12-21** (git tag `tlv-baseline-2026-12-21`).
- **Height check** (2026-12-08): `height` is the 2019 survey from ground to the top, and `floors` leaves out the ground or
  pillar floor (median height = 3.6 m + 3.45 m per floor). The old check (2-6 m per floor) blanked 3,246 heights, mostly of
  normal 2-floor buildings, 118 of them buildings that entered renewal. Now a height is blanked only below 2.5 m per floor (legal
  minimum room height; 613: buildings from 2020+ measured before they were finished, a 2019 survey of a lower part, wrong
  floor counts) or above 4 m per floor + 12 m (377; tall lobby or shop floor plus a roof floor).
  That is 990 heights in the whole city, 664 of them among the 18,266 residential buildings in the exported dataset. Results moved within the noise.
- **Facts are dated**, because renewal plans change them:
  - *Land use* (2026-11-09): zoning set by a plan that took effect after *T* is replaced by the nearest building's
    zoning that existed at *T*. Which buildings count as residential uses the same rule (2026-11-16).
  - *Plots* (2026-11-23): plot size, built-up ratio and buildings per plot of a plot created after *T* come from the
    nearest older plot. 39 of 759 positives had a plot re-drawn after their event (median 6,558 m² against 1,382 m²).
  - *Preservation* (2026-11-23): a listing by a plan that took effect after *T* does not count. Before, 23 of the 39
    positives marked as preserved were listed only after the snapshot.
- **The 2026-11-16 benchmark was wrong** (35–37 projects, 22–35 top-100 hits): the exported CSV held today's land use, not the
  dated one, and the benchmark trained on it. `export.py` now stops if the exported features differ from the model's.
- Most important (2023–25, drop in average precision): plot size 0.011, population density 0.005, height 0.003, area price 0.003.
  Below zero: land use -0.011, residents 70+ -0.003. All are small.

To check the data yourself: `python tlv/export.py` writes `data/tlv/export/tlv_dataset.xlsx`
(sheets README, columns, buildings, training_rows, forecast_2026) and the same tables as CSV.

## Data

22,820 Tel Aviv buildings (17,373 on residential land), 953 renewal events (747 plans, 206 declarations), after leaving out
154 buildings in the oversized complex 8003493 (2026-12-21; 1,107 events before).

| Group | Features | Source |
|---|---|---|
| Building | year built, floors, height, footprint, est. apartments, pillars, asbestos | Tel Aviv GIS buildings (90–98% coverage) |
| Plot | plot size, built-up ratio, buildings per plot, as of *T* | Tel Aviv GIS parcels + creation dates |
| Zoning | land-use class (residential A/B/C/special…), preservation, both as of *T* | Tel Aviv GIS + plan dates |
| Place | residents 70+ share, population density, residential arnona zone | Tel Aviv GIS (statistical areas 2022, arnona) |
| Rail | distance to Red/Purple/Green line or metro, counted only once each route was public | Tel Aviv GIS |
| Market (before T) | area price vs city, 5-year price trend | Tax Authority deals via odata.org.il |
| Activity (before T) | renewal events within 300 m, distance to nearest, each ranked within the snapshot year | computed from renewal events |

### Columns not used, and why

| Column | Why not | Checked 2026-11-23 |
|---|---|---|
| `turnover_T` | negative importance in both earlier runs | not retested |
| `newunits_300m_T` | same as `newbuild_300m_T` | same permits layer |
| `tama38_T`, `newbuild_300m_T` | permits layer only holds recent files | 1 request in 2012, 35 in 2017, 795+ a year from 2020 |
| `plan_density_T` | almost empty | 0% of buildings at 2010–13, 0.05% at 2016, 1.3% at 2022 |
| `zone_name`, `zone_desc` | TAMA 38 policy of Apr 2020: future information | was still in `buildings.gpkg` and the old forecast, now removed |
| `landuse_year`, `parcel_year`, `preserved_year` | only used to hide later facts | never a feature |
| `dist_red` / `purple` / `green` / `metro`, `gross_m2` | already inside `dist_rail_T` and `est_units` | - |

`benchmark.py` lists its features explicitly, so a new CSV column cannot become a feature by accident.

Known approximations: route "known" years (Red 2010, Purple 2016, Green 2017, metro 2021) are rough;
statistical-area ages are from 2022 only; the city permits layer only holds recent files (35 requests opened in
2017, 795+ a year from 2020), so permit features were dropped (2026-11-16); 66 buildings in complexes without a
declaration date are left out;
669 of 2,861 preservation records name no plan and are treated as old; building outlines, floors and heights are
today's, so a building already demolished or rebuilt since *T* is missing from the earlier snapshots.

## Run

**The Tel Aviv data is in the repo** (`data/raw/` inputs, `data/tlv/` outputs, `tlv/map/tlv_map.html`),
so after cloning you can open the map, read `data/tlv/export/tlv_dataset.xlsx`, or rerun from
`build.py` without downloading anything. `fetch.py` only refreshes the city layers.

From `pinui_binui/`:

```bash
python tlv/fetch.py            # Tel Aviv GIS layers
python tlv/build.py            # buildings + renewal events -> data/tlv/buildings.gpkg
python tlv/model.py eval       # 3-window backtest vs baselines
python tlv/model.py forecast   # 2027-2029 forecast
python tlv/export.py           # Excel + CSV; stops if they differ from the model's features
python tlv/benchmark.py xgboost lightgbm   # from the exported CSV, + 95% ranges (ci.csv, about 5 minutes)
python tlv/tune.py             # GridSearchCV on time windows, about 8 minutes
python tlv/yearly.py           # yearly rows, backtest 2013-2024 -> data/tlv/yearly/
python tlv/rocket.py --seeds 1 # MiniRocket on the yearly rows (needs aeon) -> data/tlv/yearly/rocket/
python tlv/map_export.py       # tlv/map/tlv_map.html (technical map, with the backtest)
python tlv/public_export.py    # tlv/map/tel_aviv.html (public map: address search, Hebrew/English; needs fetch.py layers 527, 503, 511, 387)
```

## Ethics

A ranked list of buildings likely to be targeted affects residents. Present it as research about
patterns, not as a lead list for developers.

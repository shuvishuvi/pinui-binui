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

| Test window | Projects | Random | Simple rule | v1-style features | **Tel Aviv model** | Top-100 hits |
|---|---|---|---|---|---|---|
| 2017 → 2018–20 | 25 | 6 | 7 | 2 | **4** | 0 |
| 2020 → 2021–23 | 29 | 6 | 0 | 9 | **11** | 10 |
| 2023 → 2024–26 | 24 | 6 | 3 | 13 | **15** | 11 |
| **Total** | **78** | **18** | **10** | **24** | **30 (38%)** | **21** |

- AUC 0.50 / 0.86 / 0.63. At the top 10% the model finds 40 of 78 projects (v1-style 31, random 30).
- **Land use is dated** (2026-11-09 fix): the city's land-use layer is today's zoning, and renewal plans
  rezone lots (e.g. מגורים ב' / מגורים, מסחר ותעסוקה come from 2018–2025 plans). At snapshot *T*, zoning
  from a plan that took effect after *T* is replaced by the nearest building's zoning that existed at *T*.
  Before the fix the model looked far better (43/80 projects, 87 top-100 hits); that was leakage.
- **Which buildings count as residential is also decided on zoning as of *T*** (2026-11-16), so lots rezoned
  to housing by a later plan are no longer in the training set. Results moved within noise (27/80 → 30/78).
- The honest model is only slightly better than the v1-style features. Next steps are in [TODO.md](TODO.md).
- (Before the 2026-11-16 cleaning, not rerun since) Most important (2024–26): TAMA 38 policy zone, year built, plot size, land use, share of residents 70+.

To check the data yourself: `python tlv/export.py` writes `data/tlv/export/tlv_dataset.xlsx`
(sheets README, columns, buildings, training_rows, forecast_2026) and the same tables as CSV.

## Data

22,820 Tel Aviv buildings (17,373 on residential land), 1,107 renewal events (747 plans, 360 declarations).

| Group | Features | Source |
|---|---|---|
| Building | year built, floors, height, footprint, est. apartments, pillars, asbestos | Tel Aviv GIS buildings (90–98% coverage) |
| Plot | plot size, built-up ratio, buildings per plot | Tel Aviv GIS parcels |
| Zoning | land-use class (residential A/B/C/special…), preservation (TAMA 38 policy zone dropped: plan 9086 took effect 22 Apr 2020) | Tel Aviv GIS |
| Place | residents 70+ share, population density, residential arnona zone | Tel Aviv GIS (statistical areas 2022, arnona) |
| Rail | distance to Red/Purple/Green line or metro, counted only once each route was public | Tel Aviv GIS |
| Market (before T) | area price vs city, 5-year price trend, sales turnover | Tax Authority deals via odata.org.il |
| Activity (before T) | renewal events within 300 m, distance to nearest, each ranked within the snapshot year | computed from renewal events |

Known approximations: route "known" years (Red 2010, Purple 2016, Green 2017, metro 2021) are rough;
statistical-area ages are from 2022 only; the city permits layer only holds recent files (35 requests opened in
2017, 795+ a year from 2020), so permit features were dropped (2026-11-16); 66 buildings in complexes without a
declaration date are left out.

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
python tlv/map_export.py       # tlv/map/tlv_map.html
```

## Ethics

A ranked list of buildings likely to be targeted affects residents. Present it as research about
patterns, not as a lead list for developers.

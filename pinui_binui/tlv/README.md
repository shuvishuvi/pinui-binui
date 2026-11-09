# Tel Aviv Renewal Radar

Which residential buildings in Tel Aviv-Yafo will **enter urban renewal** in the next 3 years?
University data science project. Map: https://claude.ai/artifact/JeykPEJxSBeR79n8WfyVyw (private; ask its owner for access).

## What it predicts

A building **enters renewal** in the first year either happens:
- it falls inside a declared Pinui Binui complex (declaration date), or
- a new plan that **adds housing units** is submitted over it while it is still the old building (plan submission date).

In Tel Aviv the plan usually comes first (200 of 204 buildings with both). Buildings already in a
process are left out, so the model looks for **new** entries, not projects already under way.
Only buildings on residential land (`landuse` contains מגורים) are scored: 32% of plan events were on
public or commercial lots, which is other redevelopment, not Pinui Binui.

## Results

Each snapshot year *T* sees only data from before *T*. The target is entering renewal in *T+1 … T+3*.
A renewal project (complex or plan) counts as **found** if one of its buildings is in the city's top 5%.

| Test window | Projects | Random | Simple rule | v1-style features | **Tel Aviv model** | Top-100 hits |
|---|---|---|---|---|---|---|
| 2017 → 2018–20 | 29 | 7 | 7 | 2 | **15** | 2 |
| 2020 → 2021–23 | 27 | 4 | 1 | 11 | **17** | 36 |
| 2023 → 2024–26 | 24 | 7 | 3 | 12 | **11** | 38 |
| **Total** | **80** | **18** | **11** | **25** | **43 (54%)** | **87** |

- AUC about 0.85 / 0.95 / 0.78. Average precision up to ~29× the base rate in 2021–23.
- In 2024–26, **38 of the 100 top-ranked buildings** entered renewal (base rate 1.8%).
- Per-window numbers for 2018–20 and 2021–23 are from the run before the pillars fix
  (`pillars` = "unknown" was counted as yes); totals are after it. Rerun `python tlv/model.py eval` for current values.
- Most important (2024–26): land-use class, year built, area price, height, share of residents 70+,
  plot size, how built-up the plot is, buildings per plot, distance to rail.
- Weak spot: in 2024–26 the model finds fewer whole projects (11/24) than the v1-style features (12/24),
  while ranking far more of the individual buildings correctly (38 vs 9 in the top 100).

To check the data yourself: `python tlv/export.py` writes `data/tlv/export/tlv_dataset.xlsx`
(sheets README, columns, buildings, training_rows, forecast_2026) and the same tables as CSV.

## Data

22,820 Tel Aviv buildings (17,373 on residential land), 1,107 renewal events (747 plans, 360 declarations).

| Group | Features | Source |
|---|---|---|
| Building | year built, floors, height, footprint, est. apartments, pillars, asbestos | Tel Aviv GIS buildings (90–98% coverage) |
| Plot | plot size, built-up ratio, buildings per plot | Tel Aviv GIS parcels |
| Zoning | land-use class (residential A/B/C/special…), TAMA 38 policy zone, preservation | Tel Aviv GIS |
| Place | residents 70+ share, population density, residential arnona zone | Tel Aviv GIS (statistical areas 2022, arnona) |
| Rail | distance to Red/Purple/Green line or metro, counted only once each route was public | Tel Aviv GIS |
| Market (before T) | area price vs city, 5-year price trend, sales turnover | Tax Authority deals via odata.org.il |
| Activity (before T) | renewal events within 300 m, distance to nearest, TAMA 38 permit, new-building permits and units within 300 m, approved plan density | Tel Aviv permits (from 2012), XPLAN plans |

Known approximations: route "known" years (Red 2010, Purple 2016, Green 2017, metro 2021) are rough;
statistical-area ages are from 2022 only; permits start in 2012; 66 buildings in complexes without a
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

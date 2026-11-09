# Next Pinui Binui (v1, archived)

> Archived first version. The current work is the Tel Aviv model in [../tlv](../tlv/README.md).
> Scripts now live in `v1_multicity/`: run them as `python v1_multicity/<script>.py` from `pinui_binui/`.
> Derived outputs are in `data/v1/`; raw data stays shared in `data/raw/`.

Predicts which residential buildings in 20 Israeli cities are likely to be declared for
Pinui Binui (urban renewal by demolition and rebuilding) in the next 3 years.
University data science project.

Interactive map: https://claude.ai/artifact/A78wvZfGhfyGHs8gSi82bJ (private; ask its owner for access)

## Results

Each snapshot year *T* uses only what was known at *T* (sales before *T*, complexes declared up to *T*,
plans submitted before *T*). The target: is the building inside a complex declared in *T+1 … T+3*?
A new complex counts as **found** if any of its buildings is in its city's top 5% of scores.

| Test window | New complexes | Random | No plan data | + plan rights | **+ pending plans (current)** |
|---|---|---|---|---|---|
| 2017 → 2018–20 | 48 | 19 | 23 | 23 | 21 |
| 2020 → 2021–23 | 65 | 18 | 43 | 41 | 36 |
| 2023 → 2024–26 | 174 | 44 | 97 | 99 | **121** |
| **Total** | **287** | **81** | **163** | **163** | **178** |

- About **2× better than random** across all three windows; on the most recent window **70%** of new
  complexes are found, and 75 of the 100 top-ranked buildings nationally were declared.
- **Pending plans** (a housing plan submitted but not yet approved) are the strongest signal: buildings
  with one were declared 30× more often in 2024–26 (21.8% vs 0.7%). The signal was rare before 2020,
  which is why it does not help the older windows.
- **Approved plan rights** gave no gain: the online plans layer only covers plans since 2011.
- Without plan data, the main drivers are year built, plot size, area price (cheaper relative to the
  city), floors, and the value of unused building rights.
- Misses are mostly **small private-developer complexes (1–3 buildings)**, often in Jerusalem, where
  building data is thinnest. See `analyze_misses.py`.

Scores are rankings within each city, not probabilities (the model weights rare positives up).

## Setup

```bash
py -3.14 -m venv .venv
.venv/Scripts/python -m pip install -r pinui_binui/requirements.txt
```

Run all scripts from `pinui_binui/`. On Windows, set `PYTHONIOENCODING=utf-8` so Hebrew prints.

### Manual downloads

data.gov.il's file host blocks scripts, so download these in a browser from
[data.gov.il/he/datasets](https://data.gov.il/he/datasets) and unzip into `pinui_binui/data/raw/`:

| Dataset (search on data.gov.il) | File | Unzip into |
|---|---|---|
| התחדשות עירונית GIS (Ministry of Construction and Housing) | `officiallydeclaredprojects.zip` | `data/raw/declared_projects/` |
| same dataset | `masterplans.zip` | `data/raw/masterplans/` |
| חלקות shape (Survey of Israel / מפ"י), 667 MB | `parcel_all.zip` | `data/raw/parcels_il/` |

## Pipeline

```bash
python fetch.py                # complexes (API), nadlan deals, OSM buildings, Tel Aviv GIS layers
python plans.py                # XPLAN plans for the 20 cities (uses curl; ~20-40 min)
python multicity.py build      # one row per building, 20 cities -> data/buildings_all.gpkg
python multicity.py train      # 3-window backtest table + data/predictions_all_2023.gpkg
python multicity.py forecast   # score today's buildings for the next 3 years
python map_export.py           # build map/pinui_map.html from map/template.html
```

Tel Aviv-only model (richer city GIS data: height, preservation, TAMA 38 permits):

```bash
python prepare.py && python add_prices.py && python train.py
```

## Files

| File | What it does |
|---|---|
| `fetch.py` | Downloads everything that can be scripted |
| `plans.py` | Planning Administration XPLAN plans (approved/pending housing units, dates) |
| `multicity.py` | Feature building, time-honest snapshots, backtest, forecast (main model) |
| `analyze_misses.py` | Found vs missed complexes in the 2024–26 backtest |
| `map_export.py`, `map/template.html` | The interactive map |
| `prepare.py`, `add_prices.py`, `train.py` | Tel Aviv-only model |

## Data sources and licences

| Data | Source | Licence / terms |
|---|---|---|
| Declared complexes (table + polygons), master plans | Ministry of Construction and Housing, data.gov.il | Israeli open government data |
| National parcels | Survey of Israel (מפ"י), data.gov.il | Open data; not a legal boundary record |
| Apartment sales 1998–2024, 20 largest cities | Tax Authority deals, copy by the Public Knowledge Workshop on [odata.org.il](https://www.odata.org.il/dataset/nadlan) | CC-BY: credit them |
| Building footprints | © OpenStreetMap contributors, via Geofabrik | ODbL: credit OSM |
| Plans (XPLAN) | Planning Administration (מינהל התכנון), ags.iplan.gov.il | Public map service |
| Tel Aviv buildings, parcels, permits, preservation | Tel Aviv-Yafo municipality GIS | Public map service |

## Known limits

- Year built and floors come from sale records, so they are missing for 20–70% of buildings
  depending on the city (worst in Jerusalem and Beer Sheva).
- "Already rebuilt" buildings are flagged with a parcel-level guess (a sale of a building newer than
  the declaration).
- Online plans start in 2011; older approved rights are not included.
- Givatayim has no sales data in the odata.org.il big-cities file, so it is not covered.
- Ethics: a list of buildings likely to be targeted affects residents. Present results as research,
  aggregated where possible, not as a lead list.

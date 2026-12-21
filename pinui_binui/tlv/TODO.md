# Tel Aviv model: TODO

Findings from the 2026-11-09 review (backtest rerun + feature ablation). Judge every change on all 3 windows.

## 1. Fix land-use leakage (first, blocks everything else)

`landuse` is today's zoning (layer imported 05/11/2026). Renewal plans rezone lots, so the class is often
the result of the event we predict:

| Class | Buildings | Ever entered renewal |
|---|---|---|
| מגורים ד' | 352 | 75% |
| מגורים ד | 305 | 5% |
| מגורים, מסחר ותעסוקה | 358 | 45% (143 declared in 2025) |
| מגורים | 755 | 17.5% |
| מגורים א / א2 / ב / ג | ~9,000 | 0-0.6% |

Without `landuse`: 26/80 projects (vs 43), top-100 hits 18 (vs 87), AUC 2024-26 0.56 (vs 0.78), about
the same as the v1-style features (25/80). Headline results are not trustworthy until fixed.

- [x] Date each lot's land use: `id_taba_kavaa_yeud` -> city plans layer 528 (`tr_matan_tokef`), 100% of
      residential lots matched. Classes with an apostrophe and מגורים, מסחר ותעסוקה: 90-99% from plans after 2010
- [x] At snapshot T, land use from a plan that took effect after T -> nearest building's land use that existed
      at T (not "unknown": a gap would itself say "plan coming")
- [x] Merge spelling variants (`ב'` = `ב`)
- [x] Result: 27/80 projects (was 43), top-100 hits 13 (was 87). The old gain was leakage. README updated.
- [x] Universe filter uses zoning as of T (same nearest-building rule). Totals: 30/78 projects @5% (was 27/80),
      40 @10% (was 46), top-100 hits 21 (was 13). Within noise: the leak was small
- [x] **Export leak (2026-11-23):** `export.py` re-joined today's land use, so the 2026-11-16 benchmark leaked. Fixed; the export
      now stops if its features differ from the model's
- [x] Plots (2026-11-23): `parcel_m2`, `parcel_far`, `n_bldg_parcel` of plots created after T -> nearest older plot (39 positives)
- [x] `preserved` (2026-11-23): listings by plans after T no longer count (23 of 39 preserved positives were such listings)
- [x] Forecast (2026-11-23): `forecast_2026.gpkg` predated the cleaning (raw counts, `zone_name`). Rerun; the export now checks it
- [x] Oversized complex (2026-12-21): complex 8003493 (Arlozorov) is the polygon of the whole street plan תא/4474 (201 dunam,
      154 buildings, ~1,800 est. apartments vs 57 in the registry; 141 of 319 positives in 2022). Complexes of PLAN_MAX_DUNAM or more
      are now flagged `oversized_complex` and left out like undated ones (only 8003493). 2022 window: LightGBM AUC 0.65 -> 0.77
- [ ] Known limitation: `est_units` (gross m2 / 85) overstates apartments for large or mixed-use buildings: complexes 4018, 31146,
      4017, 4209, 4310, 38015 are 3.9-5.7x their registry count, and 30792 / 31213 have 0 in the registry. Check before using est_units against YachadKayam
- [ ] Survivorship: buildings demolished or rebuilt since T are missing from older snapshots (2016 is no better than random)
- [ ] Nearby-event features still count only events on lots residential today; try all events before T
- [x] Check `zone_name`: plan 9086 took effect 22 Apr 2020, so it leaked into earlier snapshots. Dropped (2026-11-16)
- [x] `share_70plus` is 2022 only: kept and flagged as a mild leak (no older census in the data)
- [x] Always report a "no land use" row in the backtest (added 2026-11-23)

## 2. Prune features

Drop-one-column ablation on leak-free data (2026-11-23; HistGradientBoosting + LightGBM averaged, 3 seeds, totals over 3 windows;
seed noise is about 1.4 projects @5%, 1.7 @10%, 2.3 top-100 hits):

| Variant | Projects @5% | @10% | Top-100 hits | Mean AUC |
|---|---|---|---|---|
| all 20 columns | 24.0 | 36.3 | 6.8 | 0.649 |
| drop landuse | 23.8 | 36.2 | 10.7 | 0.654 |
| drop dist_event_T | 24.2 | 35.7 | 10.0 | 0.660 |
| drop share_70plus | 22.7 | 35.3 | 10.0 | 0.656 |
| drop dist_rail_T | 26.5 | 35.2 | 6.3 | 0.647 |
| drop parcel_far, n_bldg_parcel, preserved | 24.0 | 34.2 | 8.8 | 0.649 |
| drop all 3 plot columns | 22.8 | 34.2 | 6.5 | 0.632 |
| drop landuse, price_trend_T | 23.5 | 36.3 | 12.3 | 0.656 |
| v1-style (8 columns) | 21.3 | 30.5 | 19.0 | 0.615 |

No column is clearly worth dropping, so all 20 stay: the other single drops move projects @5% by at most 1. Dropping columns
because of these numbers would fit the test windows.

Older ablation (2026-11-09, before the plot and preservation fixes), totals over 3 windows (random 18 / 26 / 5, v1-style 25 / 33 / 16):

| Variant | Projects @5% | @10% | Top-100 hits |
|---|---|---|---|
| full | 27 | 46 | 13 |
| drop 6 negatives | 33 | 42 | 7 |
| drop 16 (negatives + zero) | 27 | 39 | 9 |
| no landuse | 26 | 39 | 18 |
| no landuse, drop 6 negatives | 30 | 42 | 10 |

Importance on 2024-26 after the fix (drop in average precision): zone_name 0.012, parcel_m2 0.007, year 0.007,
share_70plus 0.004, dist_rail_T 0.003, height 0.002, landuse 0.002, floors 0.001, price_trend_T 0.001.
Negative: turnover_T -0.008, newunits_300m_T -0.005, parcel_far -0.003, n_bldg_parcel -0.001,
preserved -0.001, newbuild_300m_T -0.001.

No variant is clearly better: differences of a few projects are noise at this size. Pruning alone won't
fix the model; new honest signal is needed (section 3).

- [x] Drop turnover_T and newunits_300m_T (done 2026-11-16 with plan_density_T and the permit features)
- [x] Rerun ablation after the leak checks (2026-11-23): keep all 20 columns

## 3. New features (ordered by expected gain)

- [ ] Unused building rights: allowed density minus `parcel_far`. Allowed floors from תא/5000 (approved 2016): city GIS layers 607 (land-use zones), 608, 609 (urban design / floors)
- [ ] Apartment size: median `DEALNATURE` of sales on the plot (data already loaded)
- [ ] New-vs-old premium: price/m2 of new vs old buildings within 300 m, before T
- [ ] Past renewal rate in the statistical area (`ms_ezor`) from events before T
- [ ] Built-before-1980 flag (earthquake code / TAMA 38 eligibility)
- [ ] City renewal-policy layers with approval dates (dated replacement for land use)

## 4. Modelling

- [x] Yearly snapshots instead of every 3 years (2026-12-14, `tlv/yearly.py`: about the same results, see README)
- [x] Time-series model on the yearly rows: MiniRocket (2026-12-21, `tlv/rocket.py`: fewer projects found, see README)
- [ ] Project coverage: model finds 11 projects at both 5% and 10% in 2024-26 (ranks a few big projects
      high, misses 13 entirely). Try plot/project-level scoring or count each project once in top-N
- [ ] README: drop the stale "before the pillars fix" note (rerun on 2026-11-09 matches the table exactly)

## 4b. Uncertainty

- [x] Bootstrap 95% ranges in `benchmark.py` (2026-11-30): AUC and AP beat random for every model; project counts and top 100 do not
- [ ] TabPFN ranges: rerun on Colab (it now also writes `scores_tabpfn.csv`), copy it to `data/tlv/benchmark/`, then `--ci-only`
- [ ] Permutation test against random (shuffle scores), as a second check on the same question

- [x] Train vs test (2026-11-30, `tlv/train_vs_test.py`): strong overfitting, train AUC about 1.0 vs test 0.50-0.80
- [x] Tree size (2026-11-30): depth 1-8 x 25-1,000 trees, test AUC 0.61-0.68 everywhere, even single-split trees. Size is not the limit
- [ ] Logistic regression as an interpretable baseline (expect about the same test AUC; useful for the report)

## 5. Hyperparameter tuning (next session)

Benchmark on leak-free data (2026-11-23, `tlv/benchmark.py`, untuned, depth 4 / lr 0.05 / 300 trees), totals of 76 projects:
projects @5% random 20.3, v1-style 21.3, HistGradientBoosting 22.7, XGBoost 23.7, LightGBM 25.3, TabPFN 22.7; top-100 hits 5.7 / 17.3 / 6.7 / 7.3 / 7.0 / 11.3.
The 2026-11-16 numbers (35-37 projects) came from the export leak and must not be used. Tuning will not fix this: add
signal first (section 3).

- [x] TabPFN rerun on Colab with the new `tlv_training_rows.csv` (2026-11-23). The old result is kept as `results_tabpfn_LEAKED_2026-11-16.csv`
- [x] Data-check doc updated (2026-11-23), old sections kept as the record
- [ ] Republish the online map (the local one is rebuilt)
- [x] Tune with scikit-learn `GridSearchCV` (2026-11-23, `tlv/tune.py`): search AP about 0.02 -> 0.05, but 2022 got worse for all three
      (AP 0.0285 -> 0.0262, 0.0301 -> 0.0270, 0.0294 -> 0.0266). Defaults stay. Best tree count was always the smallest tried (25)
- [x] **Do not use the default `cv`**: it shuffles rows across years and leaks the future. Pass the time windows
      as `cv` (a list of (train_idx, test_idx): train on all snapshots before T, validate on T), and keep the last
      window (test 2022) out of the search entirely, so it stays an honest final test
- [x] Scoring: `average_precision` (rare target); report projects @5% / @10% and top-100 hits on the final test
- [x] Grid: max_depth 2/3/4/6, learning_rate 0.03/0.05/0.1, trees 25/50/100/300. Larger grids (leaf size, L2, colsample) took too long and were
      not finished; an earlier search outside the repo also picked its smallest tree count (50)
- [x] Keep `class_weight="balanced"` / `scale_pos_weight` fixed; seed-average the final comparison (3 seeds)
- [ ] **Another session: try different tuning settings** (`GRIDS` in `tlv/tune.py`; keep the time windows and 2022 out of the search, and
      keep each run to minutes, about 50 settings per model):
      - other parameters, with depth / rate / trees at the defaults: leaf size (20 / 100 / 300), L2 (1 / 10 / 100), row and column sampling (0.4 / 0.6 / 0.8)
      - class weight: none, square root of balanced, balanced
      - a different score: project-based (projects @5%) or AUC instead of average precision
      - more validation windows (test 2013 too, or yearly snapshots), so the choice rests on more than 2
- [ ] TabPFN has few parameters: instead try more training rows (newer versions allow more than 10k) or an
      ensemble of several negative samples

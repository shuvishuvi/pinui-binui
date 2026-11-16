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
- [ ] Nearby-event features still count only events on lots residential today; try all events before T
- [x] Check `zone_name`: plan 9086 took effect 22 Apr 2020, so it leaked into earlier snapshots. Dropped (2026-11-16)
- [x] `share_70plus` is 2022 only: kept and flagged as a mild leak (no older census in the data)
- [ ] Always report a "no land use" row in the backtest as the defensible floor

## 2. Prune features (rerun after the remaining leak checks in 1)

Ablation after the land-use fix, totals over 3 windows (random 18 / 26 / 5, v1-style 25 / 33 / 16):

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
- [ ] Rerun ablation after the leak checks, then decide the rest

## 3. New features (ordered by expected gain)

- [ ] Unused building rights: allowed density minus `parcel_far`. Allowed floors from תא/5000 (approved 2016): city GIS layers 607 (land-use zones), 608, 609 (urban design / floors)
- [ ] Apartment size: median `DEALNATURE` of sales on the plot (data already loaded)
- [ ] New-vs-old premium: price/m2 of new vs old buildings within 300 m, before T
- [ ] Past renewal rate in the statistical area (`ms_ezor`) from events before T
- [ ] Built-before-1980 flag (earthquake code / TAMA 38 eligibility)
- [ ] City renewal-policy layers with approval dates (dated replacement for land use)

## 4. Modelling

- [ ] Yearly snapshots instead of every 3 years (~3x more positives; helps the weak 2018-20 window)
- [ ] Project coverage: model finds 11 projects at both 5% and 10% in 2024-26 (ranks a few big projects
      high, misses 13 entirely). Try plot/project-level scoring or count each project once in top-N
- [ ] README: drop the stale "before the pillars fix" note (rerun on 2026-11-09 matches the table exactly)

## 5. Hyperparameter tuning (next session)

Benchmark on cleaned data (2026-11-16, `tlv/benchmark.py`, untuned, depth 4 / lr 0.05 / 300 trees): all four
models are within 2-6 projects of each other. HistGradientBoosting leads the top 100 (35) and AUC (0.804);
XGBoost / LightGBM lead projects @10% (51-52); TabPFN ties @5% (37) but is weak in 2016. Results in
`data/tlv/benchmark/` and the Benchmarks section of the data-check doc.

- [ ] Tune with scikit-learn `GridSearchCV` for HistGradientBoosting, XGBoost and LightGBM
- [ ] **Do not use the default `cv`**: it shuffles rows across years and leaks the future. Pass the time windows
      as `cv` (a list of (train_idx, test_idx): train on all snapshots before T, validate on T), and keep the last
      window (test 2022) out of the search entirely, so it stays an honest final test
- [ ] Scoring: `average_precision` (rare target); report projects @5% / @10% and top-100 hits on the final test
- [ ] Grid to start: max_depth 3/4/6, learning_rate 0.03/0.05/0.1, n_estimators 200/400/800, min samples per leaf,
      L2 regularization, subsample / colsample (XGBoost, LightGBM)
- [ ] Keep `class_weight="balanced"` / `scale_pos_weight` fixed; seed-average the final comparison (3 seeds)
- [ ] TabPFN has few parameters: instead try more training rows (newer versions allow more than 10k) or an
      ensemble of several negative samples

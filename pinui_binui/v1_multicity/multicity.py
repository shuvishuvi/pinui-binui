"""Multi-city version: OSM buildings + national parcels (MAPI) + nadlan deals, 20 cities.

One consistent pipeline for every city (TLV included), so cities are comparable.
  python multicity.py build   -> data/buildings_all.gpkg
  python multicity.py train   -> backtest, train <=2020 snapshots, test 2023 -> 2024-26
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from train import report

D = Path(__file__).parent.parent / "data" / "v1"  # derived v1 outputs
RAW = D.parent / "raw"  # shared raw data
CRS, RADIUS, TARGET_FAR, H = 2039, 300, 4.0, 3
TRAIN_T, TEST_T = [2008, 2011, 2014, 2017, 2020], 2023
# nadlan file prefix -> CBS locality code (= LOCALITY_I in parcels, SemelYeshuv in complexes)
CITY = {"תל אביב": 5000, "ירושלים": 3000, "חיפה": 4000, "רמת גן": 8600, "בת ים": 6200, "חולון": 6600,
        "פתח תקווה": 7900, "בני ברק": 6100, "נתניה": 7400, "ראשון לציון": 8300, "אשדוד": 70,
        "באר שבע": 9000, "הרצלייה": 6400, "כפר סבא": 6900, "רעננה": 8700, "רחובות": 8400,
        "אשקלון": 7100, "חדרה": 6500, "מודיעין": 1200, "בית שמש": 2610}
FEATS_BASE = ["log_value_gap", "log_parcel_m2", "parcel_far", "floors", "log_footprint", "year_built",
              "area_rel_price_T", "n_complex_500m_T", "log_dist_complex_T", "city_complex_rate_T"]
# Tried 2026-11-09 for small developer complexes: no gain over 3 test windows (163 vs 164 found@5%),
# so the model keeps FEATS_BASE. Kept for the report and for when real plan rights replace the proxy.
FEATS_EXP = FEATS_BASE + ["log_est_units", "local_new_far", "far_gap", "log_value_gap_local", "price_x_far"]
FEATS_RIGHTS = FEATS_BASE + ["plan_units_per_dunam_T", "has_approved_plan_T", "rights_gap_T"]
FEATS_PEND = FEATS_RIGHTS + ["pending_plan_T"]
# 2026-11-09, 3 windows found@5%: base 163, +plan rights 163, +pending plans 178 (2024-26: 97 -> 121).
# Pending plans cover 51% of 2024-26 complexes vs 15% in 2018-20, so the signal is strongest for today's forecast.
FEATS = FEATS_PEND
WINDOWS = [([2008, 2011, 2014], 2017), ([2008, 2011, 2014, 2017], 2020), (TRAIN_T, TEST_T)]


def load_deals():
    out = []
    for f in (RAW / "nadlan").glob("*.xlsx"):
        code = next((v for k, v in CITY.items() if k in f.stem), None)
        if code is None:
            continue
        d = pd.read_excel(f, usecols=["DEALDATETIME", "GUSH", "DEALNATUREDESCRIPTION", "DEALNATURE",
                                      "DEALAMOUNT", "BUILDINGYEAR", "BUILDINGFLOORS"])
        d["city"] = code
        out.append(d)
    d = pd.concat(out, ignore_index=True)
    g = d["GUSH"].astype(str).str.split("-", expand=True)
    d["pkey"] = g[0].str.strip() + "-" + g[1].str.strip()
    d["year"] = pd.to_datetime(d["DEALDATETIME"], errors="coerce").dt.year
    d["amount"] = pd.to_numeric(d["DEALAMOUNT"].astype(str).str.replace(",", ""), errors="coerce")
    d["apt"] = d["DEALNATUREDESCRIPTION"].isin(["דירה בבית קומות", "דירה"]) & d["DEALNATURE"].between(25, 300)
    d["ppm2"] = (d["amount"] / d["DEALNATURE"]).where(d["apt"])
    grp = d.groupby(["city", "year"])["ppm2"].transform
    ok = d["ppm2"].between(grp(lambda s: s.quantile(0.02)), grp(lambda s: s.quantile(0.98)))
    d["rel"] = (d["ppm2"] / grp("median")).where(ok)  # relative to own city that year
    return d


def build():
    deals = load_deals()
    deals.to_pickle(RAW / "deals_all.pkl")
    print("deals:", len(deals), "apartment price points:", deals.rel.notna().sum())
    codes = ",".join(map(str, CITY.values()))
    par = gpd.read_file(RAW / "parcels_il" / "PARCEL_ALL.shp", where=f"LOCALITY_I IN ({codes})",
                        columns=["GUSH_NUM", "PARCEL", "LOCALITY_I", "SHAPE_AREA"])
    par["pkey"] = par.GUSH_NUM.astype(int).astype(str) + "-" + par.PARCEL.astype(int).astype(str)
    par = par.rename(columns={"LOCALITY_I": "city", "SHAPE_AREA": "parcel_m2"})[["pkey", "city", "parcel_m2", "geometry"]]
    print("parcels:", len(par))

    bbox = tuple(par.to_crs(4326).total_bounds)
    b = gpd.read_file(RAW / "osm" / "gis_osm_buildings_a_free_1.shp", bbox=bbox, columns=["osm_id", "type"]).to_crs(CRS)
    b["footprint_m2"] = b.area
    b = b[b.footprint_m2 >= 80]
    pt = gpd.GeoDataFrame(b[["osm_id"]], geometry=b.representative_point(), crs=CRS)
    j = gpd.sjoin(pt, par, predicate="within").drop_duplicates("osm_id")
    b = b.merge(j[["osm_id", "pkey", "city", "parcel_m2"]], on="osm_id")
    print("buildings in cities:", len(b))

    # year built / floors per parcel from deal records (median; max year flags rebuilt parcels)
    ya = deals.assign(BUILDINGYEAR=deals.BUILDINGYEAR.where(deals.BUILDINGYEAR.between(1880, 2026)),
                      BUILDINGFLOORS=deals.BUILDINGFLOORS.where(deals.BUILDINGFLOORS.between(1, 80)))
    pp = ya.groupby("pkey").agg(year_built=("BUILDINGYEAR", "median"), year_max=("BUILDINGYEAR", "max"),
                                floors=("BUILDINGFLOORS", "median"))
    b = b.merge(pp, left_on="pkey", right_index=True, how="left")
    b = b[~(b.floors < 2)]  # drop known 1-floor; unknown kept
    far = (b.footprint_m2 * b.floors.fillna(b.floors.median())).groupby(b.pkey).sum() / b.groupby("pkey").parcel_m2.first()
    b["parcel_far"] = b.pkey.map(far)

    c = complexes()
    pt = gpd.GeoDataFrame(b[["osm_id"]], geometry=b.representative_point(), crs=CRS)
    jl = gpd.sjoin(pt, c[["MisparProj", "decl_year", "geometry"]], predicate="within").drop_duplicates("osm_id")
    b = b.merge(jl[["osm_id", "MisparProj", "decl_year"]].rename(columns={"MisparProj": "complex_id"}), on="osm_id", how="left")
    b["label"] = b.complex_id.notna().astype(int)
    # ponytail: parcel-level proxy; a deal with build year after declaration = new tower on that parcel
    b["post_renewal"] = (b.label == 1) & (b.year_max > b.decl_year)
    b = gpd.GeoDataFrame(b, geometry="geometry", crs=CRS)
    b.to_file(D / "buildings_all.gpkg", driver="GPKG")
    s = b.groupby("city").agg(buildings=("osm_id", "size"), positives=("label", "sum"),
                              year_known=("year_built", lambda x: x.notna().mean()))
    print(s.round(2).to_string())


def complexes():
    c = gpd.read_file(next((RAW / "declared_projects").rglob("*.shp"))).to_crs(CRS)
    meta = pd.read_csv(RAW / "complexes.csv")
    meta["decl_year"] = pd.to_datetime(meta["TaarichHachraza"], errors="coerce", dayfirst=True).dt.year
    return c.merge(meta[["MisparMitham", "decl_year"]], left_on="MisparProj", right_on="MisparMitham").dropna(subset=["decl_year"])


def setup():
    b = gpd.read_file(D / "buildings_all.gpkg")
    b = b[~b.post_renewal.astype(bool) & ~((b.label == 1) & b.decl_year.isna())].copy()
    deals = pd.read_pickle(RAW / "deals_all.pkl").dropna(subset=["rel"])
    pt = gpd.GeoDataFrame(b[["osm_id", "pkey"]], geometry=b.representative_point(), crs=CRS)
    src = pt.drop_duplicates("pkey")[["pkey", "geometry"]]
    buf = pt[["osm_id", "geometry"]].copy(); buf["geometry"] = buf.buffer(RADIUS)
    near = gpd.sjoin(buf, src, predicate="contains")[["osm_id", "pkey"]]
    return b, pt.set_index("osm_id"), deals, near, complexes(), plan_join(pt)


def plan_join(pt):
    """Building -> covering XPLAN plans, with dates and housing-unit quantities (empty if not downloaded)."""
    f = RAW / "plans.gpkg"
    if not f.exists():
        return pd.DataFrame(columns=["osm_id", "approved", "received", "units", "delta", "dunam"])
    p = gpd.read_file(f)
    p["units"] = pd.to_numeric(p.pq_authorised_quantity_120, errors="coerce")
    p["delta"] = pd.to_numeric(p.quantity_delta_120, errors="coerce")
    p["dunam"] = p.area / 1000
    p["approved"] = pd.to_datetime(p.pl_date_8, errors="coerce").dt.year
    p["received"] = pd.to_datetime(p.receiving_date, errors="coerce").dt.year
    p = p[(p.dunam > 0) & (p.dunam < 1000)]  # ponytail: skip city-wide outline plans, density there means nothing
    j = gpd.sjoin(pt[["osm_id", "geometry"]], p[["approved", "received", "units", "delta", "dunam", "geometry"]],
                  predicate="within")
    return pd.DataFrame(j.drop(columns=["geometry", "index_right"]))


def snapshot(T, b, pt, deals, near, c, pj):
    s = b[~((b.label == 1) & (b.decl_year <= T))]
    s = s[s.year_built.isna() | (s.year_built <= T)].copy()
    s["y"] = ((s.label == 1) & (s.decl_year > T) & (s.decl_year <= T + H)).astype(int)
    par = deals[deals.year < T].groupby("pkey").agg(rel=("rel", "median"), n=("rel", "size"))
    k = near.merge(par, left_on="pkey", right_index=True)
    w = (k.rel * k.n).groupby(k.osm_id).sum() / k.groupby("osm_id").n.sum()
    s["area_rel_price_T"] = s.osm_id.map(w)
    cT = c[c.decl_year <= T]
    p = pt.loc[s.osm_id]
    s["log_dist_complex_T"] = np.log1p(p.distance(cT.union_all()).values) if len(cT) else np.log1p(20000)
    cnt = gpd.sjoin(gpd.GeoDataFrame(geometry=p.buffer(500).values, crs=CRS).reset_index(), cT[["geometry"]],
                    predicate="intersects").groupby("index").size()
    s["n_complex_500m_T"] = cnt.reindex(range(len(s)), fill_value=0).values
    # how active the city already is (complexes declared so far per 1000 buildings)
    s["city_complex_rate_T"] = s.city.map(_city_rate(cT, b))
    s["log_value_gap"] = np.log1p(s.area_rel_price_T * s.parcel_m2 * (TARGET_FAR - s.parcel_far).clip(lower=0))
    s["log_parcel_m2"], s["log_footprint"] = np.log1p(s.parcel_m2), np.log1p(s.footprint_m2)

    # fewer owners = easier agreement: estimated apartments in the building (~80 m2 each)
    fl = s.floors.fillna(s.groupby("city").floors.transform("median"))
    s["log_est_units"] = np.log1p(s.footprint_m2 * fl / 80)
    # local rights proxy: built density of parcels (re)built in the 20 years before T nearby.
    # ponytail: stands in for real plan rights until iplan data is in
    par_new = b[b.year_built.between(T - 20, T)].groupby("pkey").parcel_far.first()
    k2 = near.merge(par_new.rename("nf"), left_on="pkey", right_index=True)
    s["local_new_far"] = s.osm_id.map(k2.groupby("osm_id").nf.median())
    s["far_gap"] = s.local_new_far - s.parcel_far
    s["log_value_gap_local"] = np.log1p(s.area_rel_price_T * s.parcel_m2 * s.far_gap.clip(lower=0))
    s["price_x_far"] = s.area_rel_price_T * s.parcel_far

    # plan rights known at T (XPLAN: online plans since 2011)
    ap = pj[pj.approved < T]
    dens = (ap.units / ap.dunam).groupby(ap.osm_id).max()
    s["plan_units_per_dunam_T"] = s.osm_id.map(dens)
    s["has_approved_plan_T"] = s.osm_id.isin(ap.osm_id).astype(int)
    cur = (np.expm1(s.log_est_units)).groupby(s.pkey).transform("sum") / s.parcel_m2 * 1000
    s["rights_gap_T"] = s.plan_units_per_dunam_T - cur
    pend = pj[(pj.received < T) & ~(pj.approved < T) & (pj.delta > 0)]
    s["pending_plan_T"] = s.osm_id.isin(pend.osm_id).astype(int)
    return s


def _city_rate(cT, b):
    n = b.groupby("city").size()
    k = b[b.complex_id.isin(cT.MisparProj)].groupby("city").complex_id.nunique()
    return (k.reindex(n.index, fill_value=0) / n * 1000)


def complex_eval(te, col):
    """Fairer complex-level view: best building's within-city percentile per new complex."""
    pct = te.groupby("city")[col].rank(pct=True)
    best = pct[te.y == 1].groupby(te.loc[te.y == 1, "complex_id"]).max()
    auc = np.mean([roc_auc_score(g.y, g[col]) for _, g in te.groupby("city") if 0 < g.y.sum() < len(g)])
    return {"complexes": len(best), "found@5%": int((best >= .95).sum()), "found@10%": int((best >= .90).sum()),
            "median best pct": round(best.median(), 3), "within-city AUC": round(auc, 3)}


def fit(tr, feats):
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300,
                                          class_weight="balanced", random_state=0).fit(tr[feats], tr.y)


def evaluate(parts, feature_sets):
    """Backtest every feature set on all 3 windows; one window alone is too noisy to trust."""
    snaps = {T: snapshot(T, *parts) for T in sorted({t for w in WINDOWS for t in w[0] + [w[1]]})}
    rows = []
    for train_T, test_T in WINDOWS:
        tr, te = pd.concat([snaps[t] for t in train_T]), snaps[test_T].copy()
        te["random"] = np.random.default_rng(0).random(len(te))
        for name, feats in feature_sets.items():
            te[name] = fit(tr, feats).predict_proba(te[feats])[:, 1]
        for name in ["random", *feature_sets]:
            rows.append({"test": f"{test_T}->{test_T + 1}-{test_T + H}", "model": name, **complex_eval(te, name)})
    r = pd.DataFrame(rows)
    print(r.to_string(index=False))
    print("\ntotal over windows:\n", r.groupby("model")[["complexes", "found@5%", "found@10%"]].sum().to_string())
    return snaps


def train():
    parts = setup()
    snaps = evaluate(parts, {"base": FEATS_BASE, "plan_rights": FEATS_RIGHTS, "rights+pending": FEATS_PEND})
    tr, te = pd.concat([snaps[T] for T in TRAIN_T]), snaps[TEST_T]
    gbm = fit(tr, FEATS)
    te["score"] = gbm.predict_proba(te[FEATS])[:, 1]
    rng = np.random.default_rng(0)
    report("random", te.y, rng.random(len(te)), te)
    report("gbm all", te.y, te.score.values, te)
    t = te[te.city == 5000]
    report("gbm TLV", t.y, t.score.values, t)
    print("\nper city (test): positives / found in city's own top-5%")
    for city, g in te.groupby("city"):
        if g.y.sum():
            top = g.nlargest(max(1, len(g) // 20), "score")
            print(f"  {city:5d}  pos {g.y.sum():4d}  complexes {g.loc[g.y == 1, 'complex_id'].nunique():3d}  "
                  f"found {top.loc[top.y == 1, 'complex_id'].nunique():3d}")
    imp = permutation_importance(gbm, te[FEATS], te.y, scoring="average_precision", n_repeats=3, random_state=0)
    print("\nimportance (drop in AP):\n", pd.Series(imp.importances_mean, FEATS).sort_values(ascending=False).round(4).to_string())
    gpd.GeoDataFrame(te[["osm_id", "city", "pkey", "score", "y", "complex_id"] + FEATS], geometry=te.geometry,
                     crs=CRS).to_file(D / "predictions_all_2023.gpkg", driver="GPKG")


def forecast(T=2026):
    """Real forecast: train on every snapshot whose 3-year outcome is known (<=2023), score today."""
    parts = setup()
    tr = pd.concat([snapshot(t, *parts) for t in TRAIN_T + [TEST_T]])
    fc = snapshot(T, *parts)  # buildings not declared by T; outcome unknown
    gbm = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300,
                                         class_weight="balanced", random_state=0).fit(tr[FEATS], tr.y)
    fc["score"] = gbm.predict_proba(fc[FEATS])[:, 1]
    fc["y"] = 0
    print(f"trained on {len(tr)} rows ({tr.y.sum()} positives); scored {len(fc)} buildings for {T + 1}-{T + H}")
    print(fc.groupby("city").score.describe()[["count", "mean", "max"]].round(3).to_string())
    gpd.GeoDataFrame(fc[["osm_id", "city", "pkey", "score", "y", "complex_id"] + FEATS], geometry=fc.geometry,
                     crs=CRS).to_file(D / f"predictions_forecast_{T}.gpkg", driver="GPKG")


if __name__ == "__main__":
    {"build": build, "train": train, "forecast": forecast}[sys.argv[1]]()

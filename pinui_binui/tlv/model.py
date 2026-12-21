"""Tel Aviv: which buildings will enter urban renewal in the next 3 years?

Time-honest snapshots: at year T a building is a candidate if it existed and had not entered renewal;
features use only data from before T. Target: first renewal event (declaration or redevelopment plan)
in T+1..T+3.
  python tlv/model.py eval       -> 3-window backtest vs baselines, data/tlv/predictions_<last snapshot>.gpkg
  python tlv/model.py forecast   -> train on all known outcomes, data/tlv/forecast_2026.gpkg
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).parent.parent / "data"
RAW, D = ROOT / "raw", ROOT / "tlv"
CRS, H, R = 2039, 3, 300
# last target window must end by 2025: 2026 events are incomplete (39 so far vs 171 in 2025; plans show up with a lag)
SNAPS = [2010, 2013, 2016, 2019, 2022]
WINDOWS = [(SNAPS[:i], SNAPS[i]) for i in range(2, len(SNAPS))]  # train on earlier snapshots, test on the next
# ponytail: year each line's route was approved/public, approximate; refine from TAMA 23A / TAMA 70 dates
RAIL_KNOWN = {"dist_red": 2010, "dist_purple": 2016, "dist_green": 2017, "dist_metro": 2021}
# zone_name (TAMA 38 policy zone) dropped 2026-11-16: plan 9086 took effect 22 Apr 2020 (now cancelled), so it was
# future information for the snapshots before 2020
CATS = ["landuse"]
BUILDING = ["year", "floors", "height", "footprint_m2", "est_units", "pillars", "asbestos",
            "parcel_m2", "parcel_far", "n_bldg_parcel", "preserved"] + CATS
PLACE = ["share_70plus", "pop_per_dunam", "arnona_zone", "dist_rail_T"]
# dropped 2026-11-16 (docs-explain data check): turnover_T, newunits_300m_T (= newbuild_300m_T), plan_density_T (99.9% empty);
# tama38_T and newbuild_300m_T too: the city permits layer only holds recent files (1 request in 2012, 35 in 2017,
# 795+ a year from 2020), so they were ~0 in every training snapshot and large only in the test year
MARKET = ["rel_price_T", "price_trend_T"]
ACTIVITY = ["n_events_300m_T", "dist_event_T"]
FEATS = BUILDING + PLACE + MARKET + ACTIVITY
V1_LIKE = ["year", "floors", "footprint_m2", "parcel_m2", "parcel_far", "rel_price_T", "n_events_300m_T", "dist_event_T"]


def setup():
    b = gpd.read_file(D / "buildings.gpkg")
    b = b[~b.undated_complex.astype(bool) & ~b.oversized_complex.astype(bool)]
    b = b[~(b.floors > 20)]  # towers: never Pinui Binui candidates (0 positives)
    # impossible values -> missing (the model handles NaN): height off by floor count, built area/plot from a wrong plot match
    # height = ground to top (2019 survey), floors leaves out the ground/pillar floor: fit is 3.6 m + 3.45 m x floors.
    # Too low: under the 2.50 m legal room height (new buildings measured before completion, wrong floor counts).
    # Too high: more than 4 m floors + 12 m for a tall lobby/shop floor and a roof floor (slope or survey errors).
    b.loc[(b.height < 2.5 * b.floors) | (b.height > 4 * b.floors + 12), "height"] = np.nan
    b.loc[b.parcel_far > 15, "parcel_far"] = np.nan
    b.loc[b.footprint_m2 > b.parcel_m2, ["parcel_m2", "parcel_far"]] = np.nan  # building bigger than its plot: wrong match (323)
    # Pinui Binui is about housing: plans on public/commercial lots are other redevelopment (32% of plan events).
    # Filtered per snapshot on zoning as of T (today's zoning was often set by the plan being predicted)
    b = b.reset_index(drop=True)
    b["resid"] = b.landuse.fillna("").str.contains("מגורים")
    names = {}  # code -> class name, so the export can write the words the model saw
    for c in CATS:  # stable integer codes from residential lots; rare classes -> "other"
        top = b.loc[b.resid, c].value_counts().index[:15]
        cat = pd.Categorical(b[c].where(b[c].isin(top), "other"))
        b[c], names[c] = cat.codes, dict(enumerate(cat.categories))
    pt = gpd.GeoDataFrame(b[["oid_mivne"]], geometry=b.representative_point(), crs=CRS)
    buf = gpd.GeoDataFrame(b[["oid_mivne"]], geometry=pt.buffer(R), crs=CRS)

    # deals placed on parcels (gush+helka), parcels located by centroid
    d = pd.read_pickle(RAW / "nadlan_tlv.pkl")
    d = d[d.DEALNATUREDESCRIPTION.isin(["דירה בבית קומות", "דירה"])].copy()
    d["amount"] = pd.to_numeric(d.DEALAMOUNT.astype(str).str.replace(",", ""), errors="coerce")
    d["yr"] = pd.to_datetime(d.DEALDATETIME, errors="coerce").dt.year
    d = d[d.DEALNATURE.between(25, 300) & d.yr.between(1998, 2026)]
    d["ppm2"] = d.amount / d.DEALNATURE
    q = d.groupby("yr").ppm2.transform
    d = d[d.ppm2.between(q(lambda s: s.quantile(.02)), q(lambda s: s.quantile(.98)))]
    d["rel"] = d.ppm2 / q("median")
    g = d.GUSH.astype(str).str.split("-", expand=True)
    d["parcel"] = pd.to_numeric(g[0] + g[1], errors="coerce")
    par = gpd.read_file(RAW / "tlv_parcels.geojson", columns=["ms_gush_vechelka"]).set_crs(CRS, allow_override=True)
    par["parcel"] = pd.to_numeric(par.ms_gush_vechelka, errors="coerce")
    par = gpd.GeoDataFrame(par[["parcel"]], geometry=par.representative_point(), crs=CRS).drop_duplicates("parcel")
    near_par = gpd.sjoin(buf, par[par.parcel.isin(d.parcel)], predicate="contains")[["oid_mivne", "parcel"]]
    near_bld = gpd.sjoin(buf, pt.rename(columns={"oid_mivne": "other"}), predicate="contains")[["oid_mivne", "other"]]
    return dict(b=b, pt=pt.set_index("oid_mivne").geometry, d=d, near_par=near_par, near_bld=near_bld, names=names)


def as_of(T, s, P, year, cols):
    """Facts set after T (zoning, plots) are unknown at T. A gap would itself flag "plan coming",
    so borrow them from the nearest building whose facts already existed."""
    late = s[year] > T
    if late.any():
        pre = P["b"][~(P["b"][year] > T)].dropna(subset=cols)
        ok = gpd.GeoDataFrame(pre[cols], geometry=P["pt"].loc[pre.oid_mivne].values, crs=CRS)
        q = gpd.GeoDataFrame(geometry=P["pt"].loc[s.oid_mivne[late]].values, crs=CRS, index=s.index[late])
        s.loc[late, cols] = gpd.sjoin_nearest(q, ok, how="left").groupby(level=0)[cols].first()


def snapshot(T, P):
    b = P["b"]
    s = b[(b.event_year.isna() | (b.event_year > T)) & (b.year.isna() | (b.year <= T))].copy()
    s["y"] = s.event_year.between(T + 1, T + H).astype(int)
    s["T"] = T
    as_of(T, s, P, "landuse_year", ["landuse", "resid"])
    as_of(T, s, P, "parcel_year", ["parcel_m2", "parcel_far", "n_bldg_parcel"])
    s.loc[s.preserved_year > T, "preserved"] = 0  # listed by a later plan = not listed at T
    s = s[s.resid.astype(bool)]  # residential at T
    o = s.oid_mivne

    d = P["d"]
    def area_rel(lo, hi):
        pr = d[(d.yr >= lo) & (d.yr < hi)].groupby("parcel").rel.agg(["median", "size"])
        k = P["near_par"].merge(pr, left_on="parcel", right_index=True)
        return (k["median"] * k["size"]).groupby(k.oid_mivne).sum() / k.groupby("oid_mivne")["size"].sum()
    s["rel_price_T"] = o.map(area_rel(T - 5, T))
    s["price_trend_T"] = s.rel_price_T / o.map(area_rel(T - 10, T - 5))

    ev = b.loc[(b.event_year <= T) & b.resid, "oid_mivne"]  # ponytail: same set as before the filter moved; try all events
    nb = P["near_bld"][P["near_bld"].other.isin(ev)]
    s["n_events_300m_T"] = o.map(nb.groupby("oid_mivne").size()).fillna(0)
    evp = P["pt"].loc[ev]
    s["dist_event_T"] = P["pt"].loc[o].distance(evp.union_all()).values if len(evp) else 5000
    # renewals pile up over time (avg 0.21 nearby in 2011, 5.5 in 2026): rank within the year so T values compare
    for c in ("n_events_300m_T", "dist_event_T"):
        s[c] = s[c].rank(pct=True, method="min")  # ties take the lowest rank: "no renewal nearby" stays ~0 every year
    known = [c for c, yr in RAIL_KNOWN.items() if yr <= T]
    s["dist_rail_T"] = s[known].min(axis=1) if known else np.nan
    return s


class Model:
    """Gradient boosting that skips features with no information in the training window
    (e.g. plan density before online plans existed)."""
    def __init__(self, tr, feats):
        self.feats = [f for f in feats if tr[f].nunique() > 1]
        self.m = HistGradientBoostingClassifier(
            max_depth=4, learning_rate=0.05, max_iter=300, l2_regularization=1.0,
            categorical_features=[f in CATS for f in self.feats], class_weight="balanced",
            random_state=0).fit(tr[self.feats], tr.y)

    def predict(self, df):
        return self.m.predict_proba(df[self.feats])[:, 1]


def fit(tr, feats):
    return Model(tr, feats)


def metrics(te, col):
    y, p = te.y, te[col]
    order = np.argsort(-p.values)
    pct = p.rank(pct=True)
    best = pct[y == 1].groupby(te.loc[y == 1, "event_id"]).max()
    return {"AUC": round(roc_auc_score(y, p), 3), "AP": round(average_precision_score(y, p), 3),
            "base": round(y.mean(), 3), "hits@100": int(y.values[order[:100]].sum()),
            "hits@500": int(y.values[order[:500]].sum()), "events": len(best),
            "events@5%": int((best >= .95).sum()), "events@10%": int((best >= .90).sum())}


def evaluate():
    P = setup()
    snaps = {T: snapshot(T, P) for T in SNAPS}
    rows, last = [], None
    for train_T, test_T in WINDOWS:
        tr, te = pd.concat([snaps[t] for t in train_T]), snaps[test_T].copy()
        te["random"] = np.random.default_rng(0).random(len(te))
        # simple rule: old, big plot, little built
        te["rule"] = (te.year.fillna(1970) < 1975).astype(int) + te.parcel_m2.rank(pct=True).fillna(.5) -te.parcel_far.rank(pct=True).fillna(.5)
        for name, feats in [("v1-like", V1_LIKE), ("no landuse", [f for f in FEATS if f != "landuse"]), ("tlv full", FEATS)]:
            te[name] = fit(tr, feats).predict(te)
        for name in ["random", "rule", "v1-like", "no landuse", "tlv full"]:
            rows.append({"window": f"{test_T}->{test_T + 1}-{test_T + H}", "train pos": int(tr.y.sum()),
                         "model": name, **metrics(te, name)})
        last = (tr, te)
    r = pd.DataFrame(rows)
    print(r.to_string(index=False))
    print("\ntotals:\n", r.groupby("model")[["events", "events@5%", "events@10%", "hits@100"]].sum().to_string())

    tr, te = last
    m = fit(tr, FEATS)
    te["score"] = m.predict(te)
    imp = permutation_importance(m.m, te[m.feats], te.y, scoring="average_precision", n_repeats=5, random_state=0)
    print(f"\nimportance on {SNAPS[-1] + 1}-{SNAPS[-1] + H} (drop in AP):\n",
          pd.Series(imp.importances_mean, m.feats).sort_values(ascending=False).round(4).to_string())
    save(te, f"predictions_{SNAPS[-1]}.gpkg")


def forecast(T=2026):
    P = setup()
    tr = pd.concat([snapshot(t, P) for t in SNAPS])  # all snapshots whose 3-year outcome is known
    fc = snapshot(T, P)
    fc["score"] = fit(tr, FEATS).predict(fc)
    fc["y"] = 0
    print(f"trained on {len(tr)} rows ({tr.y.sum()} positives); scored {len(fc)} buildings for {T + 1}-{T + H}")
    save(fc, f"forecast_{T}.gpkg")


def save(s, name):
    cols = ["oid_mivne", "score", "y", "event_id", "event_kind", "event_year", "T"] + FEATS
    gpd.GeoDataFrame(s[cols], geometry=s.geometry, crs=CRS).to_file(D / name, driver="GPKG")
    print("saved", D / name)


if __name__ == "__main__":
    {"eval": evaluate, "forecast": forecast}[sys.argv[1]]()

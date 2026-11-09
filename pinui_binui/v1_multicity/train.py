"""Baseline: will a Tel Aviv building be declared Pinui Binui in the next 3 years?

Time-honest backtest: each snapshot year T uses only info known at T
(deals before T, complexes declared <= T, permits opened before T).
Train on snapshots 2008..2020, test on 2023 -> declared 2024-2026.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.inspection import permutation_importance
from add_prices import load_deals, RADIUS, TARGET_FAR

D = Path(__file__).parent.parent / "data" / "v1"  # derived v1 outputs
RAW = D.parent / "raw"  # shared raw data
CRS = 2039
H = 3
TRAIN_T, TEST_T = [2008, 2011, 2014, 2017, 2020], 2023
FEATS = ["log_value_gap", "log_parcel_m2", "parcel_far", "floors_filled", "log_footprint", "height",
         "year_filled", "area_rel_price_T", "preserved", "tama38_before_T", "n_complex_500m_T", "log_dist_complex_T"]


def setup():
    b = gpd.read_file(D / "buildings.gpkg")
    b = b[(b.floors_filled >= 2) & (b.footprint_m2 >= 80) & ~b.post_renewal.astype(bool)]
    b = b[~((b.label == 1) & b.decl_year.isna())].copy()  # unknown timing: drop
    pt = gpd.GeoDataFrame(b[["oid_mivne", "ms_gush_vechelka"]], geometry=b.representative_point(), crs=CRS)

    # parcels within RADIUS of each building (fixed), parcel prices recomputed per T
    d = load_deals()
    src = pt.drop_duplicates("ms_gush_vechelka")[["ms_gush_vechelka", "geometry"]]
    buf = pt[["oid_mivne", "geometry"]].copy(); buf["geometry"] = buf.buffer(RADIUS)
    near = gpd.sjoin(buf, src, predicate="contains")[["oid_mivne", "ms_gush_vechelka"]]

    c = gpd.read_file(next((RAW / "declared_projects").rglob("*.shp"))).to_crs(CRS)
    meta = pd.read_csv(RAW / "complexes.csv")
    meta["decl_year"] = pd.to_datetime(meta["TaarichHachraza"], errors="coerce", dayfirst=True).dt.year
    c = c.merge(meta[["MisparMitham", "decl_year"]], left_on="MisparProj", right_on="MisparMitham").dropna(subset=["decl_year"])

    perm = gpd.read_file(RAW / "tlv_permits.geojson").set_crs(CRS, allow_override=True)
    perm = perm[perm["sw_tama_38"].astype(str).str.strip().eq("כן")]
    perm["yr"] = pd.to_datetime(perm["open_request"], unit="ms", errors="coerce").dt.year
    tp = gpd.sjoin(pt[["oid_mivne", "geometry"]], perm[["yr", "geometry"]], predicate="within")
    return b, pt, d, near, c, tp


def snapshot(T, b, pt, d, near, c, tp):
    s = b[~((b.label == 1) & (b.decl_year <= T))]                 # not declared yet
    s = s[s.year_filled.isna() | (s.year_filled <= T)].copy()     # existed at T
    s["y"] = ((s.label == 1) & (s.decl_year > T) & (s.decl_year <= T + H)).astype(int)

    dd = d[d.year < T]
    par = dd.groupby("parcel").agg(rel=("rel", "median"), n=("rel", "size"))
    k = near.merge(par, left_on="ms_gush_vechelka", right_index=True)
    w = (k.rel * k.n).groupby(k.oid_mivne).sum() / k.groupby("oid_mivne").n.sum()
    s["area_rel_price_T"] = s.oid_mivne.map(w)

    s["tama38_before_T"] = s.oid_mivne.isin(tp[tp.yr < T].oid_mivne).astype(int)
    cT = c[c.decl_year <= T]
    p = pt.set_index("oid_mivne").loc[s.oid_mivne]
    if len(cT):
        s["log_dist_complex_T"] = np.log1p(p.distance(cT.union_all()).values)
        cnt = gpd.sjoin(gpd.GeoDataFrame(geometry=p.buffer(500).values, crs=CRS).reset_index(), cT[["geometry"]],
                        predicate="intersects").groupby("index").size()
        s["n_complex_500m_T"] = cnt.reindex(range(len(s)), fill_value=0).values
    else:
        s["log_dist_complex_T"], s["n_complex_500m_T"] = np.log1p(20000), 0

    # value gap at T prices (relative units, comparable across years)
    s["log_value_gap"] = np.log1p(s.area_rel_price_T * s.parcel_m2 * (TARGET_FAR - s.parcel_far).clip(lower=0))
    s["log_parcel_m2"], s["log_footprint"] = np.log1p(s.parcel_m2), np.log1p(s.footprint_m2)
    s["preserved"] = s.preserved.astype(int)
    s["T"] = T
    return s


def report(name, y, p, s):
    order = np.argsort(-p)
    hits = {k: int(y.values[order[:k]].sum()) for k in (100, 500, 1000)}
    top = s.iloc[order[:1000]]
    cx_hit = top.loc[top.y == 1, "complex_id"].nunique()
    cx_all = s.loc[s.y == 1, "complex_id"].nunique()
    print(f"{name:10s} AUC {roc_auc_score(y, p):.3f}  AP {average_precision_score(y, p):.3f} (base {y.mean():.3f})  "
          f"hits@100/500/1000 {hits[100]}/{hits[500]}/{hits[1000]}  complexes found in top-1000: {cx_hit}/{cx_all}")


def main():
    parts = setup()
    tr = pd.concat([snapshot(T, *parts) for T in TRAIN_T])
    te = snapshot(TEST_T, *parts)
    print(f"train rows {len(tr)} (positives {tr.y.sum()}), test rows {len(te)} (positives {te.y.sum()})")

    X, Xt = tr[FEATS].astype(float), te[FEATS].astype(float)
    logit = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(max_iter=2000, class_weight="balanced")).fit(X, tr.y)
    gbm = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300,
                                         class_weight="balanced", random_state=0).fit(X, tr.y)
    rng = np.random.default_rng(0)
    report("random", te.y, rng.random(len(te)), te)
    report("value_gap", te.y, Xt.log_value_gap.fillna(0).values, te)
    report("logistic", te.y, logit.predict_proba(Xt)[:, 1], te)
    report("gbm", te.y, gbm.predict_proba(Xt)[:, 1], te)

    coef = pd.Series(logit[-1].coef_[0], FEATS).sort_values()
    print("\nlogistic coefficients (standardized):\n", coef.round(2).to_string())
    imp = permutation_importance(gbm, Xt, te.y, scoring="average_precision", n_repeats=5, random_state=0)
    print("\ngbm permutation importance on test (drop in AP):\n",
          pd.Series(imp.importances_mean, FEATS).sort_values(ascending=False).round(4).to_string())

    te["score"] = gbm.predict_proba(Xt)[:, 1]
    out = gpd.GeoDataFrame(te[["oid_mivne", "ms_gush_vechelka", "score", "y", "complex_id"] + FEATS],
                           geometry=te.geometry, crs=CRS)
    out.to_file(D / "predictions_2023.gpkg", driver="GPKG")
    print("\nsaved", D / "predictions_2023.gpkg")


if __name__ == "__main__":
    main()

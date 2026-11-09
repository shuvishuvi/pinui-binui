"""Why did the backtest miss complexes? Complex-level comparison of found vs missed (2024-26)."""
from pathlib import Path
import geopandas as gpd
import pandas as pd
from multicity import complexes, CITY, TEST_T, H

D = Path(__file__).parent.parent / "data" / "v1"  # derived v1 outputs
RAW = D.parent / "raw"  # shared raw data
pd.set_option("display.width", 160)


def main():
    te = gpd.read_file(D / "predictions_all_2023.gpkg", ignore_geometry=True)
    te["pct"] = te.groupby("city").score.rank(pct=True)
    b = gpd.read_file(D / "buildings_all.gpkg", ignore_geometry=True,
                      columns=["osm_id", "year_built", "floors", "complex_id", "post_renewal"])
    te = te.drop(columns=["floors", "year_built"], errors="ignore").merge(
        b[["osm_id", "year_built", "floors"]], on="osm_id", how="left")

    pos = te[te.y == 1]
    cx = pos.groupby("complex_id").agg(
        city=("city", "first"), n_bldg=("osm_id", "size"), best_pct=("pct", "max"), med_pct=("pct", "median"),
        year_known=("year_built", lambda s: s.notna().mean()), floors_known=("floors", lambda s: s.notna().mean()),
        price_known=("area_rel_price_T", lambda s: s.notna().mean()),
        year=("year_built", "median"), floors=("floors", "median"), parcel_m2=("log_parcel_m2", "median"),
        rel_price=("area_rel_price_T", "median"), far=("parcel_far", "median"),
        dist_prev=("log_dist_complex_T", "median"), n_prev_500=("n_complex_500m_T", "median"))
    cx["found"] = cx.best_pct >= 0.95
    meta = pd.read_csv(RAW / "complexes.csv")
    meta["MisparMitham"] = meta.MisparMitham.astype(float)
    cx = cx.join(meta.set_index("MisparMitham")[["Maslul", "Status", "YachadKayam", "YachadMutza"]])
    for col in ["YachadKayam", "YachadMutza"]:
        cx[col] = pd.to_numeric(cx[col], errors="coerce")
    cx["multiplier"] = cx.YachadMutza / cx.YachadKayam
    cx["Maslul"] = cx.Maslul.str.strip()
    cx.to_csv(D / "backtest_complexes.csv", encoding="utf-8-sig")

    print(f"complexes in test: {len(cx)}, found {cx.found.sum()}, missed {(~cx.found).sum()}\n")
    num = ["n_bldg", "best_pct", "year_known", "floors_known", "price_known", "year", "floors", "parcel_m2",
           "rel_price", "far", "dist_prev", "n_prev_500", "YachadKayam", "multiplier"]
    print("median by outcome:\n", cx.groupby("found")[num].median().T.round(2), "\n")
    print("by track (Maslul):\n", cx.groupby("Maslul").found.agg(["size", "mean"]).round(2), "\n")
    print("by city:\n", cx.groupby("city").found.agg(["size", "sum", "mean"]).sort_values("size", ascending=False).round(2), "\n")
    print("missed by how far off (best building percentile):\n",
          pd.cut(cx.loc[~cx.found, "best_pct"], [0, .5, .8, .9, .95]).value_counts().sort_index(), "\n")
    print("data gap: complexes with NO year built on any building:",
          int((cx.year_known == 0).sum()), "| found among them:", int(cx.loc[cx.year_known == 0, "found"].sum()))
    print("first in neighbourhood (no earlier complex within 500 m):",
          int((cx.n_prev_500 == 0).sum()), "| found among them:", int(cx.loc[cx.n_prev_500 == 0, "found"].sum()))

    # complexes declared in the test window that never reached the scored set
    c = complexes()
    c = c[(c.decl_year > TEST_T) & (c.decl_year <= TEST_T + H) & c.SemelYeshuv.isin(CITY.values())] \
        if "SemelYeshuv" in c else c[(c.decl_year > TEST_T) & (c.decl_year <= TEST_T + H)]
    c = c[c.Yeshuv.str.strip().isin(set(meta.loc[meta.SemelYeshuv.isin(CITY.values()), "Yeshuv"].str.strip()))]
    lost = c[~c.MisparProj.isin(cx.index)]
    inb = b[b.complex_id.isin(lost.MisparProj)]
    why = pd.Series("no OSM building >=80 m2 inside", index=lost.MisparProj)
    why[why.index.isin(inb.complex_id)] = "buildings dropped (1 floor / rebuilt / built after 2023)"
    why[why.index.isin(inb.loc[inb.post_renewal.astype(bool), "complex_id"])] = "flagged as already rebuilt"
    print(f"\ncomplexes declared {TEST_T + 1}-{TEST_T + H} in the 20 cities: {len(c)}; scored: {len(cx)}; "
          f"lost before scoring: {len(lost)}")
    print(why.value_counts().to_string())


if __name__ == "__main__":
    main()

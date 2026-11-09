"""Add land-price features from nadlan deals (odata.org.il copy) to data/buildings.gpkg.

Deals have no coordinates but carry gush-helka, so they are placed on TLV parcels.
Prices are made comparable across years as a ratio to the citywide median that year.
"""
from pathlib import Path
import geopandas as gpd
import pandas as pd

D = Path(__file__).parent.parent / "data" / "v1"  # derived v1 outputs
RAW = D.parent / "raw"  # shared raw data
CRS = 2039
RADIUS = 300           # m, "area price" neighbourhood
PRE = 2015             # ponytail: pre-period cutoff so the declaration premium doesn't leak in; per-year in backtest
TARGET_FAR = 4.0       # ponytail: assumed typical TLV renewal FAR; replace with real plan rights from iplan


def load_deals():
    d = pd.read_pickle(RAW / "nadlan_tlv.pkl") if (RAW / "nadlan_tlv.pkl").exists() else \
        pd.read_excel(next(RAW.glob("nadlan/*תל אביב*.xlsx")))
    d = d[d["DEALNATUREDESCRIPTION"].isin(["דירה בבית קומות", "דירה"])].copy()
    d["amount"] = pd.to_numeric(d["DEALAMOUNT"].astype(str).str.replace(",", ""), errors="coerce")
    d["area"] = d["DEALNATURE"]  # nadlan's odd name for apartment m²
    d["year"] = pd.to_datetime(d["DEALDATETIME"], errors="coerce").dt.year
    d = d[d["area"].between(25, 300) & d["year"].between(1998, 2024)]
    d["ppm2"] = d["amount"] / d["area"]
    q = d.groupby("year")["ppm2"].transform
    d = d[d["ppm2"].between(q(lambda s: s.quantile(0.02)), q(lambda s: s.quantile(0.98)))]
    d["rel"] = d["ppm2"] / q("median")  # 1.2 = 20% above city that year
    g = d["GUSH"].astype(str).str.split("-", expand=True)
    d["parcel"] = pd.to_numeric(g[0] + g[1], errors="coerce")
    return d.dropna(subset=["parcel"])


def main():
    d = load_deals()
    city_2024 = d.loc[d.year == 2024, "ppm2"].median()
    print(f"apartment deals: {len(d)}, city median 2024: {city_2024:,.0f} ILS/m2")

    par = d.groupby("parcel").agg(
        parcel_rel_price=("rel", "median"), parcel_n_deals=("rel", "size"),
        parcel_rel_price_pre=("rel", lambda s: s[d.loc[s.index, "year"] < PRE].median()),
        nadlan_year_built=("BUILDINGYEAR", "median"), nadlan_floors=("BUILDINGFLOORS", "median"))

    b = gpd.read_file(D / "buildings.gpkg")
    b["ms_gush_vechelka"] = pd.to_numeric(b["ms_gush_vechelka"], errors="coerce")
    b = b.drop(columns=[c for c in par.columns if c in b], errors="ignore") \
         .merge(par, left_on="ms_gush_vechelka", right_index=True, how="left")

    # area price: deal-weighted mean of parcel medians within RADIUS (works for parcels with no deals)
    pts = b[["oid_mivne", "ms_gush_vechelka", "parcel_n_deals", "parcel_rel_price", "parcel_rel_price_pre"]].copy()
    pts = gpd.GeoDataFrame(pts, geometry=b.representative_point(), crs=CRS)
    src = pts.dropna(subset=["parcel_rel_price"]).drop_duplicates("ms_gush_vechelka")
    buf = pts[["oid_mivne", "geometry"]].copy()
    buf["geometry"] = buf.buffer(RADIUS)
    j = gpd.sjoin(buf, src.drop(columns="oid_mivne"), predicate="contains")
    for col, out in [("parcel_rel_price", "area_rel_price"), ("parcel_rel_price_pre", "area_rel_price_pre")]:
        k = j.dropna(subset=[col])
        w = (k[col] * k["parcel_n_deals"]).groupby(k["oid_mivne"]).sum() / k.groupby("oid_mivne")["parcel_n_deals"].sum()
        b[out] = b["oid_mivne"].map(w)
    b["area_ppm2_2024"] = (b["area_rel_price"] * city_2024).round(-2)

    # fill gaps in the city layer from nadlan
    b["year_filled"] = b["year"].fillna(b["nadlan_year_built"])
    b["floors_filled"] = b["floors"].where(b["floors"] > 0).fillna(b["nadlan_floors"])

    # economic gap: value of the extra floor area a renewal could add (ILS, rough)
    b["value_gap_ils"] = (b["area_ppm2_2024"] * b["parcel_m2"] * (TARGET_FAR - b["parcel_far"]).clip(lower=0)).round(-5)

    b.to_file(D / "buildings.gpkg", driver="GPKG")
    r = b[(b.floors_filled >= 2) & (b.footprint_m2 >= 80) & ~b.post_renewal.astype(bool)]
    print("coverage (share of buildings with value):",
          r[["parcel_rel_price", "area_rel_price", "area_rel_price_pre", "year_filled"]].notna().mean().round(2).to_dict())
    print(r.groupby("label")[["area_rel_price_pre", "area_rel_price", "area_ppm2_2024", "value_gap_ils", "year_filled"]]
          .median().T.round(2))


if __name__ == "__main__":
    main()

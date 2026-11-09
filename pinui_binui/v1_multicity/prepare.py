"""Build one row per Tel Aviv building: features + Pinui Binui label (if polygons present)."""
from pathlib import Path
import geopandas as gpd
import pandas as pd

RAW = Path(__file__).parent.parent / "data" / "raw"
OUT = Path(__file__).parent.parent / "data" / "v1" / "buildings.gpkg"
CRS = 2039  # Israeli TM grid, metres
NOW = 2026


def load(name):
    return gpd.read_file(RAW / f"{name}.geojson").set_crs(CRS, allow_override=True)


def main():
    b = load("tlv_buildings")
    b["year"] = pd.to_numeric(b["year"], errors="coerce").where(lambda s: s.between(1880, NOW))
    b["age"] = NOW - b["year"]
    b["floors"] = pd.to_numeric(b["ms_komot"], errors="coerce")
    b["height"] = pd.to_numeric(b["max_height"], errors="coerce") - pd.to_numeric(b["min_height"], errors="coerce")
    b["footprint_m2"] = b.area
    b["gross_m2"] = b["footprint_m2"] * b["floors"]
    pt = b[["oid_mivne", "geometry"]].copy()
    pt["geometry"] = b.representative_point()

    # parcel: size and how much of it is already built (low FAR = unused rights)
    p = load("tlv_parcels")[["ms_gush_vechelka", "geometry"]]
    p["parcel_m2"] = p.area
    j = gpd.sjoin(pt, p, how="left", predicate="within").drop_duplicates("oid_mivne")
    b = b.merge(j[["oid_mivne", "ms_gush_vechelka", "parcel_m2"]], on="oid_mivne", how="left")
    far = b.groupby("ms_gush_vechelka")["gross_m2"].sum() / b.groupby("ms_gush_vechelka")["parcel_m2"].first()
    b["parcel_far"] = b["ms_gush_vechelka"].map(far)

    # preservation (blocks demolition) and TAMA 38 policy zone
    pres = load("tlv_preservation")[["geometry"]]
    b["preserved"] = b["oid_mivne"].isin(gpd.sjoin(pt, pres, predicate="within")["oid_mivne"])
    zone = load("tlv_tama38_policy")[["zone_name", "geometry"]]
    b = b.merge(gpd.sjoin(pt, zone, predicate="within").drop_duplicates("oid_mivne")[["oid_mivne", "zone_name"]],
                on="oid_mivne", how="left")

    # permits on the building: TAMA 38 = took the other renewal path
    perm = load("tlv_permits")
    perm["tama38"] = perm[["sw_tama_38", "sw_tama_38_chadash", "sw_tama_38_tosefet"]].notna().any(axis=1) & \
        perm[["sw_tama_38", "sw_tama_38_chadash", "sw_tama_38_tosefet"]].astype(str).apply(
            lambda s: s.str.strip().isin(["1", "כן", "True", "true"])).any(axis=1)
    jp = gpd.sjoin(pt, perm[["tama38", "geometry"]], predicate="within")
    agg = jp.groupby("oid_mivne").agg(n_permits=("tama38", "size"), n_tama38=("tama38", "sum"))
    b = b.merge(agg, on="oid_mivne", how="left").fillna({"n_permits": 0, "n_tama38": 0})

    # inside a city urban-renewal master plan
    mp = gpd.read_file(next((RAW / "masterplans").rglob("*.shp"))).to_crs(CRS)[["geometry"]]
    b["in_masterplan"] = b["oid_mivne"].isin(gpd.sjoin(pt, mp, predicate="within")["oid_mivne"])

    # label: inside a declared complex polygon (needs the manual ZIP download)
    shp = list((RAW / "declared_projects").rglob("*.shp")) if (RAW / "declared_projects").exists() else []
    if shp:
        c = gpd.read_file(shp[0]).to_crs(CRS)
        idcol = "MisparProj"
        jl = gpd.sjoin(pt, c[[idcol, "geometry"]], predicate="within").drop_duplicates("oid_mivne")
        b = b.merge(jl[["oid_mivne", idcol]].rename(columns={idcol: "complex_id"}), on="oid_mivne", how="left")
        meta = pd.read_csv(RAW / "complexes.csv")
        meta["decl_year"] = pd.to_datetime(meta["TaarichHachraza"], errors="coerce", dayfirst=True).dt.year
        b = b.merge(meta[["MisparMitham", "decl_year", "Status"]], left_on="complex_id",
                    right_on="MisparMitham", how="left").drop(columns="MisparMitham")
        b["label"] = b["complex_id"].notna().astype(int)
        # survivorship: building built after declaration = the new tower, not the old one
        b["post_renewal"] = b["label"].eq(1) & (b["year"] > b["decl_year"])
        # contagion: distance to nearest complex (0 if inside). ponytail: leaks for positives,
        # recompute per time cutoff in the backtest
        pt2 = pt.set_index("oid_mivne")
        b["dist_complex_m"] = b["oid_mivne"].map(pt2.distance(c.union_all()).round())
    else:
        print("no complex polygons yet -> labels skipped")

    b = gpd.GeoDataFrame(b, geometry="geometry", crs=CRS)
    b.to_file(OUT, driver="GPKG")
    print(len(b), "buildings ->", OUT)
    cols = ["age", "floors", "height", "footprint_m2", "parcel_far", "preserved", "in_masterplan", "n_tama38"]
    print(b[cols].describe().T.round(1))
    if "label" in b:
        print(b.groupby("label")[["age", "floors", "parcel_far"]].median())
        print("positives:", b.label.sum(), "post-renewal (drop from training):", b.post_renewal.sum())


if __name__ == "__main__":
    main()

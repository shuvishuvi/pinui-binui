"""Tel Aviv building table (static facts) + renewal events (when each building first entered renewal).

Event = first of: (a) inside a declared Pinui Binui complex (declaration year), or
(b) inside a new XPLAN plan that adds housing units over the existing older building (submission year).
-> data/tlv/buildings.gpkg
"""
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd

RAW = Path(__file__).parent.parent / "data" / "raw"
OUT = Path(__file__).parent.parent / "data" / "tlv"
OUT.mkdir(exist_ok=True)
CRS = 2039
UNIT_M2 = 85            # ponytail: average gross m2 per apartment, rough
PLAN_MAX_DUNAM = 100    # bigger plans are neighbourhood/city outlines, not a building's renewal


def load(name, cols=None):
    return gpd.read_file(RAW / f"{name}.geojson", columns=cols).set_crs(CRS, allow_override=True)


def within(pt, layer, cols):
    """Attributes of the polygon each point falls in (first match)."""
    j = gpd.sjoin(pt[["oid_mivne", "geometry"]], layer[cols + ["geometry"]], predicate="within")
    return j.drop_duplicates("oid_mivne").set_index("oid_mivne")[cols]


def main():
    allb = load("tlv_buildings")
    num = lambda c: pd.to_numeric(allb[c], errors="coerce")
    # 1909 = Tel Aviv founded; earlier values are all exactly 1900 here, a placeholder (Jaffa's real old buildings included)
    allb["year"] = num("year").where(lambda s: s.between(1909, 2026))
    allb["floors"] = num("ms_komot").where(lambda s: s > 0)
    allb["height"] = (num("max_height") - num("min_height")).where(lambda s: s.between(2, 300))
    allb["footprint_m2"] = allb.area
    allb["gross_m2"] = allb.footprint_m2 * allb.floors.fillna(1)
    pt_all = gpd.GeoDataFrame(allb[["oid_mivne"]], geometry=allb.representative_point(), crs=CRS)

    # parcel: size, how built-up (all structures count), how many buildings share it
    par = load("tlv_parcels", ["ms_gush_vechelka", "ms_shetach_rashum", "tr_chelka"])
    # plots are today's and renewal re-draws them; parcel_year = when this plot was created (model hides later ones)
    par["parcel_year"] = pd.to_datetime(pd.to_numeric(par.tr_chelka, errors="coerce"), unit="ms", errors="coerce").dt.year
    par["parcel_m2"] = pd.to_numeric(par.ms_shetach_rashum, errors="coerce").where(lambda s: s > 0).fillna(par.area)
    pj = within(pt_all, par, ["ms_gush_vechelka", "parcel_m2", "parcel_year"])
    allb = allb.join(pj, on="oid_mivne")
    g = allb.groupby("ms_gush_vechelka")
    allb["parcel_far"] = g.gross_m2.transform("sum") / allb.parcel_m2
    allb["n_bldg_parcel"] = g.oid_mivne.transform("size")

    # universe: regular residential-size buildings
    b = allb[(allb.t_sug_mivne.str.strip() == "מבנה רגיל") & (allb.footprint_m2 >= 80) & ~(allb.floors < 2)].copy()
    b["est_units"] = b.gross_m2 / UNIT_M2
    # raw values: כן / קיימת קומה מפולשת (yes), לא (no), לא ידוע or empty (unknown -> NaN)
    b["pillars"] = b.t_amudim.str.strip().map({"כן": 1, "קיימת קומה מפולשת": 1, "לא": 0})
    b["asbestos"] = pd.to_numeric(b.k_asbest_level, errors="coerce")
    pt = gpd.GeoDataFrame(b[["oid_mivne"]], geometry=b.representative_point(), crs=CRS)

    # place-based facts
    # land use is today's zoning; landuse_year = when the plan that set it took effect (model hides later ones)
    lots = load("tlv_landuse_lots", ["t_yeud_karka", "id_taba_kavaa_yeud"])
    plans = gpd.read_file(RAW / "tlv_plans.geojson", columns=["id_taba", "taba", "tr_matan_tokef"], ignore_geometry=True)
    plans["landuse_year"] = pd.to_datetime(plans.tr_matan_tokef, unit="ms", errors="coerce").dt.year
    lots = lots.merge(plans[["id_taba", "landuse_year"]], left_on="id_taba_kavaa_yeud", right_on="id_taba", how="left")
    b = b.join(within(pt, lots, ["t_yeud_karka", "landuse_year"]), on="oid_mivne")
    b["landuse"] = b.t_yeud_karka.str.replace("['\"]", "", regex=True).str.split().str.join(" ")  # ב' = ב
    # preservation listing, with the year its plan took effect (empty = plan not named in the layer, treated as old)
    norm = lambda s: s.astype(str).str.replace(r"[\s'\"]", "", regex=True)
    pres = load("tlv_preservation", ["st_taba"])
    pres["preserved_year"] = norm(pres.st_taba).map(plans.landuse_year.groupby(norm(plans.taba)).min())
    py = gpd.sjoin(pt, pres[["preserved_year", "geometry"]], predicate="within").fillna({"preserved_year": 0}).groupby("oid_mivne").preserved_year.min()
    b["preserved"] = b.oid_mivne.isin(py.index).astype(int)
    b["preserved_year"] = b.oid_mivne.map(py).where(lambda s: s > 0)
    st = load("tlv_stat_areas")
    pop = pd.to_numeric(st.sum_pop_all, errors="coerce")
    st["share_70plus"] = (pd.to_numeric(st.g70to79, errors="coerce") + pd.to_numeric(st.g80up, errors="coerce")) / pop
    st["pop_per_dunam"] = pop / (st.area / 1000)
    b = b.join(within(pt, st, ["ms_ezor", "share_70plus", "pop_per_dunam"]), on="oid_mivne")
    arn = load("tlv_arnona_res", ["k_ezor_meg"])
    b = b.join(within(pt, arn, ["k_ezor_meg"]).rename(columns={"k_ezor_meg": "arnona_zone"}), on="oid_mivne")
    p_idx = pt.set_index("oid_mivne").geometry
    for line in ["red", "purple", "green"]:
        s = load(f"tlv_rail_{line}")
        b[f"dist_{line}"] = b.oid_mivne.map(p_idx.distance(s.union_all()).round())
    b["dist_metro"] = b.oid_mivne.map(p_idx.distance(load("tlv_metro_lines").union_all()).round())

    # renewal events
    c = gpd.read_file(next((RAW / "declared_projects").rglob("*.shp"))).to_crs(CRS)
    meta = pd.read_csv(RAW / "complexes.csv")
    meta["decl_year"] = pd.to_datetime(meta.TaarichHachraza, errors="coerce", dayfirst=True).dt.year
    c = c.merge(meta[["MisparMitham", "decl_year", "YachadKayam"]], left_on="MisparProj", right_on="MisparMitham", how="left")
    jd = gpd.sjoin(pt.join(b.set_index("oid_mivne").est_units, on="oid_mivne"), c[["MisparProj", "decl_year", "geometry"]], predicate="within")
    # check each complex against the registry: polygon size, buildings matched, their est. apartments vs existing units
    chk = c.drop_duplicates("MisparProj").set_index("MisparProj").assign(dunam=lambda x: x.area / 1000)[["dunam", "decl_year", "YachadKayam"]]
    chk = chk.join(jd.groupby("MisparProj").agg(buildings=("oid_mivne", "size"), est_units=("est_units", "sum")), how="inner")
    print("declared complexes in Tel Aviv:\n", chk.sort_values("dunam", ascending=False).round(1).to_string())
    # a complex as big as a neighbourhood plan is a street/area outline, not one project (8003493 = plan תא/4474,
    # all of Arlozorov: 201 dunam, 154 buildings, ~1,800 est. apartments vs 57 in the registry). Its buildings are under
    # an approved plan, so neither positive nor negative: flagged and left out like undated complexes
    big = chk.index[chk.dunam >= PLAN_MAX_DUNAM]
    print("oversized complexes (>= PLAN_MAX_DUNAM):", list(big))
    oversized = set(jd.loc[jd.MisparProj.isin(big), "oid_mivne"])
    jd = jd[~jd.MisparProj.isin(big)]
    undated = set(jd.loc[jd.decl_year.isna(), "oid_mivne"])
    jd = jd.dropna(subset=["decl_year"]).sort_values("decl_year").drop_duplicates("oid_mivne")
    ev_decl = jd.set_index("oid_mivne")[["decl_year", "MisparProj"]].rename(columns={"decl_year": "yr", "MisparProj": "eid"})
    ev_decl["eid"] = "C" + ev_decl.eid.astype(int).astype(str)

    pl = gpd.read_file(RAW / "plans.gpkg")
    pl["yr"] = pd.to_datetime(pl.receiving_date, errors="coerce").dt.year
    pl["delta"] = pd.to_numeric(pl.quantity_delta_120, errors="coerce")
    pl = pl[(pl.delta > 0) & (pl.area / 1000 < PLAN_MAX_DUNAM) & pl.yr.notna()]
    jp = gpd.sjoin(pt.join(b.set_index("oid_mivne").year, on="oid_mivne"), pl[["yr", "pl_number", "geometry"]], predicate="within")
    jp = jp[jp.year.isna() | (jp.year < jp.yr)].sort_values("yr").drop_duplicates("oid_mivne")
    ev_plan = jp.set_index("oid_mivne")[["yr", "pl_number"]].rename(columns={"pl_number": "eid"})
    ev_plan["eid"] = "P" + ev_plan.eid.astype(str)

    ev = pd.concat([ev_decl.assign(kind="declared"), ev_plan.assign(kind="plan")]).sort_values("yr")
    ev = ev[~ev.index.duplicated()]  # first event per building
    b = b.join(ev.rename(columns={"yr": "event_year", "eid": "event_id", "kind": "event_kind"}), on="oid_mivne")
    b["undated_complex"] = b.oid_mivne.isin(undated) & b.event_year.isna()
    b["oversized_complex"] = b.oid_mivne.isin(oversized) & b.event_year.isna()  # another event covers it -> that one counts

    keep = ["oid_mivne", "year", "floors", "height", "footprint_m2", "gross_m2", "est_units", "pillars", "asbestos",
            "ms_gush_vechelka", "parcel_m2", "parcel_far", "n_bldg_parcel", "parcel_year", "landuse", "landuse_year", "preserved", "preserved_year",
            "ms_ezor", "share_70plus", "pop_per_dunam", "arnona_zone", "dist_red", "dist_purple", "dist_green",
            "dist_metro", "event_year", "event_id", "event_kind", "undated_complex", "oversized_complex", "geometry"]
    b = gpd.GeoDataFrame(b[keep], geometry="geometry", crs=CRS)
    b.to_file(OUT / "buildings.gpkg", driver="GPKG")
    print(f"{len(b)} buildings | events: {b.event_year.notna().sum()} "
          f"({b.event_kind.value_counts().to_dict()}) | undated complex: {b.undated_complex.sum()} "
          f"| oversized complex: {b.oversized_complex.sum()}")
    print("coverage:", b[["year", "floors", "height", "landuse", "arnona_zone", "share_70plus", "parcel_m2"]]
          .notna().mean().round(2).to_dict())


if __name__ == "__main__":
    main()

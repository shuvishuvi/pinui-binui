"""Export the Tel Aviv dataset so it can be checked by hand (Excel + CSV).

data/tlv/export/tlv_dataset.xlsx  sheets: README, columns, buildings, training_rows, forecast_2026
data/tlv/export/*.csv             same tables as CSV (UTF-8 with BOM so Excel shows Hebrew)
"""
from pathlib import Path
import pandas as pd
import geopandas as gpd
import model as m

OUT = m.D / "export"
OUT.mkdir(exist_ok=True)

COLUMNS = [  # name, group, meaning, unit, source, depends on snapshot year
    ("oid_mivne", "id", "Building ID in the Tel Aviv GIS", "", "TLV GIS buildings", "no"),
    ("lat, lon", "id", "Building location (WGS84)", "degrees", "TLV GIS buildings", "no"),
    ("ms_gush_vechelka", "id", "Parcel: gush + helka joined", "", "TLV GIS parcels", "no"),
    ("T", "id", "Snapshot year: the row describes the building as known on 1 Jan of T", "year", "", "-"),
    ("y", "target", "1 = building entered renewal in T+1..T+3 (plan adding units submitted, or declared complex)", "0/1", "XPLAN + declared complexes", "yes"),
    ("event_year", "target", "Year the building first entered renewal (empty = not yet)", "year", "XPLAN + declared complexes", "no"),
    ("event_kind", "target", "plan = redevelopment plan submitted first; declared = Pinui Binui declaration first", "", "", "no"),
    ("event_id", "target", "P<plan number> or C<complex number>", "", "", "no"),
    ("score", "model", "Model score (rank it; not a probability)", "", "model.py", "yes"),
    ("year", "building", "Year built", "year", "TLV GIS buildings", "no"),
    ("floors", "building", "Number of floors", "", "TLV GIS buildings", "no"),
    ("height", "building", "Roof height minus base height", "m", "TLV GIS buildings", "no"),
    ("footprint_m2", "building", "Building ground area", "m2", "computed from outline", "no"),
    ("est_units", "building", "Estimated apartments: footprint x floors / 85", "units", "computed", "no"),
    ("pillars", "building", "Built on pillars / open ground floor (empty = unknown in city data)", "0/1", "TLV GIS buildings", "no"),
    ("asbestos", "building", "Asbestos risk code", "code", "TLV GIS buildings", "no"),
    ("parcel_m2", "plot", "Registered plot area", "m2", "TLV GIS parcels", "no"),
    ("parcel_far", "plot", "Built floor area on the plot / plot area (all structures)", "ratio", "computed", "no"),
    ("n_bldg_parcel", "plot", "Structures on the same plot", "count", "computed", "no"),
    ("preserved", "zoning", "Building or site listed for preservation", "0/1", "TLV GIS preservation", "no"),
    ("landuse", "zoning", "Land-use class of the lot (e.g. מגורים ב)", "", "TLV GIS land-use lots", "no"),
    ("zone_name", "zoning", "TAMA 38 policy zone number (name in zone_desc, not used by the model)", "", "TLV GIS TAMA 38 policy", "no"),
    ("share_70plus", "place", "Share of residents aged 70+ in the statistical area (2022)", "share", "TLV GIS statistical areas", "no"),
    ("pop_per_dunam", "place", "Residents per dunam in the statistical area (2022)", "people/dunam", "TLV GIS statistical areas", "no"),
    ("arnona_zone", "place", "Residential property-tax zone (1-5)", "code", "TLV GIS arnona", "no"),
    ("dist_rail_T", "rail", "Distance to nearest rail/metro line whose route was public by T (Red 2010, Purple 2016, Green 2017, metro 2021)", "m", "TLV GIS rail", "yes"),
    ("rel_price_T", "market", "Apartment price per m2 within 300 m in T-5..T-1, relative to the city median each year (1.1 = 10% above)", "ratio", "Tax Authority deals (odata.org.il)", "yes"),
    ("price_trend_T", "market", "rel_price_T divided by the same measure 5 years earlier", "ratio", "Tax Authority deals", "yes"),
    ("turnover_T", "market", "Apartment sales on the plot in T-5..T-1 per estimated apartment", "ratio", "Tax Authority deals", "yes"),
    ("n_events_300m_T", "activity", "Buildings within 300 m that had entered renewal by T", "count", "computed", "yes"),
    ("dist_event_T", "activity", "Distance to nearest building that had entered renewal by T", "m", "computed", "yes"),
    ("tama38_T", "activity", "A TAMA 38 permit request was opened on the building before T", "0/1", "TLV GIS permits (from 2012)", "yes"),
    ("newbuild_300m_T", "activity", "New-building permit requests within 300 m in T-5..T-1", "count", "TLV GIS permits (from 2012)", "yes"),
    ("newunits_300m_T", "activity", "Housing units in those requests", "units", "TLV GIS permits (from 2012)", "yes"),
    ("plan_density_T", "activity", "Highest approved housing density of plans covering the building, approved before T", "units/dunam", "XPLAN (online plans, 2011+)", "yes"),
]

README = [
    ("What this is", "Tel Aviv residential buildings and the 26 features the model trains on."),
    ("buildings", "One row per building on residential land: fixed facts and when it entered renewal (event_year)."),
    ("training_rows", "One row per building per snapshot year T (2011, 2014, 2017, 2020, 2023). Only buildings not yet in renewal and already built at T. Features ending in _T use only data from before T. Backtest: train on 2011-2020, test on 2023. The forecast model trains on all five."),
    ("forecast_2026", "Snapshot 2026 with the forecast score for 2027-2029."),
    ("columns", "What every column means, its unit and source."),
    ("Scores", "Rankings, not probabilities: higher = more like buildings that entered renewal."),
]


def main():
    P = m.setup()
    b = gpd.read_file(m.D / "buildings.gpkg")
    text = b.set_index("oid_mivne")[m.CATS + ["zone_desc"]]  # model.setup turns these into codes; export the words
    p = b.geometry.representative_point().to_crs(4326)
    b["lat"], b["lon"] = p.y.round(6), p.x.round(6)
    loc = b.set_index("oid_mivne")[["lat", "lon"]]

    def tidy(df):
        df = df.drop(columns=m.CATS + ["zone_desc"], errors="ignore").join(text, on="oid_mivne").join(loc, on="oid_mivne")
        first = ["oid_mivne", "lat", "lon", "ms_gush_vechelka", "T", "y", "event_year", "event_kind", "event_id"]
        cols = first + (["score"] if "score" in df else []) + m.FEATS + ["zone_desc"]
        return pd.DataFrame(df[[c for c in cols if c in df]]).round(4)

    snaps = pd.concat([m.snapshot(T, P) for T in m.SNAPS])
    train = tidy(snaps)
    fc = gpd.read_file(m.D / "forecast_2026.gpkg", ignore_geometry=True)
    fc = fc.merge(b[["oid_mivne", "ms_gush_vechelka"]], on="oid_mivne", how="left")
    fc = tidy(fc).sort_values("score", ascending=False)
    bld = b[b.oid_mivne.isin(P["b"].oid_mivne)].drop(columns="geometry")
    bld = bld[["oid_mivne", "lat", "lon"] + [c for c in bld.columns if c not in ("oid_mivne", "lat", "lon")]]
    cols = pd.DataFrame(COLUMNS, columns=["column", "group", "meaning", "unit", "source", "changes with T"])
    readme = pd.DataFrame(README, columns=["sheet", "description"])

    tables = {"README": readme, "columns": cols, "buildings": bld, "training_rows": train, "forecast_2026": fc}
    for name, df in tables.items():
        df.to_csv(OUT / f"tlv_{name}.csv", index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(OUT / "tlv_dataset.xlsx") as xw:
        for name, df in tables.items():
            df.to_excel(xw, sheet_name=name, index=False, freeze_panes=(1, 0))
    for name, df in tables.items():
        print(f"{name}: {len(df)} rows x {df.shape[1]} cols")
    print("saved to", OUT)


if __name__ == "__main__":
    main()

"""Export the Tel Aviv dataset so it can be checked by hand (Excel + CSV).

data/tlv/export/tlv_dataset.xlsx  sheets: README, columns, buildings, training_rows, forecast_2026
data/tlv/export/*.csv             same tables as CSV (UTF-8 with BOM so Excel shows Hebrew)
"""
from pathlib import Path
import pandas as pd
import geopandas as gpd
import benchmark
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
    ("parcel_m2", "plot", "Registered plot area (plots created after T are replaced by the nearest older plot, same for the next two)", "m2", "TLV GIS parcels", "yes"),
    ("parcel_far", "plot", "Built floor area on the plot / plot area (all structures)", "ratio", "computed", "yes"),
    ("n_bldg_parcel", "plot", "Structures on the same plot", "count", "computed", "yes"),
    ("preserved", "zoning", "Building or site listed for preservation by a plan in effect by T", "0/1", "TLV GIS preservation + plan dates", "yes"),
    ("landuse_year, parcel_year, preserved_year", "dates", "Buildings sheet only: year the zoning / plot / preservation listing took effect. Used to hide later facts, never a feature", "year", "TLV GIS", "no"),
    ("landuse", "zoning", "Land-use class of the lot as of T (rare classes = other; zoning set later is replaced by the nearest lot's). In the buildings sheet: today's", "", "TLV GIS land-use lots + plan dates", "yes"),
    ("share_70plus", "place", "Share of residents aged 70+ in the statistical area (2022)", "share", "TLV GIS statistical areas", "no"),
    ("pop_per_dunam", "place", "Residents per dunam in the statistical area (2022)", "people/dunam", "TLV GIS statistical areas", "no"),
    ("arnona_zone", "place", "Residential property-tax zone (1-5)", "code", "TLV GIS arnona", "no"),
    ("dist_rail_T", "rail", "Distance to nearest rail/metro line whose route was public by T (Red 2010, Purple 2016, Green 2017, metro 2021)", "m", "TLV GIS rail", "yes"),
    ("rel_price_T", "market", "Apartment price per m2 within 300 m in T-5..T-1, relative to the city median each year (1.1 = 10% above)", "ratio", "Tax Authority deals (odata.org.il)", "yes"),
    ("price_trend_T", "market", "rel_price_T divided by the same measure 5 years earlier", "ratio", "Tax Authority deals", "yes"),
    ("n_events_300m_T", "activity", "Buildings within 300 m that had entered renewal by T, as a rank among all buildings that year (1 = most)", "rank 0-1", "computed", "yes"),
    ("dist_event_T", "activity", "Distance to nearest building that had entered renewal by T, as a rank among all buildings that year (1 = farthest)", "rank 0-1", "computed", "yes"),
]

README = [
    ("What this is", "Tel Aviv residential buildings and the features the model trains on (see columns)."),
    ("buildings", "One row per building on residential land: fixed facts and when it entered renewal (event_year)."),
    ("training_rows", "One row per building per snapshot year T (2010, 2013, 2016, 2019, 2022), so the last target window ends in 2025. Only buildings not yet in renewal and already built at T. Features ending in _T use only data from before T. Backtest: train on earlier snapshots, test on the next (last: train 2010-2019, test 2022, outcomes 2023-2025). The forecast model trains on all five."),
    ("forecast_2026", "Snapshot 2026 with the forecast score for 2027-2029."),
    ("columns", "What every column means, its unit and source."),
    ("Scores", "Rankings, not probabilities: higher = more like buildings that entered renewal."),
]


def check(got, want, what):
    """The exported features must be exactly what the model sees at each T
    (a re-join of undated land use leaked here until 2026-11-23)."""
    k = ["oid_mivne", "T"]
    got, want = (d.sort_values(k).reset_index(drop=True)[k + m.FEATS] for d in (got, want))
    try:
        pd.testing.assert_frame_equal(pd.DataFrame(got), pd.DataFrame(want), check_dtype=False, atol=1e-3, rtol=1e-3)
    except AssertionError as e:
        raise SystemExit(f"{what} differs from the model's features: {str(e).splitlines()[0]}")


def main():
    assert benchmark.FEATS == m.FEATS, "benchmark.FEATS and model.FEATS differ"
    P = m.setup()
    b = gpd.read_file(m.D / "buildings.gpkg")
    p = b.geometry.representative_point().to_crs(4326)
    b["lat"], b["lon"] = p.y.round(6), p.x.round(6)
    loc = b.set_index("oid_mivne")[["lat", "lon"]]

    def tidy(df):
        # words for the codes the model saw at T, never today's value from buildings.gpkg
        df = df.assign(**{c: df[c].map(P["names"][c]) for c in m.CATS}).join(loc, on="oid_mivne")
        first = ["oid_mivne", "lat", "lon", "ms_gush_vechelka", "T", "y", "event_year", "event_kind", "event_id"]
        cols = first + (["score"] if "score" in df else []) + m.FEATS
        return pd.DataFrame(df[[c for c in cols if c in df]]).round(4)

    snaps = pd.concat([m.snapshot(T, P) for T in m.SNAPS])
    train = tidy(snaps)
    codes = {c: {v: k for k, v in P["names"][c].items()} for c in m.CATS}
    check(train.assign(**{c: train[c].map(codes[c]) for c in m.CATS}), snaps, "training_rows")
    fc = gpd.read_file(m.D / "forecast_2026.gpkg", ignore_geometry=True)
    check(fc, m.snapshot(int(fc["T"].iloc[0]), P), "forecast_2026.gpkg (rerun model.py forecast)")
    fc = fc.merge(b[["oid_mivne", "ms_gush_vechelka"]], on="oid_mivne", how="left")
    fc = tidy(fc).sort_values("score", ascending=False)
    # buildings the model ever sees (residential at some snapshot T, or in the forecast); setup no longer filters
    bld = b[b.oid_mivne.isin(pd.concat([snaps.oid_mivne, fc.oid_mivne]))].drop(columns=["geometry", "zone_name", "zone_desc"], errors="ignore")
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

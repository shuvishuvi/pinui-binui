"""Build tlv/map/tlv_map.html from the backtest + forecast predictions."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd

ROOT = Path(__file__).parent.parent / "data"
RAW, D = ROOT / "raw", ROOT / "tlv"
M = Path(__file__).parent / "map"
BT_T, FC_T = 2022, 2026  # BT_T = last backtest snapshot (model.SNAPS[-1])


def ll(g):
    p = g.representative_point().to_crs(4326)
    return p.y.round(5), p.x.round(5)


def points(path, landuse_idx):
    p = gpd.read_file(path)
    p["pct"] = p.score.rank(pct=True)
    p["lat"], p["lon"] = ll(p.geometry)
    nz = lambda v, f=lambda x: int(round(x)): None if pd.isna(v) else f(v)
    rows = [[r.lat, r.lon, int(round(r.pct * 1000)), int(r.y), nz(r.year), nz(r.floors), nz(r.height),
             landuse_idx.get(r.oid_mivne), nz(r.arnona_zone), nz(r.share_70plus, lambda x: round(x * 100)),
             nz(r.dist_rail_T), None, nz(r.price_trend_T, lambda x: round(x * 100))]  # None = old newbuild_300m_T slot (index 11), kept so template indexes don't shift
            for r in p.itertuples()]
    return p, rows


def main():
    b = gpd.read_file(D / "buildings.gpkg")
    names = sorted(b.landuse.dropna().unique())
    pos = {n: i for i, n in enumerate(names)}
    landuse_idx = {o: pos.get(l) for o, l in zip(b.oid_mivne, b.landuse)}

    bt, bt_rows = points(D / f"predictions_{BT_T}.gpkg", landuse_idx)
    fc, fc_rows = points(D / f"forecast_{FC_T}.gpkg", landuse_idx)

    def inproc(T):
        lat, lon = ll(b[b.event_year <= T].geometry)
        return [v for xy in zip((lat * 1e5).round().astype(int), (lon * 1e5).round().astype(int)) for v in xy]

    best = bt[bt.y == 1].groupby("event_id").pct.max()
    stats = {"backtest": {"events": len(best), "found5": int((best >= .95).sum()),
                          "hits100": int(bt.nlargest(100, "score").y.sum())},
             "forecast": {"n": len(fc)}}

    c = gpd.read_file(next((RAW / "declared_projects").rglob("*.shp"))).to_crs(2039)
    c = c[c.Yeshuv.str.contains("תל אביב", na=False)]
    meta = pd.read_csv(RAW / "complexes.csv")
    meta["year"] = pd.to_datetime(meta.TaarichHachraza, errors="coerce", dayfirst=True).dt.year
    c = c.merge(meta[["MisparMitham", "year"]], left_on="MisparProj", right_on="MisparMitham", how="left")
    c = c.rename(columns={"ShemMitcha": "name", "yachadKaya": "units_before", "yachadMutz": "units_after"})
    c["geometry"] = c.geometry.simplify(2)
    cx = json.loads(c.to_crs(4326)[["name", "year", "units_before", "units_after", "geometry"]].to_json(drop_id=True))

    # streets: [name, class 0-2, flat lat/lon*1e5 ints] per segment; file is ITM though labelled 4326
    st = gpd.read_file(RAW / "tlv_streets.geojson").set_crs(2039, allow_override=True)
    st["geometry"] = st.geometry.simplify(1.5)
    st = st.to_crs(4326).explode(index_parts=False)
    big = st.t_sug_tezu.isin(["שדרות", "דרך"])
    st["cls"] = np.where(st.speed >= 60, 2, np.where(big | (st.speed >= 50), 1, 0))
    streets = [[r.t_rechov, int(r.cls), [round(v * 1e5) for x, y in r.geometry.coords for v in (y, x)]]
               for r in st.itertuples()]

    data = {"streets": streets, "backtest": bt_rows, "forecast": fc_rows, "inproc": {"backtest": inproc(BT_T), "forecast": inproc(FC_T)},
            "complexes": cx, "landuse": names, "stats": stats, "fcYear": FC_T, "btYear": BT_T}
    js = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    html = (M / "template.html").read_text(encoding="utf-8").replace("/*DATA*/null", js)
    (M / "tlv_map.html").write_text(html, encoding="utf-8")
    print(len(bt_rows), "backtest,", len(fc_rows), "forecast,", len(cx["features"]), "complexes,",
          stats, round(len(html) / 1e6, 2), "MB")


if __name__ == "__main__":
    main()

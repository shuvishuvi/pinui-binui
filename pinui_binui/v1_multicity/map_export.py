"""Export backtest + forecast predictions and complexes into map/pinui_map.html."""
import json, math
from pathlib import Path
import geopandas as gpd
import pandas as pd
from multicity import CITY, complexes, TEST_T

D = Path(__file__).parent.parent / "data" / "v1"  # derived v1 outputs
M = Path(__file__).parent / "map"
NAMES = {v: k for k, v in CITY.items()}
EN = {5000: "Tel Aviv", 3000: "Jerusalem", 4000: "Haifa", 8600: "Ramat Gan", 6200: "Bat Yam", 6600: "Holon",
      7900: "Petah Tikva", 6100: "Bnei Brak", 7400: "Netanya", 8300: "Rishon LeZion", 70: "Ashdod",
      9000: "Beer Sheva", 6400: "Herzliya", 6900: "Kfar Saba", 8700: "Ra'anana", 8400: "Rehovot",
      7100: "Ashkelon", 6500: "Hadera", 1200: "Modi'in", 2610: "Beit Shemesh"}
TOP = 0.10  # ponytail: only each city's top 10% (+ true positives) as clickable points, keeps the page small
FC_T = 2026


def load(path):
    p = gpd.read_file(path)
    p["pct"] = p.groupby("city").score.rank(pct=True)
    ll = p.geometry.representative_point().to_crs(4326)
    p["lat"], p["lon"] = ll.y.round(5), ll.x.round(5)
    return p


def points(p, b):
    k = p[(p.pct >= 1 - TOP) | (p.y == 1)].drop(columns=["floors", "year_built"], errors="ignore")
    k = k.merge(b, on="osm_id", how="left")
    nz = lambda v, f=int: None if pd.isna(v) else f(v)
    return [[r.lat, r.lon, int(round(r.pct * 1000)), int(r.y), int(r.city), nz(r.year_built), nz(r.floors),
             int(round(math.expm1(r.log_parcel_m2))), nz(r.area_rel_price_T, lambda x: round(x, 2)),
             int(getattr(r, "pending_plan_T", 0) or 0)]
            for r in k.itertuples()]


def main():
    bt, fc = load(D / "predictions_all_2023.gpkg"), load(D / f"predictions_forecast_{FC_T}.gpkg")
    b = gpd.read_file(D / "buildings_all.gpkg", ignore_geometry=True, columns=["osm_id", "year_built", "floors"])

    c = complexes()
    c["phase"] = (c.decl_year > TEST_T).map({True: "future", False: "past"})
    c["geometry"] = c.geometry.simplify(4)
    cx = json.loads(c.to_crs(4326)[["MisparProj", "ShemMitcha", "decl_year", "yachadKaya", "yachadMutz", "phase",
                                    "geometry"]].to_json(drop_id=True))
    for f in cx["features"]:
        f["geometry"]["coordinates"] = json.loads(json.dumps(f["geometry"]["coordinates"]),
                                                  parse_float=lambda x: round(float(x), 5))

    stats = []
    for city, g in bt.groupby("city"):
        top = g[g.pct >= 0.95]
        stats.append({"code": int(city), "en": EN[city], "he": NAMES[city],
                      "lat": round(g.lat.median(), 4), "lon": round(g.lon.median(), 4),
                      "buildings": len(g), "fc_buildings": int((fc.city == city).sum()),
                      "future": int(g.loc[g.y == 1, "complex_id"].nunique()),
                      "found": int(top.loc[top.y == 1, "complex_id"].nunique())})

    # every building as faint context dots: flat [lat*1e5, lon*1e5, ...] ints
    allp = pd.concat([bt[["osm_id", "lat", "lon"]], fc[["osm_id", "lat", "lon"]]]).drop_duplicates("osm_id")
    ctx = [v for xy in zip((allp.lat * 1e5).round().astype(int), (allp.lon * 1e5).round().astype(int)) for v in xy]
    data = {"backtest": points(bt, b), "forecast": points(fc, b), "ctx": ctx, "complexes": cx,
            "cities": sorted(stats, key=lambda s: -s["buildings"]), "fcYear": FC_T}
    js = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    html = (M / "template.html").read_text(encoding="utf-8").replace("/*DATA*/null", js)
    (M / "pinui_map.html").write_text(html, encoding="utf-8")
    print(len(data["backtest"]), "backtest pts,", len(data["forecast"]), "forecast pts,",
          len(cx["features"]), "complexes,", round(len(html) / 1e6, 2), "MB")


if __name__ == "__main__":
    main()

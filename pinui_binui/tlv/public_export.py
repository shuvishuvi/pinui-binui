"""Build tlv/map/tel_aviv.html: the public, plain-language map (search by address, real building outlines).

  python tlv/fetch.py            # once: also gets addresses, parks and neighbourhoods
  python tlv/public_export.py    # data + map/public_template.html -> map/tel_aviv.html
The technical map with the backtest stays in map_export.py -> map/tlv_map.html.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient
import model as m

M = Path(__file__).parent / "map"
T = 2026
Q = 1e6  # coordinates are stored as integers, degrees * 1e6 (about 0.1 m)
# "why" groups shown to people; each is a set of model features they can understand as one thing
GROUPS = {"age": ["year"], "size": ["floors", "height", "footprint_m2", "est_units"],
          "plot": ["parcel_m2", "parcel_far", "n_bldg_parcel"], "rail": ["dist_rail_T"],
          "price": ["rel_price_T", "price_trend_T"], "nearby": ["n_events_300m_T", "dist_event_T"],
          "area": ["share_70plus", "pop_per_dunam", "arnona_zone"], "zoning": ["landuse", "preserved"],
          "build": ["pillars", "asbestos"]}
# the city's English names are missing or odd for some main streets
EN = {"רוטשילד": "Rothschild", "בוגרשוב": "Bograshov", "המלך ג'ורג'": "King George", "דיזנגוף": "Dizengoff", "נורדאו": "Nordau",
      "לוינסקי": "Levinsky", "הירקון": "HaYarkon", "שינקין מנחם": "Sheinkin"}
MIN_EFFECT = 0.25  # log-odds; smaller effects are not worth telling


def layer(name):
    return gpd.read_file(m.RAW / f"tlv_{name}.geojson").set_crs(m.CRS, allow_override=True)


def rings(geoms, tol, rev=False):
    """Per geometry: list of rings, each [lat, lon, dlat, dlon, ...] as integers."""
    out = []
    for g in gpd.GeoSeries(geoms, crs=m.CRS).simplify(tol).to_crs(4326):
        r = []
        for p in getattr(g, "geoms", [g]):
            if not isinstance(p, Polygon) or p.is_empty:
                continue
            p = orient(p)
            for ring in [p.exterior, *p.interiors]:
                c = np.round(np.array(ring.coords)[:-1, 1::-1] * Q).astype(int)
                r.append(np.vstack([c[:1], np.diff(c, axis=0)]).ravel().tolist())
        out.append(r)
    return out


def reasons():
    """Score every building and find which groups of facts moved its score up or down: replace one group at a
    time by the city's typical value and see how much the score changes. Describes the model, not causes."""
    P = m.setup()
    fc = m.snapshot(T, P)
    mod = m.fit(pd.concat([m.snapshot(t, P) for t in m.SNAPS]), m.FEATS)
    X = fc[mod.feats].astype(float)
    base = mod.m.decision_function(X)
    eff = pd.DataFrame(index=fc.oid_mivne)
    for g, cols in GROUPS.items():
        Z = X.copy()
        for c in [c for c in cols if c in Z]:
            Z[c] = Z[c].mode()[0] if c in ("landuse", "preserved", "pillars", "asbestos", "arnona_zone") else Z[c].median()
        eff[g] = base - mod.m.decision_function(Z)
    fc = fc.set_index("oid_mivne")
    fc["score"] = mod.predict(fc)
    old = gpd.read_file(m.D / f"forecast_{T}.gpkg", ignore_geometry=True).set_index("oid_mivne").score
    assert fc.score.corr(old.reindex(fc.index), "spearman") > .999, "forecast_2026.gpkg is stale: run model.py forecast"
    fc["pct"] = fc.score.rank(pct=True)
    keys = list(GROUPS)
    def pick(r, sign, n):
        r = (r * sign).sort_values(ascending=False)
        return [keys.index(k) for k, v in r.items() if v >= MIN_EFFECT][:n]
    fc["up"] = [pick(r, 1, 3) for _, r in eff.iterrows()]
    fc["down"] = [pick(r, -1, 2) for _, r in eff.iterrows()]
    return fc


def match_addresses(b):
    """Address point -> building: inside it, else on the same plot within 40 m, else nearest within 8 m."""
    a = layer("addresses")
    a["knisa"] = a.knisa.fillna("").str.strip()
    a = a.drop_duplicates(["k_rechov", "ms_bayit", "knisa"]).reset_index(drop=True)
    a["b"] = -1
    g = b[["geometry"]].copy(); g["parcel"] = pd.to_numeric(b.ms_gush_vechelka, errors="coerce")
    ins = gpd.sjoin(a[["geometry"]], g, predicate="within")["index_right"].groupby(level=0).first()
    a.loc[ins.index, "b"] = ins
    rest = a[a.b < 0]
    near = gpd.sjoin(gpd.GeoDataFrame(geometry=rest.buffer(40), crs=m.CRS), g, predicate="intersects")
    near["d"] = rest.geometry.loc[near.index].distance(g.geometry.loc[near.index_right], align=False).values
    same = near.parcel.values == (rest.ms_gush * 1000 + rest.ms_chelka).loc[near.index].values
    near = near[same | (near.d <= 8)].assign(other=~same[same | (near.d <= 8)]).sort_values(["other", "d"])
    pick = near.groupby(level=0).index_right.first()
    a.loc[pick.index, "b"] = pick
    return a


def left_out(b):
    """City structures build.py leaves out, so that every house is on the map. why: 2 = one floor or small,
    3 = public building, 4 = under construction, 5 = other."""
    r = layer("buildings")
    r = r[~r.oid_mivne.isin(b.oid_mivne) & (r.area >= 25)].reset_index(drop=True)
    kind = r.t_sug_mivne.fillna("").str.strip()
    r["why"] = np.select([kind == "מבנה רגיל", kind == "מבנה ציבור", kind == "מבנה בבנייה"], [2, 3, 4], 5)
    r["year"] = pd.to_numeric(r.year, errors="coerce").where(lambda v: v.between(1909, 2026))
    r["floors"] = pd.to_numeric(r.ms_komot, errors="coerce").where(lambda v: v > 0)
    par = layer("parcels")
    r["ms_gush_vechelka"] = gpd.sjoin(gpd.GeoDataFrame(geometry=r.representative_point(), crs=m.CRS),
                                      par[["ms_gush_vechelka", "geometry"]], predicate="within").ms_gush_vechelka.groupby(level=0).first()
    return r[["oid_mivne", "year", "floors", "ms_gush_vechelka", "why", "geometry"]]


def title(s):
    return " ".join("-".join(p.capitalize() for p in w.split("-")) for w in str(s or "").split())


def hood_name(n):
    """The city stores a trailing ' or ) at the start of the name."""
    n = n.strip()
    return n[1:] + {"'": "'", "(": ")"}[n[0]] if n[0] in "'(" else n


def main():
    b = gpd.read_file(m.D / "buildings.gpkg")
    b["why"] = np.where(b.floors > 20, 1, 0)  # if not scored: 1 = tower, 0 = not on residential land
    b = gpd.GeoDataFrame(pd.concat([b, left_out(b)], ignore_index=True), geometry="geometry", crs=m.CRS)
    fc = reasons().reindex(b.oid_mivne).reset_index(drop=True)
    a = match_addresses(b)
    hoods = layer("neighbourhoods")
    pt = gpd.GeoDataFrame(geometry=b.representative_point(), crs=m.CRS)
    hood = gpd.sjoin(pt, hoods[["geometry"]], predicate="within")["index_right"].groupby(level=0).first().reindex(b.index)

    num = lambda v: None if pd.isna(v) else int(round(v))
    shapes, rows = rings(b.geometry, 0.4), []
    for i, r in enumerate(b.itertuples()):
        f = fc.iloc[i]
        # known fact, not a prediction; oversized complexes (8003493, all of Arlozorov) are declared, just too broad to train on
        if (r.event_year <= T) or r.undated_complex in (True, 1) or r.oversized_complex in (True, 1):
            st = [-1, num(r.event_year), int(r.event_kind != "plan")]
        elif pd.notna(f.pct):
            st = [min(999, int(f.pct * 1000)), f.up, f.down]
        else:
            st = [-2, int(r.why), 0]                   # not scored, and why
        rail = f.dist_rail_T if pd.notna(f.dist_rail_T) else min(r.dist_red, r.dist_purple, r.dist_green, r.dist_metro)
        rows.append([int(r.oid_mivne), shapes[i], num(hood[i]), num(r.year), num(r.floors), num(r.est_units),
                     num(r.parcel_m2), num(rail), *st])

    ll = a.to_crs(4326).geometry
    a["la"], a["lo"] = (ll.y * 1e5).round().astype(int), (ll.x * 1e5).round().astype(int)
    a["t_rechov"] = a.t_rechov.str.split().str.join(" ")
    a = a.sort_values(["t_rechov", "ms_bayit", "knisa"])
    streets = [[he, EN.get(he) or title(g.t_rechov_eng.iloc[0]), [v for r in g.itertuples() for v in (int(r.ms_bayit), r.knisa, int(r.b), r.la, r.lo)]]
               for he, g in a.groupby("t_rechov", sort=False)]

    st = layer("streets"); st["geometry"] = st.simplify(1); st = st.to_crs(4326).explode(index_parts=False)
    big = st.t_sug_tezu.isin(["שדרות", "דרך"])
    cls = np.where(st.speed >= 60, 2, np.where(big | (st.speed >= 50), 1, 0))
    roads = []
    for r, c in zip(st.itertuples(), cls):
        xy = np.round(np.array(r.geometry.coords)[:, 1::-1] * Q).astype(int)
        roads.append([" ".join(str(r.t_rechov or "").split()), int(c), np.vstack([xy[:1], np.diff(xy, axis=0)]).ravel().tolist()])

    green = layer("green"); green = green[green.area > 300]
    hp = hoods.representative_point().to_crs(4326)
    data = {"b": rows, "streets": streets, "roads": roads, "green": [r for g in rings(green.geometry, 1.5) for r in g],
            "city": [r for g in rings([hoods.buffer(5).union_all().buffer(-5)], 4) for r in g],
            "hoods": [[hood_name(n), round(p.y, 5), round(p.x, 5), int(ar / 1e4)] for n, p, ar in zip(hoods.shem_shchuna, hp, hoods.area)],
            "groups": list(GROUPS)}
    js = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = (M / "public_template.html").read_text(encoding="utf-8").replace("/*DATA*/", js)
    (M / "tel_aviv.html").write_text(html, encoding="utf-8")
    s = pd.Series([r[8] for r in rows]); has = set(a.b)
    print(f"{len(rows)} buildings: {(s >= 0).sum()} scored, {(s == -1).sum()} in renewal, {(s == -2).sum()} not scored")
    print(f"scored buildings with an address: {np.mean([i in has for i in s[s >= 0].index]):.1%}; "
          f"{len(a)} addresses, {(a.b < 0).sum()} without a building; {len(html.encode()) / 1e6:.1f} MB")
    print("not scored, by reason:", pd.Series([r[9] for r in rows if r[8] == -2]).value_counts().to_dict())
    print("scored with at least one reason:", f"{np.mean([bool(r[9] or r[10]) for r in rows if r[8] >= 0]):.1%}")


if __name__ == "__main__":
    main()

"""Download approved/pending plans (Planning Administration XPLAN, online plans since 2011) for the 20 cities.

ags.iplan.gov.il only negotiates TLS that Python's OpenSSL refuses, so requests go through curl
(Windows schannel), which connects normally. Public service, no key; paged politely.
"""
import json, subprocess, time, urllib.parse
from pathlib import Path
import geopandas as gpd
import pandas as pd

D = Path(__file__).parent.parent / "data" / "v1"  # derived v1 outputs
OUT = D.parent / "raw" / "plans.gpkg"
URL = "https://ags.iplan.gov.il/arcgisiplan/rest/services/PlanningPublic/Xplan/MapServer/1/query"
FIELDS = ["pl_number", "pl_name", "entity_subtype_desc", "pl_area_dunam", "pl_date_8", "depositing_date",
          "receiving_date", "pq_authorised_quantity_120", "quantity_delta_120", "quantity_delta_125",
          "station_desc", "internet_short_status", "plan_county_name", "objectid"]


def get(params):
    q = URL + "?" + urllib.parse.urlencode(params)
    for attempt in range(4):
        r = subprocess.run(["curl", "-sS", "--max-time", "180", "-A", "university-research-pinui-binui", q],
                           capture_output=True, text=True, encoding="utf-8")
        try:
            return json.loads(r.stdout)
        except json.JSONDecodeError:
            print("  retry", attempt + 1, r.stderr[:200] or r.stdout[:200]); time.sleep(5 * (attempt + 1))
    raise RuntimeError(q)


def city_plans(bounds, page=1000):
    env = ",".join(str(round(v)) for v in bounds)
    base = {"where": "1=1", "geometry": env, "geometryType": "esriGeometryEnvelope", "inSR": 2039,
            "spatialRel": "esriSpatialRelIntersects", "outFields": ",".join(FIELDS), "outSR": 2039,
            "orderByFields": "objectid", "f": "geojson"}
    feats, off = [], 0
    while True:
        j = get({**base, "resultOffset": off, "resultRecordCount": page})
        fs = j.get("features", [])
        feats += fs
        if len(fs) < page:
            return feats
        off += page
        time.sleep(1)


def main():
    b = gpd.read_file(D / "buildings_all.gpkg", columns=["city"])
    frames = []
    for city, g in b.groupby("city"):
        fs = city_plans(g.total_bounds)
        print(f"{city}: {len(fs)} plans")
        if fs:
            frames.append(gpd.GeoDataFrame.from_features(fs, crs=2039))
        time.sleep(2)
    p = pd.concat(frames).drop_duplicates("objectid")
    for c in ["pl_date_8", "depositing_date", "receiving_date"]:
        p[c] = pd.to_datetime(pd.to_numeric(p[c], errors="coerce"), unit="ms", errors="coerce")
    p = gpd.GeoDataFrame(p, geometry="geometry", crs=2039)
    p.to_file(OUT, driver="GPKG")
    print("total plans:", len(p), "| with approved units:", int((pd.to_numeric(p.pq_authorised_quantity_120, errors='coerce') > 0).sum()))


if __name__ == "__main__":
    main()

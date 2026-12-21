"""Download the Tel Aviv layers the TLV model needs (city GIS, public ArcGIS service).

Reuses the shared raw folder; layers already downloaded by v1 are skipped.
Other inputs (complexes, nadlan deals, XPLAN plans) come from ../v1_multicity/fetch.py and plans.py.
"""
import json, time
from pathlib import Path
import requests

RAW = Path(__file__).parent.parent / "data" / "raw"
TLV = "https://gisn.tel-aviv.gov.il/arcgis/rest/services/IView2/MapServer"
S = requests.Session()
S.headers["User-Agent"] = "university-research-pinui-binui"
LAYERS = {513: "tlv_buildings", 524: "tlv_parcels", 682: "tlv_preservation", 772: "tlv_permits",
          801: "tlv_tama38_policy", 837: "tlv_landuse_lots", 512: "tlv_stat_areas", 589: "tlv_arnona_res",
          423: "tlv_rail_red", 766: "tlv_rail_purple", 764: "tlv_rail_green", 954: "tlv_metro_lines",
          528: "tlv_plans", 387: "tlv_streets",  # 387 = road segments with street names (speed-limit layer)
          527: "tlv_addresses", 503: "tlv_green", 511: "tlv_neighbourhoods"}  # map only, not model features


def get(url, **params):
    for attempt in range(4):  # ponytail: simple retry, city server is slow
        try:
            r = S.get(url, params=params, timeout=180)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            print("  retry", attempt + 1, e)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(url)


def download_layer(lid, name, page=2000):
    out = RAW / f"{name}.geojson"
    if out.exists():
        print(name, "exists"); return
    meta = get(f"{TLV}/{lid}", f="json")
    oid = next(f["name"] for f in meta["fields"] if f["type"] == "esriFieldTypeOID")
    n = get(f"{TLV}/{lid}/query", where="1=1", returnCountOnly="true", f="json")["count"]
    feats = []
    for off in range(0, n, page):
        feats += get(f"{TLV}/{lid}/query", where="1=1", outFields="*", outSR=2039, f="geojson",
                     orderByFields=oid, resultOffset=off, resultRecordCount=page)["features"]
        time.sleep(0.5)  # be polite
    assert len(feats) == n, f"{name}: got {len(feats)} of {n}"
    out.write_text(json.dumps({"type": "FeatureCollection", "features": feats}), encoding="utf-8")
    print(f"{name}: {n}")


if __name__ == "__main__":
    for lid, name in LAYERS.items():
        download_layer(lid, name)

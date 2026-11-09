"""Download raw data: declared complexes (CKAN API), nadlan deals, OSM buildings, Tel Aviv GIS layers.

Three files sit behind bot protection on e.data.gov.il and must be downloaded by hand
in a browser into data/raw/ (complex polygons, master plans, national parcels; see README).
"""
import json, time
from pathlib import Path
import pandas as pd
import requests

RAW = Path(__file__).parent.parent / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)
S = requests.Session()
S.headers["User-Agent"] = "university-research-pinui-binui"

CKAN = "https://data.gov.il/api/3/action/datastore_search"
COMPLEXES_ID = "f65a0daf-f737-49c5-9424-d378d52104f5"
TLV = "https://gisn.tel-aviv.gov.il/arcgis/rest/services/IView2/MapServer"
TLV_LAYERS = {513: "tlv_buildings", 524: "tlv_parcels", 682: "tlv_preservation",
              772: "tlv_permits", 801: "tlv_tama38_policy"}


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


def download_complexes():
    j = get(CKAN, resource_id=COMPLEXES_ID, limit=5000)["result"]
    df = pd.DataFrame(j["records"]).drop(columns="_id")
    assert len(df) == j["total"], "paging needed"
    df.to_csv(RAW / "complexes.csv", index=False, encoding="utf-8-sig")
    print("complexes:", len(df))


def download_layer(lid, name, page=2000):
    out = RAW / f"{name}.geojson"
    if out.exists():
        print(name, "exists, skip"); return
    meta = get(f"{TLV}/{lid}", f="json")
    oid = next(f["name"] for f in meta["fields"] if f["type"] == "esriFieldTypeOID")
    n = get(f"{TLV}/{lid}/query", where="1=1", returnCountOnly="true", f="json")["count"]
    feats = []
    for off in range(0, n, page):
        feats += get(f"{TLV}/{lid}/query", where="1=1", outFields="*", outSR=2039, f="geojson",
                     orderByFields=oid, resultOffset=off, resultRecordCount=page)["features"]
        print(f"  {name} {len(feats)}/{n}", end="\r")
        time.sleep(0.5)  # be polite
    assert len(feats) == n, f"{name}: got {len(feats)} of {n}"
    out.write_text(json.dumps({"type": "FeatureCollection", "features": feats}), encoding="utf-8")
    print(f"\n{name}: {n}")


NADLAN_ZIP = ("https://www.odata.org.il/dataset/84f2bc2d-87a0-474e-a3ea-63d7bb9b5447/resource/"
              "5eb859da-6236-4b67-bcd1-ec4b90875739/download/.zip")  # Public Knowledge Workshop copy, CC-BY


def download_nadlan():
    import zipfile
    p = RAW / "nadlan_big_cities.zip"
    if not p.exists():
        r = S.get(NADLAN_ZIP, timeout=600)
        r.raise_for_status()
        p.write_bytes(r.content)
    zipfile.ZipFile(p).extractall(RAW / "nadlan")
    print("nadlan: big cities extracted")


OSM = "https://download.geofabrik.de/asia/israel-and-palestine-latest-free.shp.zip"  # ODbL


def download_osm():
    import zipfile
    p = RAW / "osm" / "israel-free.shp.zip"
    p.parent.mkdir(exist_ok=True)
    if not p.exists():
        r = S.get(OSM, timeout=900)
        r.raise_for_status()
        p.write_bytes(r.content)
    z = zipfile.ZipFile(p)
    z.extractall(p.parent, [n for n in z.namelist() if n.startswith("gis_osm_buildings")])
    print("osm: buildings extracted")


if __name__ == "__main__":
    download_complexes()
    download_nadlan()
    download_osm()
    for lid, name in TLV_LAYERS.items():
        download_layer(lid, name)

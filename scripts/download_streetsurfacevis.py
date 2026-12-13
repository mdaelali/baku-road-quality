import csv, json, os, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

TOKEN = os.environ["MAPILLARY_TOKEN"]
SPLIT = os.environ.get("SPLIT", "split_grouped.csv")
OUT = os.environ.get("SSV_OUT", "ssv_images")
os.makedirs(OUT, exist_ok=True)
ids = [r["mapillary_image_id"] for r in csv.DictReader(open(SPLIT, encoding="utf-8"))]

def thumb_url(image_id):
    req = urllib.request.Request(
        f"https://graph.mapillary.com/{image_id}?fields=thumb_1024_url",
        headers={"Authorization": "OAuth " + TOKEN})
    return json.loads(urllib.request.urlopen(req, timeout=30).read())["thumb_1024_url"]

def fetch(image_id):
    dst = os.path.join(OUT, f"{image_id}.jpg")
    if os.path.exists(dst):
        return "exists"
    for attempt in range(6):
        try:
            open(dst, "wb").write(urllib.request.urlopen(thumb_url(image_id), timeout=60).read())
            return "ok"
        except Exception:
            time.sleep(2 * (attempt + 1))
    return "failed"

with ThreadPoolExecutor(max_workers=4) as ex:
    results = list(ex.map(fetch, ids))
print({k: results.count(k) for k in set(results)})

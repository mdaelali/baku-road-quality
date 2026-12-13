import csv, json, os, random, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor

SRC = "C:/Users/user/Downloads/baku_1000_dataset.csv"
OUT = "C:/Users/user/baku_reviewer_work/label_sample"
N = 200
SEED = 2026
TOKEN = os.environ["MAPILLARY_TOKEN"]

rows = list(csv.DictReader(open(SRC, encoding="utf-8")))
sample = random.Random(SEED).sample(rows, N)

def thumb_url(image_id):
    req = urllib.request.Request(
        f"https://graph.mapillary.com/{image_id}?fields=thumb_1024_url",
        headers={"Authorization": "OAuth " + TOKEN})
    return json.loads(urllib.request.urlopen(req, timeout=30).read())["thumb_1024_url"]

def fetch(row):
    import time
    iid = row["image_id"]
    dst = os.path.join(OUT, "images", f"{iid}.jpg")
    for attempt in range(6):
        try:
            if not os.path.exists(dst):
                data = urllib.request.urlopen(thumb_url(iid), timeout=60).read()
                open(dst, "wb").write(data)
            return iid
        except Exception as e:
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"failed {iid}")

with ThreadPoolExecutor(max_workers=4) as ex:
    done = list(ex.map(fetch, sample))
print("downloaded", len(done))

ids = [r["image_id"] for r in sample]
with open(os.path.join(OUT, "ids_for_labelers.json"), "w", encoding="utf-8") as f:
    json.dump(ids, f)

key_path = "C:/Users/user/baku_reviewer_work/answer_key_model_predictions.csv"
with open(key_path, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["image_id", "captured_at", "prediction", "good_prob", "inter_prob", "poor_prob"])
    for r in sample:
        w.writerow([r["image_id"], r["captured_at"], r["prediction"], r["good_prob"], r["inter_prob"], r["poor_prob"]])
print("key written", key_path)

import csv, collections
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

SRC = "C:/Users/user/Downloads/streetSurfaceVis_v1_0.csv"
OUT = "C:/Users/user/baku_reviewer_work/split_grouped.csv"
LABEL = {"excellent": 0, "good": 0, "intermediate": 1, "bad": 2, "very_bad": 2}

rows = list(csv.DictReader(open(SRC, encoding="utf-8")))
rows = [r for r in rows if r["surface_quality"] in LABEL]
y = np.array([LABEL[r["surface_quality"]] for r in rows])
groups = np.array([r["user_id"] for r in rows])

sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=2026)
folds = list(sgkf.split(np.zeros(len(rows)), y, groups))
split_of = np.empty(len(rows), dtype=object)
for k, (_, test_idx) in enumerate(folds):
    if k == 0:
        split_of[test_idx] = "test"
    elif k == 1:
        split_of[test_idx] = "val"
    else:
        split_of[test_idx] = "train"

with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["mapillary_image_id", "user_id", "split", "label"])
    for r, s, lab in zip(rows, split_of, y):
        w.writerow([r["mapillary_image_id"], r["user_id"], s, lab])

by_split = {s: set(groups[split_of == s]) for s in ["train", "val", "test"]}
print("overlap train/test users:", len(by_split["train"] & by_split["test"]))
print("overlap train/val users:", len(by_split["train"] & by_split["val"]))
for s in ["train", "val", "test"]:
    idx = split_of == s
    counts = collections.Counter(y[idx].tolist())
    print(s, "images", int(idx.sum()), "users", len(by_split[s]), "class counts", dict(sorted(counts.items())))
print("written", OUT)

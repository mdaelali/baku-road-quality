import csv, math
from collections import defaultdict

SRC = "C:/Users/user/Downloads/baku_1000_dataset.csv"
CELL = 0.03
rows = list(csv.DictReader(open(SRC, encoding="utf-8")))
import datetime
def year(r):
    return datetime.datetime.utcfromtimestamp(int(r["captured_at"]) / 1000).year

def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0, c - h) * 100, min(1, c + h) * 100)

cells = defaultdict(lambda: {"n": 0, "good": 0, "inter": 0, "poor": 0})
for r in rows:
    if not (2012 <= year(r) <= 2016):
        continue
    key = (math.floor(float(r["latitude"]) / CELL) * CELL, math.floor(float(r["longitude"]) / CELL) * CELL)
    c = cells[key]
    c["n"] += 1
    c[{"good": "good", "intermediate": "inter", "poor": "poor"}[r["prediction"].lower()]] += 1

print(f"{'cell lat':>9} {'cell lon':>9} {'n':>3} {'Poor%':>6} {'95% CI Poor':>17} {'Inter+Poor%':>12}")
for key, c in sorted(cells.items(), key=lambda kv: -kv[1]["poor"] / kv[1]["n"]):
    if c["n"] < 15:
        continue
    lo, hi = wilson(c["poor"], c["n"])
    ip = 100 * (c["inter"] + c["poor"]) / c["n"]
    print(f"{key[0]:9.2f} {key[1]:9.2f} {c['n']:3d} {100*c['poor']/c['n']:6.1f} [{lo:5.1f}, {hi:5.1f}] {ip:12.1f}")

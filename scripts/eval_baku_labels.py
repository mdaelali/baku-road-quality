import csv, glob, math, sys
from collections import Counter
from sklearn.metrics import cohen_kappa_score

KEY = "C:/Users/user/baku_reviewer_work/answer_key_model_predictions.csv"
ORDER = {"good": 0, "intermediate": 1, "poor": 2}
MAP = {"Good": "good", "Intermediate": "intermediate", "Poor": "poor"}

def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h) * 100, min(1, c + h) * 100

key = {r["image_id"]: MAP[r["prediction"]] for r in csv.DictReader(open(KEY, encoding="utf-8"))}
files = sorted(glob.glob("C:/Users/user/baku_reviewer_work/labels_*.csv"))
if not files:
    sys.exit("no labels_*.csv files found in C:/Users/user/baku_reviewer_work/")
raters = {}
for f in files:
    rows = list(csv.DictReader(open(f, encoding="utf-8")))
    name = rows[0]["rater"]
    raters[name] = {r["image_id"]: r["label"] for r in rows if r["label"]}
    print(f"{name}: labeled {len(raters[name])} of {len(key)}; cannot_judge = {sum(v=='cannot_judge' for v in raters[name].values())}")

names = list(raters)
primary = raters[names[0]]
usable = [i for i in key if primary.get(i) in ORDER]
n_judge = len(usable)
correct = sum(primary[i] == key[i] for i in usable)
lo, hi = wilson(correct, n_judge)
print(f"model vs {names[0]}: accuracy {100*correct/n_judge:.1f}% (95% CI {lo:.1f}-{hi:.1f}), n = {n_judge}")
within1 = sum(abs(ORDER[primary[i]] - ORDER[key[i]]) <= 1 for i in usable)
print(f"within-one-class: {100*within1/n_judge:.1f}%")
cm = Counter((key[i], primary[i]) for i in usable)
print("confusion (rows = model, cols = rater):")
for m in ORDER:
    print(f"  {m:13s}", [cm[(m, r)] for r in ORDER])

if len(names) > 1:
    other = raters[names[1]]
    both = [i for i in usable if other.get(i) in ORDER]
    a = [primary[i] for i in both]
    b = [other[i] for i in both]
    print(f"inter-rater ({names[0]} vs {names[1]}): n = {len(both)}, kappa = {cohen_kappa_score(a, b, weights='linear'):.3f} (linear weights)")
    ag = sum(x == y for x, y in zip(a, b)) / len(both)
    print(f"raw agreement: {100*ag:.1f}%")
    cons = [i for i in both if primary[i] == other[i]]
    c_ok = sum(key[i] == primary[i] for i in cons)
    lo2, hi2 = wilson(c_ok, len(cons))
    print(f"model accuracy on items both raters agree on: {100*c_ok/len(cons):.1f}% (95% CI {lo2:.1f}-{hi2:.1f}), n = {len(cons)}")

import csv, glob, math, os
import numpy as np
from sklearn.metrics import f1_score

RESULTS = "results"

def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)

rng = np.random.default_rng(2026)
for path in sorted(glob.glob(os.path.join(RESULTS, "*_test_predictions.csv"))):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    y = np.array([int(r["y_true"]) for r in rows])
    p = np.array([int(r["y_pred"]) for r in rows])
    users = np.array([r["group_id"] for r in rows])
    acc = (y == p).mean()
    lo, hi = wilson(int((y == p).sum()), len(y))
    uniq = np.unique(users)
    idx_by_user = {u: np.where(users == u)[0] for u in uniq}
    boot_acc, boot_f1 = [], []
    for _ in range(2000):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_user[u] for u in pick])
        boot_acc.append((y[idx] == p[idx]).mean())
        boot_f1.append(f1_score(y[idx], p[idx], average="macro", labels=[0,1,2], zero_division=0))
    name = os.path.basename(path).replace("_test_predictions.csv", "")
    print(f"{name}: n={len(y)}, accuracy {100*acc:.2f}% (Wilson 95% {100*lo:.2f}-{100*hi:.2f}; "
          f"user-cluster bootstrap {100*np.percentile(boot_acc,2.5):.2f}-{100*np.percentile(boot_acc,97.5):.2f}), "
          f"macro F1 {f1_score(y,p,average='macro',labels=[0,1,2],zero_division=0):.4f} (bootstrap 95% {np.percentile(boot_f1,2.5):.4f}-{np.percentile(boot_f1,97.5):.4f})")

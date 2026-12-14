import argparse, csv, json, os, time
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision import transforms as T

def macro_f1(y, p, k=3):
    f = []
    for c in range(k):
        tp = np.sum((y == c) & (p == c)); fp = np.sum((y != c) & (p == c)); fn = np.sum((y == c) & (p != c))
        f.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return float(np.mean(f))

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=["custom", "resnet50", "effb0", "effb3", "convnext"])
ap.add_argument("--crop", default="road", choices=["road", "full"])
ap.add_argument("--test_crop", default=None, choices=["road", "full"])
ap.add_argument("--eval_only", action="store_true")
ap.add_argument("--size", type=int, default=None)
ap.add_argument("--ep1", type=int, default=8)
ap.add_argument("--ep2", type=int, default=8)
ap.add_argument("--tag", default="")
ap.add_argument("--eval_split", default="test", choices=["val", "test"])
ap.add_argument("--split", default="split_grouped.csv")
ap.add_argument("--images", default="ssv_images")
ap.add_argument("--out", default="results")
ap.add_argument("--workers", type=int, default=4)
args = ap.parse_args()

os.makedirs(args.out, exist_ok=True)
SIZE = args.size or {"custom": 224, "resnet50": 224, "effb0": 224, "effb3": 300, "convnext": 320}[args.model]
torch.manual_seed(2026)
np.random.seed(2026)
dev = torch.device("cuda")


def road_crop(img):
    w, h = img.size
    return img.crop((int(0.10 * w), int(0.50 * h), int(0.90 * w), int(0.90 * h)))


class DS(Dataset):
    def __init__(self, rows, train, crop):
        self.rows = rows
        self.train = train
        self.crop = crop
        aug = [T.RandomHorizontalFlip(), T.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1)),
               T.ColorJitter(contrast=0.2)] if train else []
        self.tf = T.Compose(aug + [T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = ImageOps.exif_transpose(Image.open(os.path.join(args.images, r["mapillary_image_id"] + ".jpg")).convert("RGB"))
        if self.crop == "road":
            img = road_crop(img)
        img = img.resize((SIZE, SIZE), Image.BILINEAR)
        return self.tf(img), int(r["label"])


all_rows = list(csv.DictReader(open(args.split, encoding="utf-8")))
def readable(path):
    try:
        with Image.open(path) as im:
            im.load()
        return True
    except Exception:
        return False


rows = [r for r in all_rows if readable(os.path.join(args.images, r["mapillary_image_id"] + ".jpg"))]
print("usable images:", len(rows), "of", len(all_rows), flush=True)
split = {s: [r for r in rows if r["split"] == s] for s in ["train", "val", "test"]}
for s in split:
    print(s, len(split[s]), flush=True)

tr_counts = np.bincount([int(r["label"]) for r in split["train"]], minlength=3)
class_w = torch.tensor(tr_counts.sum() / (3 * tr_counts), dtype=torch.float32, device=dev)

loaders = {
    "train": DataLoader(DS(split["train"], True, args.crop), batch_size=32, shuffle=True, num_workers=args.workers, drop_last=False),
    "val": DataLoader(DS(split["val"], False, args.crop), batch_size=32, num_workers=args.workers),
    "test": DataLoader(DS(split["test"], False, args.test_crop or args.crop), batch_size=32, num_workers=args.workers),
}


def build():
    if args.model == "custom":
        layers, c = [], 3
        for f in [32, 64, 128, 256]:
            layers += [nn.Conv2d(c, f, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(f), nn.MaxPool2d(2)]
            c = f
        return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(c, 3)), None
    if args.model == "resnet50":
        m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.DEFAULT)
        feat, head = m.fc.in_features, "fc"
        m.fc = nn.Identity(); body = m
    elif args.model == "effb0":
        m = torchvision.models.efficientnet_b0(weights=torchvision.models.EfficientNet_B0_Weights.DEFAULT)
        feat = m.classifier[1].in_features; m.classifier = nn.Identity(); body = m
    elif args.model == "effb3":
        m = torchvision.models.efficientnet_b3(weights=torchvision.models.EfficientNet_B3_Weights.DEFAULT)
        feat = m.classifier[1].in_features; m.classifier = nn.Identity(); body = m
    else:
        m = torchvision.models.convnext_small(weights=torchvision.models.ConvNeXt_Small_Weights.DEFAULT)
        feat = m.classifier[2].in_features; m.classifier[2] = nn.Identity(); body = m
    net = nn.Sequential(body, nn.Dropout(0.3), nn.Linear(feat, 3))
    return net, body


model, body = build()
model.to(dev)


def wce(logits, y):
    return nn.functional.cross_entropy(logits, y, weight=class_w)


def run_epoch(loader, train, opt=None, scaler=None):
    model.train(train)
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(dev), y.to(dev)
        with torch.set_grad_enabled(train), torch.autocast("cuda", dtype=torch.float16):
            loss = wce(model(x), y)
        if train:
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
        total += loss.item() * len(y); n += len(y)
    return total / n


def fit(epochs, lr, cosine, params):
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs) if cosine else None
    scaler = torch.amp.GradScaler("cuda")
    best, best_state, bad = 1e9, None, 0
    for ep in range(epochs):
        t = time.time()
        tr = run_epoch(loaders["train"], True, opt, scaler)
        va = run_epoch(loaders["val"], False)
        if sched: sched.step()
        print(f"  ep {ep+1}/{epochs} train {tr:.4f} val {va:.4f} {time.time()-t:.0f}s", flush=True)
        if va < best - 1e-4:
            best, bad = va, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 4: break
    model.load_state_dict(best_state)


if args.eval_only:
    model.load_state_dict(torch.load(os.path.join(args.out, f"{args.model}{args.tag}_{args.crop}.pt"), map_location=dev))
elif body is None:
    fit(20, 1e-3, False, model.parameters())
else:
    for p in body.parameters(): p.requires_grad = False
    fit(args.ep1, 3e-4, False, [p for p in model.parameters() if p.requires_grad])
    for p in body.parameters(): p.requires_grad = True
    fit(args.ep2, 8e-5, True, model.parameters())

model.eval()
if not args.eval_only:
    torch.save(model.state_dict(), os.path.join(args.out, f"{args.model}{args.tag}_{args.crop}.pt"))
probs, ys = [], []
with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
    for x, y in loaders[args.eval_split]:
        probs.append(torch.softmax(model(x.to(dev)).float(), 1).cpu().numpy()); ys.append(y.numpy())
probs = np.concatenate(probs); y_true = np.concatenate(ys); y_pred = probs.argmax(1)
metrics = {
    "model": args.model, "train_crop": args.crop, "test_crop": args.test_crop or args.crop, "size": SIZE, "split": args.eval_split, "n_test": int(len(y_true)),
    "accuracy": float(np.mean(y_true == y_pred)),
    "macro_f1": macro_f1(y_true, y_pred),
    "within_one": float(np.mean(np.abs(y_true - y_pred) <= 1)),
    "ordinal_mae": float(np.mean(np.abs(y_true - y_pred))),
}
os.makedirs(args.out, exist_ok=True)
tag = f"{args.model}{args.tag}_{args.crop}" + (f"_test{args.test_crop}" if args.test_crop and args.test_crop != args.crop else "") + ("" if args.eval_split == "test" else "_" + args.eval_split)
json.dump(metrics, open(os.path.join(args.out, f"{tag}_metrics.json"), "w"), indent=2)
test_rows = [r for r in split[args.eval_split]]
with open(os.path.join(args.out, f"{tag}_test_predictions.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["mapillary_image_id", "group_id", "y_true", "y_pred", "p_good", "p_inter", "p_poor"])
    for r, t, p, pr in zip(test_rows, y_true, y_pred, probs):
        w.writerow([r["mapillary_image_id"], r["group_id"], int(t), int(p), *[f"{v:.6f}" for v in pr]])
print(json.dumps(metrics, indent=2), flush=True)

import csv, json, os, sys, argparse
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=["custom", "resnet50", "effb0", "effb3", "convnext"])
ap.add_argument("--split", default="split_grouped.csv")
ap.add_argument("--images", default="ssv_images")
ap.add_argument("--size", type=int, default=224)
ap.add_argument("--out", default="results")
ap.add_argument("--epoch_scale", type=float, default=1.0)
args = ap.parse_args()
tf.keras.utils.set_random_seed(2026)

rows = [r for r in csv.DictReader(open(args.split, encoding="utf-8"))]
rows = [r for r in rows if os.path.exists(os.path.join(args.images, r["mapillary_image_id"] + ".jpg"))]
print("usable images:", len(rows))

def make_ds(split, shuffle, aug):
    sub = [r for r in rows if r["split"] == split]
    paths = [os.path.join(args.images, r["mapillary_image_id"] + ".jpg") for r in sub]
    labels = [int(r["label"]) for r in sub]
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    def load(p, y):
        img = tf.image.decode_jpeg(tf.io.read_file(p), channels=3)
        img = tf.image.resize(img, (args.size, args.size))
        return img, y
    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE)
    if shuffle:
        ds = ds.shuffle(2048, seed=2026)
    if aug:
        aug_layers = tf.keras.Sequential([
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(15 / 360),
            tf.keras.layers.RandomTranslation(0.1, 0.1),
            tf.keras.layers.RandomZoom(0.1),
            tf.keras.layers.RandomContrast(0.2),
        ])
        ds = ds.map(lambda x, y: (aug_layers(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(32).prefetch(tf.data.AUTOTUNE), sub

train_ds, _ = make_ds("train", True, True)
val_ds, _ = make_ds("val", False, False)
test_ds, test_rows = make_ds("test", False, False)

counts = np.bincount([int(r["label"]) for r in rows if r["split"] == "train"], minlength=3)
class_weight = {i: float(counts.sum() / (3 * c)) for i, c in enumerate(counts)}
print("class weights:", class_weight)

inp = tf.keras.Input((args.size, args.size, 3))
if args.model == "custom":
    x = tf.keras.layers.Rescaling(1 / 255)(inp)
    for f in [32, 64, 128, 256]:
        x = tf.keras.layers.Conv2D(f, 3, padding="same", activation="relu")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    backbone = None
else:
    if args.model == "resnet50":
        base = tf.keras.applications.ResNet50(include_top=False, weights="imagenet", input_shape=(args.size, args.size, 3))
        x = tf.keras.applications.resnet50.preprocess_input(inp)
    elif args.model == "effb0":
        base = tf.keras.applications.EfficientNetB0(include_top=False, weights="imagenet", input_shape=(args.size, args.size, 3))
        x = inp
    elif args.model == "effb3":
        base = tf.keras.applications.EfficientNetB3(include_top=False, weights="imagenet", input_shape=(args.size, args.size, 3))
        x = inp
    else:
        base = tf.keras.applications.ConvNeXtSmall(include_top=False, weights="imagenet", input_shape=(args.size, args.size, 3))
        x = inp
    backbone = base
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.3)(x)
out = tf.keras.layers.Dense(3, activation="softmax")(x)
model = tf.keras.Model(inp, out)

def wloss(y_true, y_pred):
    w = tf.gather(tf.constant([class_weight[0], class_weight[1], class_weight[2]], tf.float32), tf.cast(y_true, tf.int32))
    ce = tf.keras.losses.sparse_categorical_crossentropy(y_true, y_pred)
    return tf.reduce_mean(w * ce)

def fit(epochs, lr, cosine):
    sched = tf.keras.optimizers.schedules.CosineDecay(lr, epochs * 100) if cosine else lr
    model.compile(tf.keras.optimizers.AdamW(sched, weight_decay=1e-4), loss=wloss, metrics=["accuracy"])
    es = tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True, monitor="val_loss")
    model.fit(train_ds, validation_data=val_ds, epochs=max(1, int(epochs * args.epoch_scale)), callbacks=[es], verbose=2)

if backbone is None:
    fit(20, 1e-3, False)
else:
    backbone.trainable = False
    fit(8, 3e-4, False)
    backbone.trainable = True
    fit(8, 8e-5, True)

probs = model.predict(test_ds, verbose=0)
y_true = np.array([int(r["label"]) for r in test_rows])
y_pred = probs.argmax(1)
metrics = {
    "model": args.model, "size": args.size, "n_test": int(len(y_true)),
    "accuracy": float(accuracy_score(y_true, y_pred)),
    "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    "within_one": float(np.mean(np.abs(y_true - y_pred) <= 1)),
    "ordinal_mae": float(mean_absolute_error(y_true, y_pred)),
}
os.makedirs(args.out, exist_ok=True)
json.dump(metrics, open(os.path.join(args.out, f"{args.model}_{args.size}_metrics.json"), "w"), indent=2)
with open(os.path.join(args.out, f"{args.model}_{args.size}_test_predictions.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["mapillary_image_id", "group_id", "y_true", "y_pred", "p_good", "p_inter", "p_poor"])
    for r, t, p, pr in zip(test_rows, y_true, y_pred, probs):
        w.writerow([r["mapillary_image_id"], r["group_id"], t, p, *[f"{v:.6f}" for v in pr]])
print(json.dumps(metrics, indent=2))

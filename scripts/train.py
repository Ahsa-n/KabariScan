"""Train a MobileNetV3-Small classifier with transfer learning.

Training runs in two phases:
  1. head:      the pretrained backbone is frozen and only the new classifier layer learns.
  2. fine-tune: the last --unfreeze backbone layers are unfrozen and trained with a small
                learning rate. BatchNorm layers stay frozen so small datasets don't break them.

Typical runs:
  # stage A: learn materials from public datasets
  python scripts/train.py --data data/processed/pretrain --out models/pretrain
  # stage B: learn the Pakistani classes, starting from the stage A backbone
  python scripts/train.py --data data/processed/finetune --out models/finetune --init-from models/pretrain
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
import keras
from keras import layers

AUTOTUNE = tf.data.AUTOTUNE


def load_split(data: Path, part: str, img: int, batch: int, shuffle: bool, class_names=None):
    return keras.utils.image_dataset_from_directory(
        data / part,
        labels="inferred",
        label_mode="int",
        class_names=class_names,
        image_size=(img, img),
        batch_size=batch,
        shuffle=shuffle,
        seed=42,
    )


def augmenter() -> keras.Sequential:
    # Phone photos vary in angle, distance and light, so augment for those.
    return keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.15),
        layers.RandomTranslation(0.08, 0.08),
        layers.RandomContrast(0.2),
        layers.RandomBrightness(0.2, value_range=(0, 255)),
    ], name="augment")


def build_model(num_classes: int, img: int, weights: str | None, dropout: float) -> tuple[keras.Model, keras.Model]:
    backbone = keras.applications.MobileNetV3Small(
        input_shape=(img, img, 3),
        include_top=False,
        weights=weights,
        include_preprocessing=True,  # takes raw 0-255 pixels, so the app needs no extra scaling
    )
    backbone.trainable = False
    inputs = keras.Input((img, img, 3), name="image")
    x = backbone(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="probs")(x)
    return keras.Model(inputs, outputs, name="kabariscan"), backbone


def get_backbone(model: keras.Model) -> keras.Model:
    return next(l for l in model.layers if isinstance(l, keras.Model))


def class_weights(ds, num_classes: int) -> dict[int, float]:
    counts = np.zeros(num_classes)
    for _, y in ds.unbatch():
        counts[int(y)] += 1
    counts = np.maximum(counts, 1)
    w = counts.sum() / (num_classes * counts)
    return {i: float(v) for i, v in enumerate(w)}


def unfreeze(backbone: keras.Model, n_last: int) -> None:
    backbone.trainable = True
    cut = max(0, len(backbone.layers) - n_last)
    for i, layer in enumerate(backbone.layers):
        layer.trainable = i >= cut and not isinstance(layer, layers.BatchNormalization)


def run_phase(model, train_ds, val_ds, epochs, lr, weights, out: Path, name: str):
    model.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
        keras.callbacks.CSVLogger(str(out / f"history_{name}.csv")),
    ]
    print(f"\n=== phase: {name} ({epochs} epochs, lr={lr}) ===")
    hist = model.fit(train_ds, validation_data=val_ds, epochs=epochs, class_weight=weights, callbacks=callbacks)
    return hist.history


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="folder with train/ val/ test/ subfolders")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--init-from", type=Path, default=None, help="model folder whose backbone weights to reuse")
    ap.add_argument("--weights", default="imagenet", help="'imagenet' or 'none' (none is only for quick tests)")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--epochs-head", type=int, default=12)
    ap.add_argument("--epochs-fine", type=int, default=12)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-fine", type=float, default=1e-5)
    ap.add_argument("--unfreeze", type=int, default=40, help="number of last backbone layers to fine-tune")
    ap.add_argument("--dropout", type=float, default=0.3)
    args = ap.parse_args()

    keras.utils.set_random_seed(42)
    args.out.mkdir(parents=True, exist_ok=True)

    train_raw = load_split(args.data, "train", args.img_size, args.batch, shuffle=True)
    names = train_raw.class_names
    val_raw = load_split(args.data, "val", args.img_size, args.batch, shuffle=False, class_names=names)
    print(f"classes: {names}")

    aug = augmenter()
    train_ds = train_raw.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
    val_ds = val_raw.prefetch(AUTOTUNE)
    weights = class_weights(train_raw, len(names))

    model, backbone = build_model(len(names), args.img_size, None if args.weights == "none" else args.weights, args.dropout)
    if args.init_from:
        src = keras.models.load_model(args.init_from / "model.keras")
        backbone.set_weights(get_backbone(src).get_weights())
        print(f"backbone weights loaded from {args.init_from}")
    model.summary(print_fn=lambda s: None)

    history = {"head": run_phase(model, train_ds, val_ds, args.epochs_head, args.lr_head, weights, args.out, "head")}
    if args.epochs_fine > 0:
        unfreeze(backbone, args.unfreeze)
        history["fine"] = run_phase(model, train_ds, val_ds, args.epochs_fine, args.lr_fine, weights, args.out, "fine")

    model.save(args.out / "model.keras")
    (args.out / "labels.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    (args.out / "history.json").write_text(json.dumps(history, indent=2, default=float), encoding="utf-8")
    _, val_acc = model.evaluate(val_ds, verbose=0)
    print(f"\nSaved {args.out / 'model.keras'}  (val accuracy {val_acc:.3f})")


if __name__ == "__main__":
    main()

"""Evaluate a trained model on the test split.

Writes to --report (default reports/<model folder name>/):
  metrics.json          accuracy, macro F1 and per-class precision / recall / F1
  confusion_matrix.png  which classes get mixed up

Works with the Keras model (model.keras) or the exported TFLite file (--tflite), so you can
check how much accuracy the int8 conversion costs.

  python scripts/evaluate.py --model models/finetune --data data/processed/finetune
  python scripts/evaluate.py --model models/finetune --data data/processed/finetune --tflite models/finetune/kabariscan_int8.tflite
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
import keras
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from common import ROOT, read_labels


def predict_keras(model_dir: Path, ds) -> np.ndarray:
    model = keras.models.load_model(model_dir / "model.keras")
    return model.predict(ds, verbose=0)


def predict_tflite(path: Path, ds) -> tuple[np.ndarray, float]:
    try:
        interp = tf.lite.Interpreter(model_path=str(path))
        interp.allocate_tensors()
    except RuntimeError:
        # some TF builds fail to set up the XNNPACK delegate for int8 models; plain kernels still work
        interp = tf.lite.Interpreter(
            model_path=str(path),
            experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
        )
        interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    probs, times = [], []
    for x, _ in ds.unbatch().batch(1):
        x = x.numpy()
        if inp["dtype"] != np.float32:
            scale, zero = inp["quantization"]
            x = np.clip(np.round(x / scale + zero), -128 if inp["dtype"] == np.int8 else 0, 127 if inp["dtype"] == np.int8 else 255)
        interp.set_tensor(inp["index"], x.astype(inp["dtype"]))
        t = time.perf_counter()
        interp.invoke()
        times.append(time.perf_counter() - t)
        y = interp.get_tensor(out["index"]).astype(np.float32)
        if out["dtype"] != np.float32:
            scale, zero = out["quantization"]
            y = (y - zero) * scale
        probs.append(y[0])
    return np.array(probs), float(np.median(times) * 1000)


def plot_confusion(cm: np.ndarray, labels: list[str], path: Path, title: str) -> None:
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(1 + 0.8 * len(labels), 0.8 + 0.7 * len(labels)))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if norm[i, j] > 0.5 else "black", fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True, help="model folder with model.keras and labels.txt")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--tflite", type=Path, default=None)
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--img-size", type=int, default=224)
    args = ap.parse_args()

    labels = read_labels(args.model)
    ds = keras.utils.image_dataset_from_directory(
        args.data / "test", labels="inferred", label_mode="int", class_names=labels,
        image_size=(args.img_size, args.img_size), batch_size=32, shuffle=False,
    )
    y_true = np.concatenate([y.numpy() for _, y in ds])

    latency_ms = None
    if args.tflite:
        probs, latency_ms = predict_tflite(args.tflite, ds)
        kind = args.tflite.name
    else:
        probs = predict_keras(args.model, ds)
        kind = "model.keras"
    y_pred = probs.argmax(axis=1)

    report_dir = args.report or ROOT / "reports" / args.model.name
    report_dir.mkdir(parents=True, exist_ok=True)
    stem = "tflite" if args.tflite else "keras"
    per_class = classification_report(y_true, y_pred, labels=range(len(labels)), target_names=labels,
                                      output_dict=True, zero_division=0)
    metrics = {
        "model": kind,
        "test_images": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(per_class["macro avg"]["f1-score"]),
        "per_class": {k: per_class[k] for k in labels},
    }
    if latency_ms is not None:
        metrics["median_latency_ms_cpu"] = latency_ms
        metrics["size_mb"] = round(args.tflite.stat().st_size / 1e6, 2)
    (report_dir / f"metrics_{stem}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    cm = confusion_matrix(y_true, y_pred, labels=range(len(labels)))
    plot_confusion(cm, labels, report_dir / f"confusion_matrix_{stem}.png", f"{kind} - test accuracy {metrics['accuracy']:.1%}")

    print(classification_report(y_true, y_pred, labels=range(len(labels)), target_names=labels, zero_division=0))
    print(f"accuracy {metrics['accuracy']:.3f}  macro F1 {metrics['macro_f1']:.3f}")
    if latency_ms is not None:
        print(f"TFLite size {metrics['size_mb']} MB, median latency {latency_ms:.1f} ms per image on this CPU")
    print(f"reports written to {report_dir}")


if __name__ == "__main__":
    main()

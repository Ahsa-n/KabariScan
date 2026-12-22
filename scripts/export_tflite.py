"""Export a trained model to TensorFlow Lite for the Android app.

Uses post-training int8 quantization: weights and activations are stored as 8-bit integers,
calibrated on a sample of training images. Input stays float32 RGB pixels in 0-255 and output
stays float32 class probabilities, so the app does not need to handle quantization itself.

  python scripts/export_tflite.py --model models/finetune --data data/processed/finetune
"""
from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

import tensorflow as tf
import keras


def representative_data(train_dir: Path, img: int, n: int):
    ds = keras.utils.image_dataset_from_directory(
        train_dir, labels=None, image_size=(img, img), batch_size=1, shuffle=True, seed=7,
    ).take(n)

    def gen():
        for x in ds:
            yield [tf.cast(x, tf.float32)]
    return gen


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True, help="processed data folder; train/ is used for calibration")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--calibration-images", type=int, default=200)
    ap.add_argument("--float16", action="store_true", help="also write a float16 model for comparison")
    args = ap.parse_args()

    model = keras.models.load_model(args.model / "model.keras")
    with tempfile.TemporaryDirectory() as tmp:
        saved = Path(tmp) / "saved_model"
        model.export(str(saved), verbose=False)

        conv = tf.lite.TFLiteConverter.from_saved_model(str(saved))
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = representative_data(args.data / "train", args.img_size, args.calibration_images)
        int8_path = args.model / "kabariscan_int8.tflite"
        int8_path.write_bytes(conv.convert())
        print(f"wrote {int8_path}  ({int8_path.stat().st_size / 1e6:.2f} MB)")

        if args.float16:
            conv = tf.lite.TFLiteConverter.from_saved_model(str(saved))
            conv.optimizations = [tf.lite.Optimize.DEFAULT]
            conv.target_spec.supported_types = [tf.float16]
            f16_path = args.model / "kabariscan_fp16.tflite"
            f16_path.write_bytes(conv.convert())
            print(f"wrote {f16_path}  ({f16_path.stat().st_size / 1e6:.2f} MB)")

    shutil.copy(args.model / "labels.txt", args.model / "kabariscan_labels.txt")
    print("next: python scripts/evaluate.py --model", args.model, "--data", args.data, "--tflite", int8_path)


if __name__ == "__main__":
    main()

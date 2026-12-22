"""End-to-end smoke test on tiny synthetic images: prepare -> train -> export -> evaluate.

It checks that the pipeline runs, not that the model is good. Uses random backbone weights
so it needs no download. Run with:  python -m pytest tests -q
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
from common import class_ids, load_config  # noqa: E402


def run(*args):
    subprocess.run([sys.executable, *map(str, args)], check=True, cwd=ROOT)


def make_images(raw: Path, n: int = 14) -> None:
    rng = np.random.default_rng(0)
    for i, cid in enumerate(class_ids(load_config())):
        folder = raw / "pakistan" / cid
        folder.mkdir(parents=True)
        for k in range(n):
            img = rng.integers(0, 60, (96, 128, 3), dtype=np.uint8)
            img[..., i % 3] += np.uint8(40 + 20 * (i // 3))  # a colour cue per class
            Image.fromarray(img).save(folder / f"{k}.png")


def test_pipeline(tmp_path):
    raw, data, model = tmp_path / "raw", tmp_path / "processed", tmp_path / "model"
    make_images(raw)
    run(SCRIPTS / "prepare_data.py", "--mode", "finetune", "--raw", raw, "--out", data)
    run(SCRIPTS / "train.py", "--data", data, "--out", model, "--weights", "none", "--img-size", "96",
        "--batch", "16", "--epochs-head", "1", "--epochs-fine", "1")
    assert (model / "model.keras").exists()
    run(SCRIPTS / "export_tflite.py", "--model", model, "--data", data, "--img-size", "96", "--calibration-images", "10")
    tfl = model / "kabariscan_int8.tflite"
    assert tfl.exists() and tfl.stat().st_size > 0
    report = tmp_path / "report"
    run(SCRIPTS / "evaluate.py", "--model", model, "--data", data, "--img-size", "96", "--tflite", tfl, "--report", report)
    metrics = json.loads((report / "metrics_tflite.json").read_text())
    assert metrics["test_images"] > 0 and 0 <= metrics["accuracy"] <= 1
    assert (report / "confusion_matrix_tflite.png").exists()


def test_bottle_demo_prepare(tmp_path):
    # folder names spelled differently from the config must still be found
    raw = tmp_path / "raw"
    for k, folder in enumerate(["pet", "GLASS", "AluCan", "hdpem"]):
        d = raw / "public" / "drinking_waste" / folder
        d.mkdir(parents=True)
        for i in range(10):
            Image.fromarray(np.full((40, 40, 3), 20 * k + i, np.uint8)).save(d / f"{i}.jpg")
    out = tmp_path / "bottles"
    run(SCRIPTS / "prepare_data.py", "--mode", "bottles", "--raw", raw, "--out", out)
    for cid in ["pet_bottle", "glass_bottle", "aluminium_can", "hdpe_bottle"]:
        n = sum(len(list((out / part / cid).glob("*.jpg"))) for part in ["train", "val", "test"])
        assert n == 10, (cid, n)

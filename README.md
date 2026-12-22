# KabariScan

Point your phone camera at a piece of trash and KabariScan tells you what it is and roughly what a Pakistani kabari pays for it.

Most waste-sorting apps follow Western recycling rules ("blue bin or black bin"). In Pakistan, recyclables are sold: kabaris and scrap mandis buy PET bottles, cardboard, raddi, cans and metal by the kilo. KabariScan is built around that, with classes that match what kabaris buy and a rate table that can be updated as prices change.

**Status:** version 1 in progress. The training pipeline is ready. The first working demo focuses on bottles and cans; the full 9-class dataset and the Android app come next.

## First demo: bottles and cans

Before collecting Pakistani photos, a first model is trained only on the [Drinking Waste](https://www.kaggle.com/datasets/arkadiyhacks/drinking-waste-classification) dataset (CC0) to tell apart:

| Class | Examples |
|---|---|
| PET bottle | water and soft drink bottles |
| Glass bottle | glass drink bottles |
| Aluminium can | soft drink and energy drink cans |
| HDPE bottle | milk bottles, hard plastic bottles |

```bash
python scripts/prepare_data.py --mode bottles
python scripts/train.py --data data/processed/bottles --out models/bottles
python scripts/evaluate.py --model models/bottles --data data/processed/bottles
python scripts/export_tflite.py --model models/bottles --data data/processed/bottles
```

The dataset's photos are mostly whole, clean items on plain backgrounds, so this demo is expected to struggle with crushed bottles, cluttered backgrounds and anything that is not a bottle or can. Those cases are what the Pakistani dataset in the full version is for.

## How it works

1. A small image classifier (MobileNetV3-Small) looks at the camera frame and picks one of 9 classes.
2. It runs on the phone with TensorFlow Lite, so it works offline and costs nothing per scan.
3. The app shows the class with a price range from a rate table, for example *"PET bottle: kabari pays about Rs 50/kg; clean, sorted bottles fetch more at a mandi."*

Version 1 recognises **one item at a time**. Scanning a whole pile at once needs object detection and is planned for version 2.

## Classes

| Class | Urdu | Examples |
|---|---|---|
| PET bottle | پلاسٹک کی بوتل | water, Pepsi and juice bottles |
| Shopper (plastic bag) | شاپر | grocery shoppers, soft plastic film |
| Hard plastic | سخت پلاسٹک | buckets, containers, broken chairs |
| Cardboard (gatta) | گتہ | shipping, cereal and shoe boxes |
| Paper (raddi) | ردی | newspaper, notebooks, office paper |
| Aluminium can | ٹین کا ڈبہ | Pepsi, Coke and energy drink cans |
| Glass bottle | شیشے کی بوتل | ketchup, jam and glass drink bottles |
| Metal scrap (loha / tin) | لوہا | ghee tins, nails, iron pieces |
| Other | دیگر | food waste, tissue, mixed rubbish with no resale value |

The class list lives in [`configs/classes.yaml`](configs/classes.yaml).

## Training approach

Training uses transfer learning in two stages:

- **Stage A, materials:** start from MobileNetV3-Small pretrained on ImageNet and train it on public waste datasets mapped to six broad materials (cardboard, glass, metal, paper, plastic, other).
- **Stage B, Pakistani classes:** reuse the stage A backbone and fine-tune on photos of local items for the 9 classes above.

Each stage trains the new classifier layer first, then fine-tunes the last backbone layers with a small learning rate. The model is then converted to TensorFlow Lite with int8 quantization (about 1 MB) and checked again on the test set, so any accuracy lost in conversion is measured, not assumed.

## Data

| Source | Used for | Notes |
|---|---|---|
| [Drinking Waste](https://www.kaggle.com/datasets/arkadiyhacks/drinking-waste-classification) | Bottle demo | PET, glass, aluminium can, HDPE; CC0 |
| [Garbage Dataset](https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2) | Stage A | 10 classes of household waste |
| [TrashNet](https://www.kaggle.com/datasets/feyzazkefe/trashnet) | Stage A | 6 classes |
| [RealWaste](https://archive.ics.uci.edu/dataset/908/realwaste) | Stage A | landfill photos, 9 material types |
| Own photos of Pakistani trash | Stage B | collected for this project, see the [photo guide](docs/photo-guide.md) |

Check each dataset's licence before redistributing images. Raw images are not stored in this repo; see [`data/README.md`](data/README.md) for the folder layout.

## Run it

Training is meant for a free GPU on Google Colab or Kaggle: open [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb). Part A trains the bottle demo, part B the full version. To run the full version locally:

```bash
pip install -r requirements.txt

# Stage A: public datasets -> materials
python scripts/prepare_data.py --mode pretrain
python scripts/train.py --data data/processed/pretrain --out models/pretrain

# Stage B: Pakistani photos -> 9 classes
python scripts/prepare_data.py --mode finetune
python scripts/train.py --data data/processed/finetune --out models/finetune --init-from models/pretrain

# Test, export and test the exported model
python scripts/evaluate.py --model models/finetune --data data/processed/finetune
python scripts/export_tflite.py --model models/finetune --data data/processed/finetune
python scripts/evaluate.py --model models/finetune --data data/processed/finetune \
    --tflite models/finetune/kabariscan_int8.tflite
```

`evaluate.py` writes accuracy, per-class scores and a confusion matrix to `reports/`.

Run the pipeline test (tiny synthetic images, about 30 seconds on a CPU):

```bash
python -m pytest tests -q
```

## Results

To be filled in once the Pakistani dataset is collected and the models are trained:

| Model | Test accuracy | Macro F1 | Size | Latency |
|---|---|---|---|---|
| Stage A only | – | – | – | – |
| Stage A + B (Keras) | – | – | – | – |
| Stage A + B (TFLite int8) | – | – | – | – |

## Roadmap

- [x] Training, evaluation and TFLite export pipeline
- [ ] Bottle demo: train on Drinking Waste, test on real phone photos of bottles (whole and crushed)
- [ ] Collect 100–200 photos per class of Pakistani trash
- [ ] Train stage A and stage B, fill in the results table
- [ ] Android app with live camera classification
- [ ] Kabari and mandi rate table (Supabase), updated weekly
- [ ] Publish the Pakistani dataset on Kaggle / Hugging Face
- [ ] Version 2: detect several items in one frame (object detection)

## Repository layout

```
configs/classes.yaml       classes and public-dataset mapping
scripts/prepare_data.py    clean, de-duplicate and split images
scripts/train.py           two-phase transfer learning (MobileNetV3-Small)
scripts/evaluate.py        metrics and confusion matrix (Keras or TFLite)
scripts/export_tflite.py   int8 TensorFlow Lite export
notebooks/train_colab.ipynb  full run on a free Colab GPU
docs/photo-guide.md        how to photograph items for the dataset
tests/test_smoke.py        end-to-end pipeline test
```

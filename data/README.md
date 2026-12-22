# Data layout

Images are not committed to Git (see `.gitignore`). Put them here:

```
data/raw/public/drinking_waste/<class folders>    Drinking Waste (Kaggle: arkadiyhacks/drinking-waste-classification), bottle demo
data/raw/public/garbage_dataset/<class folders>   Garbage Dataset (Kaggle: sumn2u/garbage-classification-v2)
data/raw/public/trashnet/<class folders>          TrashNet
data/raw/public/realwaste/<class folders>         RealWaste (UCI)
data/raw/pakistan/<class id>/                     own photos, one folder per class in configs/classes.yaml
```

Only the folders listed under `public_mapping` in `configs/classes.yaml` are used; if a download names its folders differently, adjust the mapping.

`scripts/prepare_data.py` writes the cleaned, de-duplicated and split images to `data/processed/<mode>/{train,val,test}/<class>/`.

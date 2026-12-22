# Photo guide for the Pakistani dataset

The model will only be as good as these photos. The goal is photos that look like what the app will see: ordinary items, held or placed in front of an ordinary phone camera, in homes and streets.

## How many

- Aim for **150 photos per class** (at least 100). More for classes that look alike: shopper vs hard plastic, cardboard vs paper, aluminium can vs metal scrap.
- Keep classes roughly balanced. A class with three times more photos than the rest pulls the model towards it.

## What to vary

For each class, mix:

- **Items:** many different brands, sizes and colours. 150 photos of the same Nestlé bottle teach the model one bottle, not "PET bottle".
- **Condition:** new, crushed, torn, dirty, wet, with and without labels and caps.
- **Background:** floor, table, hand, bed sheet, road, grass, inside a bag.
- **Light:** daylight, tube light, evening, a bit of shadow. Avoid flash.
- **Angle and distance:** from above, from the side, close up, arm's length.
- **Phones:** if friends help, different phone cameras are a bonus.

## Rules

- **One main item per photo**, filling roughly a third to most of the frame. That is what version 1 is trained for.
- Keep the item **in focus**. Retake blurry photos.
- **No people's faces** and no personal documents (bills, ID cards) in raw paper photos.
- Do not edit photos or add filters.
- If you are unsure which class an item belongs to, leave it out and note it. Unclear labels hurt more than missing photos.

## Where to save them

Put each photo in the folder for its class:

```
data/raw/pakistan/
  pet_bottle/
  plastic_bag/
  hard_plastic/
  cardboard/
  paper/
  aluminium_can/
  glass_bottle/
  metal_scrap/
  other/
```

File names do not matter. Then run `python scripts/prepare_data.py --mode finetune`; it removes duplicates and reports any class with too few photos.

## Collection log

Keep a short log (date, place, who took the photos, roughly how many per class). It makes the dataset easier to describe when it is published.

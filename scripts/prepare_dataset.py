from pathlib import Path
import shutil

SOURCE = Path("/home/irezer/practice_food/food-101/images")
DEST = Path("/home/irezer/practice_food/dataset")

classes = [
    "pizza",
    "hamburger",
    "steak",
    "ice_cream",
    "ramen",
    "caesar_salad",
    "fried_rice",
    "apple_pie",
    "baklava",
    "bruschetta"
]

if DEST.exists():
    shutil.rmtree(DEST)

DEST.mkdir(parents=True, exist_ok=True)

for cls in classes:
    src = SOURCE / cls
    dst = DEST / cls

    if not src.exists():
        print(f"SKIP {cls}: folder not found")
        continue

    dst.mkdir(parents=True, exist_ok=True)

    files = sorted(src.glob("*.jpg"))[:500]

    for file in files:
        shutil.copy(file, dst / file.name)

    print(f"{cls}: {len(files)} images")

from pathlib import Path
from sklearn.model_selection import train_test_split
import shutil

SOURCE = Path("/home/irezer/practice_food/dataset")
TARGET = Path("/home/irezer/practice_food/data")

if TARGET.exists():
    shutil.rmtree(TARGET)

for cls_dir in sorted(SOURCE.iterdir()):
    if not cls_dir.is_dir():
        continue

    images = sorted(cls_dir.glob("*.jpg"))

    if len(images) == 0:
        print(f"SKIP {cls_dir.name}: 0 images")
        continue

    train, temp = train_test_split(
        images,
        test_size=0.3,
        random_state=42
    )

    val, test = train_test_split(
        temp,
        test_size=0.5,
        random_state=42
    )

    for subset, files in {
        "train": train,
        "val": val,
        "test": test
    }.items():
        dst = TARGET / subset / cls_dir.name
        dst.mkdir(parents=True, exist_ok=True)

        for file in files:
            shutil.copy(file, dst / file.name)

    print(f"{cls_dir.name}: train={len(train)}, val={len(val)}, test={len(test)}")

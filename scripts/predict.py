import argparse
import json
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
from PIL import Image
from torchvision import datasets, transforms, models


PROJECT = Path("/home/irezer/practice_food")
DATA_DIR = PROJECT / "data"
MODEL_PATH = PROJECT / "models" / "vit_b16_best.pth"
HISTORY_PATH = PROJECT / "results" / "prediction_history.json"

IMG_SIZE = 224

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

classes = datasets.ImageFolder(DATA_DIR / "train").classes
num_classes = len(classes)

tfms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

model = models.vit_b_16(weights=None)
model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()


def predict_image(image_path):
    image_path = Path(image_path)
    image = Image.open(image_path).convert("RGB")
    tensor = tfms(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)[0]
        top_probs, top_idxs = torch.topk(probs, 3)

    top3 = []

    for prob, idx in zip(top_probs, top_idxs):
        top3.append({
            "class": classes[idx.item()],
            "confidence": round(float(prob.item()), 4)
        })

    record = {
        "datetime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "image": str(image_path),
        "top3": top3,
        "prediction": top3[0]["class"],
        "confidence": top3[0]["confidence"]
    }

    if HISTORY_PATH.exists():
        with open(HISTORY_PATH, "r", encoding="utf-8") as f:
            history = json.load(f)
    else:
        history = []

    history.append(record)

    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=4)

    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    args = parser.parse_args()

    result = predict_image(args.image)

    print("Top-3 predictions:")
    for i, item in enumerate(result["top3"], start=1):
        print(f"{i}. {item['class']}: {item['confidence'] * 100:.2f}%")

    print("Saved to history:", HISTORY_PATH)

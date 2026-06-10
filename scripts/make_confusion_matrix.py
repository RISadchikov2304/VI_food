import json
from pathlib import Path

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report


PROJECT = Path("/home/irezer/practice_food")
DATA_DIR = PROJECT / "data"
MODEL_PATH = PROJECT / "models" / "vit_b16_best.pth"
RESULTS_DIR = PROJECT / "results"

RESULTS_DIR.mkdir(exist_ok=True)

BATCH_SIZE = 8
IMG_SIZE = 224

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tfms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

test_ds = datasets.ImageFolder(DATA_DIR / "test", transform=tfms)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

classes = test_ds.classes
num_classes = len(classes)

model = models.vit_b_16(weights=None)
model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()

all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        outputs = model(images)
        preds = torch.argmax(outputs, dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

cm = confusion_matrix(all_labels, all_preds)

plt.figure(figsize=(12, 10))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=classes,
    yticklabels=classes
)
plt.xlabel("Predicted class")
plt.ylabel("True class")
plt.title("Confusion Matrix: ViT-B16")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "vit_b16_confusion_matrix.png", dpi=300)

report = classification_report(
    all_labels,
    all_preds,
    target_names=classes,
    output_dict=True,
    zero_division=0
)

with open(RESULTS_DIR / "vit_b16_classification_report.json", "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=4)

print("Saved:")
print(RESULTS_DIR / "vit_b16_confusion_matrix.png")
print(RESULTS_DIR / "vit_b16_classification_report.json")

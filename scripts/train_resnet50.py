import time
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

PROJECT = Path("/home/irezer/practice_food")
DATA_DIR = PROJECT / "data"
MODEL_DIR = PROJECT / "models"
RESULTS_DIR = PROJECT / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

MODEL_NAME = "ResNet50"

BATCH_SIZE = 8
EPOCHS = 3
IMG_SIZE = 224
LR = 0.001

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

train_tfms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

eval_tfms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

train_ds = datasets.ImageFolder(DATA_DIR / "train", transform=train_tfms)
val_ds = datasets.ImageFolder(DATA_DIR / "val", transform=eval_tfms)
test_ds = datasets.ImageFolder(DATA_DIR / "test", transform=eval_tfms)

train_loader = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

classes = train_ds.classes
num_classes = len(classes)

print("Classes:", classes)
print("Train:", len(train_ds))
print("Val:", len(val_ds))
print("Test:", len(test_ds))

model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

for param in model.parameters():
    param.requires_grad = False

model.fc = nn.Linear(model.fc.in_features, num_classes)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.fc.parameters(), lr=LR)


def evaluate(loader):
    model.eval()
    all_preds = []
    all_labels = []
    loss_sum = 0.0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            preds = torch.argmax(outputs, dim=1)

            loss_sum += loss.item()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)

    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels,
        all_preds,
        average="macro",
        zero_division=0
    )

    return {
        "loss": loss_sum / len(loader),
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


history = []
best_f1 = 0.0
start_train = time.time()

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0.0

    print(f"Epoch {epoch + 1}/{EPOCHS}")

    for batch_idx, (images, labels) in enumerate(train_loader, start=1):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        train_loss += loss.item()

        if batch_idx % 50 == 0:
            print(f"  batch {batch_idx}/{len(train_loader)}, loss={loss.item():.4f}")

    val_metrics = evaluate(val_loader)

    epoch_result = {
        "epoch": epoch + 1,
        "train_loss": train_loss / len(train_loader),
        **val_metrics
    }

    history.append(epoch_result)

    print("Validation:", epoch_result)

    if val_metrics["f1"] > best_f1:
        best_f1 = val_metrics["f1"]
        torch.save(model.state_dict(), MODEL_DIR / "resnet50_best.pth")
        print("Saved best model")


train_time = time.time() - start_train

model.load_state_dict(
    torch.load(MODEL_DIR / "resnet50_best.pth", map_location=device)
)

test_start = time.time()
test_metrics = evaluate(test_loader)
test_time = time.time() - test_start

model_size_mb = (MODEL_DIR / "resnet50_best.pth").stat().st_size / 1024 / 1024
avg_inference_time = test_time / len(test_ds)

result = {
    "model": MODEL_NAME,
    "classes": classes,
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "image_size": IMG_SIZE,
    "learning_rate": LR,
    "device": str(device),
    "trainable_part": "final fully connected classification layer only",
    "train_time_sec": train_time,
    "model_size_mb": model_size_mb,
    "avg_inference_time_sec": avg_inference_time,
    "test_metrics": test_metrics,
    "history": history
}

with open(RESULTS_DIR / "resnet50_results.json", "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=4)

print("Final test metrics:")
print(test_metrics)
print("Model size MB:", model_size_mb)
print("Avg inference sec:", avg_inference_time)

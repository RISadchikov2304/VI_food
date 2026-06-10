import argparse
import json
import time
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

BATCH_SIZE = 8
EPOCHS = 3
IMG_SIZE = 224
LR = 0.001


def build_model(model_name, num_classes):
    if model_name == "mobilenet_v3":
        weights = models.MobileNet_V3_Large_Weights.DEFAULT
        model = models.mobilenet_v3_large(weights=weights)
        for p in model.parameters():
            p.requires_grad = False
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
        trainable_params = model.classifier[3].parameters()

    elif model_name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT
        model = models.efficientnet_b0(weights=weights)
        for p in model.parameters():
            p.requires_grad = False
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        trainable_params = model.classifier[1].parameters()

    elif model_name == "densenet121":
        weights = models.DenseNet121_Weights.DEFAULT
        model = models.densenet121(weights=weights)
        for p in model.parameters():
            p.requires_grad = False
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
        trainable_params = model.classifier.parameters()

    elif model_name == "vit_b16":
        weights = models.ViT_B_16_Weights.DEFAULT
        model = models.vit_b_16(weights=weights)
        for p in model.parameters():
            p.requires_grad = False
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
        trainable_params = model.heads.head.parameters()

    else:
        raise ValueError(f"Unknown model: {model_name}")

    return model, trainable_params


def evaluate(model, loader, criterion, device):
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        required=True,
        choices=[
            "mobilenet_v3",
            "efficientnet_b0",
            "densenet121",
            "vit_b16"
        ]
    )
    args = parser.parse_args()

    model_name = args.model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Model:", model_name)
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

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    classes = train_ds.classes
    num_classes = len(classes)

    print("Classes:", classes)
    print("Train:", len(train_ds))
    print("Val:", len(val_ds))
    print("Test:", len(test_ds))

    model, trainable_params = build_model(model_name, num_classes)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(trainable_params, lr=LR)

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

        val_metrics = evaluate(model, val_loader, criterion, device)

        epoch_result = {
            "epoch": epoch + 1,
            "train_loss": train_loss / len(train_loader),
            **val_metrics
        }

        history.append(epoch_result)
        print("Validation:", epoch_result)

        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            torch.save(model.state_dict(), MODEL_DIR / f"{model_name}_best.pth")
            print("Saved best model")

    train_time = time.time() - start_train

    model.load_state_dict(
        torch.load(MODEL_DIR / f"{model_name}_best.pth", map_location=device)
    )

    test_start = time.time()
    test_metrics = evaluate(model, test_loader, criterion, device)
    test_time = time.time() - test_start

    model_size_mb = (MODEL_DIR / f"{model_name}_best.pth").stat().st_size / 1024 / 1024
    avg_inference_time = test_time / len(test_ds)

    result = {
        "model": model_name,
        "classes": classes,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "image_size": IMG_SIZE,
        "learning_rate": LR,
        "device": str(device),
        "trainable_part": "final classification layer only",
        "train_time_sec": train_time,
        "model_size_mb": model_size_mb,
        "avg_inference_time_sec": avg_inference_time,
        "test_metrics": test_metrics,
        "history": history
    }

    with open(RESULTS_DIR / f"{model_name}_results.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=4)

    print("Final test metrics:")
    print(test_metrics)
    print("Model size MB:", model_size_mb)
    print("Avg inference sec:", avg_inference_time)


if __name__ == "__main__":
    main()

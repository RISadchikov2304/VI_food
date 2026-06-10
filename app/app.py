import json
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
import gradio as gr
from PIL import Image
from torchvision import datasets, transforms, models


PROJECT = Path("/home/irezer/practice_food")
DATA_DIR = PROJECT / "data"
MODEL_PATH = PROJECT / "models" / "vit_b16_best.pth"
RESULTS_DIR = PROJECT / "results"
HISTORY_PATH = RESULTS_DIR / "prediction_history.json"

RESULTS_DIR.mkdir(exist_ok=True)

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


def save_history(record):
    if HISTORY_PATH.exists():
        with open(HISTORY_PATH, "r", encoding="utf-8") as f:
            history = json.load(f)
    else:
        history = []

    history.append(record)

    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=4)


def predict(image):
    if image is None:
        return {}, "Изображение не загружено."

    image = image.convert("RGB")
    tensor = tfms(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)[0]
        top_probs, top_idxs = torch.topk(probs, 3)

    top3 = {}

    for prob, idx in zip(top_probs, top_idxs):
        class_name = classes[idx.item()]
        confidence = float(prob.item())
        top3[class_name] = confidence

    record = {
        "datetime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "prediction": list(top3.keys())[0],
        "confidence": round(list(top3.values())[0], 4),
        "top3": [
            {
                "class": class_name,
                "confidence": round(confidence, 4)
            }
            for class_name, confidence in top3.items()
        ]
    }

    save_history(record)

    text = "Top-3 результата:\n"
    for i, item in enumerate(record["top3"], start=1):
        text += f"{i}. {item['class']} — {item['confidence'] * 100:.2f}%\n"

    return top3, text


def show_history():
    if not HISTORY_PATH.exists():
        return "История пока пуста."

    with open(HISTORY_PATH, "r", encoding="utf-8") as f:
        history = json.load(f)

    last_items = history[-10:]

    text = ""
    for item in reversed(last_items):
        text += (
            f"{item['datetime']} | "
            f"{item['prediction']} | "
            f"{item['confidence'] * 100:.2f}%\n"
        )

    return text


with gr.Blocks(title="Распознавание блюда по фотографии") as demo:
    gr.Markdown("# Распознавание блюда по фотографии")
    gr.Markdown("Модель: ViT-B16. Выводит Top-3 наиболее вероятных класса и сохраняет историю запросов.")

    with gr.Row():
        image_input = gr.Image(type="pil", label="Загрузите фото блюда")
        label_output = gr.Label(num_top_classes=3, label="Вероятности классов")

    text_output = gr.Textbox(label="Top-3 предсказания", lines=5)

    predict_btn = gr.Button("Распознать блюдо")
    predict_btn.click(
        fn=predict,
        inputs=image_input,
        outputs=[label_output, text_output]
    )

    gr.Markdown("## История последних запросов")
    history_output = gr.Textbox(label="История", lines=10)
    history_btn = gr.Button("Обновить историю")
    history_btn.click(
        fn=show_history,
        inputs=None,
        outputs=history_output
    )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)

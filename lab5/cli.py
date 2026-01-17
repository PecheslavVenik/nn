import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms


class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 16 * 16, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def load_classes(path: Path):
    if path.exists():
        return json.loads(path.read_text())
    return ["horse", "human"]


def predict(image_path: Path, weights_path: Path, classes_path: Path, threshold: float, device: str):
    if not image_path.exists():
        raise FileNotFoundError(f"Изображение не найдено: {image_path}")
    if not weights_path.exists():
        raise FileNotFoundError(
            f"Файл весов не найден: {weights_path}. "
            "Сначала обучите модель и сохраните веса в model_weights/cnn.pt."
        )

    classes = load_classes(classes_path)
    if len(classes) != 2:
        raise ValueError(f"Ожидалось 2 класса, получено: {classes}")

    model = SimpleCNN().to(device)
    state = torch.load(weights_path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    transform = transforms.Compose(
        [
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
        ]
    )

    image = Image.open(image_path).convert("RGB")
    x = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x).squeeze(1)
        prob = torch.sigmoid(logits).item()

    pred_idx = 1 if prob >= threshold else 0
    return classes[pred_idx], prob


def main():
    parser = argparse.ArgumentParser(description="CLI: человек или лошадь")
    parser.add_argument("--image", required=True, help="Путь к изображению")
    parser.add_argument(
        "--weights",
        default=None,
        help="Путь к весам модели (по умолчанию: lab5/model_weights/cnn.pt)",
    )
    parser.add_argument(
        "--classes",
        default=None,
        help="Путь к classes.json (по умолчанию: lab5/model_weights/classes.json)",
    )
    parser.add_argument("--threshold", type=float, default=0.5, help="Порог для решения")
    parser.add_argument("--cpu", action="store_true", help="Принудительно использовать CPU")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    weights_path = Path(args.weights) if args.weights else base_dir / "model_weights" / "cnn.pt"
    classes_path = Path(args.classes) if args.classes else base_dir / "model_weights" / "classes.json"

    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    label, prob = predict(
        image_path=Path(args.image),
        weights_path=weights_path,
        classes_path=classes_path,
        threshold=args.threshold,
        device=device,
    )

    print(f"предсказание: {label}")
    print(f"вероятность: {prob:.4f}")
    print(f"устройство: {device}")


if __name__ == "__main__":
    main()

"""Predict Stanford Dogs breed probabilities for one image."""
import argparse
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms
from checkpoint_utils import validate_checkpoint_metadata

ROOT = Path(__file__).parent
CHECKPOINT = ROOT / "stanford_dogs_efficientnet_b0.pt"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
PREPROCESS = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Image file to classify")
    parser.add_argument("--top-k", type=int, default=5, help="Number of breed predictions to show (default: 5)")
    args = parser.parse_args()

    if not args.image.is_file():
        parser.error(f"image file not found: {args.image}")
    if not 1 <= args.top_k <= 120:
        parser.error("--top-k must be between 1 and 120")
    if not CHECKPOINT.is_file():
        parser.error("model checkpoint missing; run `python train_stanford_dogs.py` first")

    checkpoint = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=True)
    class_names = validate_checkpoint_metadata(checkpoint)
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE).eval()

    with Image.open(args.image) as source:
        image = PREPROCESS(source.convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.inference_mode():
        probabilities = model(image).softmax(dim=1)[0]
    scores, indices = probabilities.topk(args.top_k)

    print(f"Predictions for {args.image} (EfficientNet-B0, {DEVICE}):")
    for score, index in zip(scores.tolist(), indices.tolist()):
        breed = class_names[index].split("-", 1)[-1].replace("_", " ")
        print(f"{breed}: {score:.1%}")


if __name__ == "__main__":
    main()

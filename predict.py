import argparse
from pathlib import Path
import torch
from PIL import Image
from torchvision import transforms
from .dataset import MEAN, STD
from .model import build_model

def load_model(checkpoint_path, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    classes = checkpoint["classes"]
    model = build_model(len(classes), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    size = int(checkpoint.get("image_size", 224))
    transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return model, classes, transform, device

def predict_image(image, model, classes, transform, device, threshold=0.65):
    if isinstance(image, (str, Path)):
        image = Image.open(image)
    image = image.convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        probabilities = torch.softmax(model(tensor), dim=1)[0]
    confidence, index = probabilities.max(dim=0)
    confidence = float(confidence.item())
    label = classes[int(index.item())] if confidence >= threshold else "Uncertain — please consult an expert"
    return {"label": label, "predicted_class": classes[int(index.item())],
            "confidence": confidence}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--checkpoint", default="models/best_model.pth")
    parser.add_argument("--threshold", type=float, default=0.65)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    model, classes, transform, device = load_model(args.checkpoint)
    result = predict_image(args.image, model, classes, transform, device, args.threshold)
    print(f"Result: {result['label']}")
    print(f"Top class: {result['predicted_class']}")
    print(f"Confidence: {result['confidence']:.2%}")

if __name__ == "__main__":
    main()

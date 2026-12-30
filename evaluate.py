import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)
from .dataset import make_datasets
from .model import build_model

def main():
    parser = argparse.ArgumentParser(description="Evaluate held-out test set")
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--checkpoint", default="models/best_model.pth")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", default="reports")
    args = parser.parse_args()

    _, _, test_ds = make_datasets(args.data)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if checkpoint["classes"] != test_ds.classes:
        raise ValueError("Checkpoint class names do not match test dataset folders.")
    model = build_model(len(test_ds.classes), pretrained=False).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in loader:
            predictions = model(images.to(device)).argmax(1).cpu()
            y_true.extend(labels.tolist())
            y_pred.extend(predictions.tolist())

    labels = list(range(len(test_ds.classes)))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0)
    metrics = {"accuracy": accuracy_score(y_true, y_pred),
               "macro_precision": precision, "macro_recall": recall, "macro_f1": f1,
               "test_samples": len(y_true), "classes": test_ds.classes}
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "classification_report.txt").write_text(
        classification_report(y_true, y_pred, labels=labels,
                              target_names=test_ds.classes, zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.6), max(6, len(labels) * 0.5)))
    image = ax.imshow(cm, interpolation="nearest")
    fig.colorbar(image, ax=ax)
    ax.set(xticks=labels, yticks=labels, xticklabels=test_ds.classes,
           yticklabels=test_ds.classes, xlabel="Predicted label", ylabel="True label",
           title="Test-set confusion matrix")
    plt.setp(ax.get_xticklabels(), rotation=90, ha="right")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=160)
    plt.close(fig)
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()

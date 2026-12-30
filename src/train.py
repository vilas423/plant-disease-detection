import argparse
import json
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from .dataset import make_datasets
from .model import build_model

def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, labels in tqdm(loader, leave=False):
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            count += labels.size(0)
    return total_loss / max(count, 1), correct / max(count, 1)

def main():
    parser = argparse.ArgumentParser(description="Train MobileNetV3 plant disease classifier")
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", default="models/best_model.pth")
    parser.add_argument("--no-pretrained", action="store_true",
                        help="Do not download/use ImageNet pretrained weights")
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")

    train_ds, val_ds, _ = make_datasets(args.data)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(len(train_ds.classes), pretrained=not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    best_val = -1.0
    history = []
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        record = {"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_acc,
                  "val_loss": val_loss, "val_accuracy": val_acc}
        history.append(record)
        print(json.dumps(record))
        if val_acc > best_val:
            best_val = val_acc
            torch.save({
                "state_dict": model.state_dict(),
                "classes": train_ds.classes,
                "image_size": 224,
                "architecture": "mobilenet_v3_small",
                "best_val_accuracy": best_val,
            }, output)
    history_path = output.parent / "training_history.json"
    history_path.write_text(json.dumps(history, indent=2))
    print(f"Best checkpoint saved to {output}; best validation accuracy={best_val:.4f}")

if __name__ == "__main__":
    main()

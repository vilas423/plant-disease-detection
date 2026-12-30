import argparse
import random
import shutil
from pathlib import Path
from PIL import Image

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def valid_image(path):
    try:
        with Image.open(path) as image:
            image.verify()
        return True
    except Exception:
        return False

def main():
    parser = argparse.ArgumentParser(description="Split class-folder images into train/val/test")
    parser.add_argument("--input", default="data/raw")
    parser.add_argument("--output", default="data/processed")
    parser.add_argument("--train", type=float, default=0.70)
    parser.add_argument("--val", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--copy", action="store_true", help="Copy files instead of moving them")
    args = parser.parse_args()
    if args.train <= 0 or args.val <= 0 or args.train + args.val >= 1:
        parser.error("train and val must be positive and sum to less than 1")
    source, output = Path(args.input), Path(args.output)
    if not source.is_dir():
        parser.error(f"Input directory does not exist: {source}")
    rng = random.Random(args.seed)
    classes = sorted(p for p in source.iterdir() if p.is_dir())
    if len(classes) < 2:
        parser.error("Create at least two class subfolders inside the input directory")
    operation = shutil.copy2 if args.copy else shutil.move
    for class_dir in classes:
        images = [p for p in class_dir.rglob("*")
                  if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS and valid_image(p)]
        rng.shuffle(images)
        if len(images) < 3:
            raise SystemExit(f"Class {class_dir.name} has fewer than 3 valid images")
        n_train = max(1, int(len(images) * args.train))
        n_val = max(1, int(len(images) * args.val))
        if n_train + n_val >= len(images):
            n_train, n_val = len(images) - 2, 1
        groups = {"train": images[:n_train],
                  "val": images[n_train:n_train+n_val],
                  "test": images[n_train+n_val:]}
        for split, paths in groups.items():
            destination = output / split / class_dir.name
            destination.mkdir(parents=True, exist_ok=True)
            for index, path in enumerate(paths):
                target = destination / f"{index:06d}_{path.name}"
                operation(str(path), str(target))
        print(f"{class_dir.name}: " + ", ".join(f"{k}={len(v)}" for k, v in groups.items()))
    print(f"Dataset split written to {output}")

if __name__ == "__main__":
    main()

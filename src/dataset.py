from pathlib import Path
from torchvision import datasets, transforms

IMAGE_SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

def get_transforms(image_size: int = IMAGE_SIZE):
    train = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(12),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    evaluate = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return train, evaluate

def make_datasets(data_dir: str | Path, image_size: int = IMAGE_SIZE):
    data_dir = Path(data_dir)
    train_tf, eval_tf = get_transforms(image_size)
    required = ("train", "val", "test")
    missing = [split for split in required if not (data_dir / split).is_dir()]
    if missing:
        raise FileNotFoundError(
            f"Missing split folders: {missing}. Run scripts/split_dataset.py first."
        )
    train_ds = datasets.ImageFolder(data_dir / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(data_dir / "val", transform=eval_tf)
    test_ds = datasets.ImageFolder(data_dir / "test", transform=eval_tf)
    if train_ds.classes != val_ds.classes or train_ds.classes != test_ds.classes:
        raise ValueError("Train, val, and test folders must contain identical class names.")
    if len(train_ds.classes) < 2:
        raise ValueError("At least two class folders are required.")
    return train_ds, val_ds, test_ds

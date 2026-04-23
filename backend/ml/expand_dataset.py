import argparse
import random
from pathlib import Path

from PIL import Image, ImageEnhance, ImageOps


VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Expand a small image dataset with lightweight offline augmentations."
    )
    parser.add_argument(
        "--dataset-root",
        type=str,
        default="dataset",
        help="Dataset root containing train/ and val/ class subfolders.",
    )
    parser.add_argument(
        "--target-per-class",
        type=int,
        default=40,
        help="Minimum number of images desired in each class folder.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible augmentations.",
    )
    return parser.parse_args()


def list_images(folder: Path):
    return [
        p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS and "_aug_" not in p.stem
    ]


def augment_image(img: Image.Image):
    out = img.copy().convert("RGB")

    if random.random() < 0.5:
        out = ImageOps.mirror(out)
    if random.random() < 0.35:
        out = ImageOps.flip(out)

    angle = random.uniform(-18, 18)
    out = out.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False)

    brightness = ImageEnhance.Brightness(out)
    out = brightness.enhance(random.uniform(0.82, 1.2))

    contrast = ImageEnhance.Contrast(out)
    out = contrast.enhance(random.uniform(0.84, 1.24))

    color = ImageEnhance.Color(out)
    out = color.enhance(random.uniform(0.84, 1.24))

    return out


def expand_class_folder(class_dir: Path, target_per_class: int):
    originals = list_images(class_dir)
    if not originals:
        print(f"Skipping {class_dir}: no source images.")
        return

    existing_count = len(
        [p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS]
    )
    if existing_count >= target_per_class:
        print(f"{class_dir}: already has {existing_count} images (target={target_per_class}).")
        return

    need = target_per_class - existing_count
    created = 0
    idx = 1

    while created < need:
        source_path = random.choice(originals)
        with Image.open(source_path) as img:
            aug = augment_image(img)

        stem = source_path.stem
        out_name = f"{stem}_aug_{idx:03d}.jpg"
        out_path = class_dir / out_name
        idx += 1

        if out_path.exists():
            continue

        aug.save(out_path, quality=92)
        created += 1

    print(f"{class_dir}: added {created} augmented images.")


def main():
    args = parse_args()
    random.seed(args.seed)

    dataset_root = Path(args.dataset_root)
    for split in ("train", "val"):
        split_dir = dataset_root / split
        if not split_dir.exists():
            print(f"Skipping missing split folder: {split_dir}")
            continue

        class_dirs = [p for p in split_dir.iterdir() if p.is_dir()]
        if not class_dirs:
            print(f"No class folders found in {split_dir}")
            continue

        print(f"\nExpanding split: {split}")
        for class_dir in sorted(class_dirs):
            expand_class_folder(class_dir, args.target_per_class)

    print("\nDataset expansion complete.")


if __name__ == "__main__":
    main()

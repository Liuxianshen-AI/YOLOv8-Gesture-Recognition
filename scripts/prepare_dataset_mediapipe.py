from __future__ import annotations

import argparse
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


def to_bbox(lm, pad: float = 0.03) -> Tuple[float, float, float, float]:
    xs = [p.x for p in lm]
    ys = [p.y for p in lm]
    x1 = clamp(min(xs) - pad)
    y1 = clamp(min(ys) - pad)
    x2 = clamp(max(xs) + pad)
    y2 = clamp(max(ys) + pad)
    xc = (x1 + x2) / 2.0
    yc = (y1 + y2) / 2.0
    w = max(1e-6, x2 - x1)
    h = max(1e-6, y2 - y1)
    return xc, yc, w, h


def normalize_class_name(raw: str) -> str:
    name = raw.strip().lower()
    name = re.sub(r"\s+", "_", name)
    name = re.sub(r"[^\w]+", "_", name)
    name = re.sub(r"_+", "_", name).strip("_")
    if not name:
        raise ValueError(f"Invalid class name from: {raw!r}")
    return name


def natural_key(text: str) -> List[object]:
    return [int(tok) if tok.isdigit() else tok for tok in re.split(r"(\d+)", text)]


def split_counts(n: int, train_ratio: float, val_ratio: float) -> Tuple[int, int, int]:
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    n_test = n - n_train - n_val
    if n >= 3:
        if n_train == 0:
            n_train, n_test = 1, max(0, n_test - 1)
        if n_val == 0:
            n_val, n_test = 1, max(0, n_test - 1)
        if n_test == 0:
            if n_train > n_val:
                n_train -= 1
            else:
                n_val -= 1
            n_test = 1
    return n_train, n_val, n_test


def sanitize_stem(src: Path, raw_dir: Path) -> str:
    rel_no_ext = src.relative_to(raw_dir).with_suffix("")
    stem = "_".join(rel_no_ext.parts)
    stem = re.sub(r"[^\w]+", "_", stem)
    stem = re.sub(r"_+", "_", stem).strip("_")
    return stem


def write_dataset_yaml(out_dir: Path, dataset_yaml: Path, class_names: List[str]) -> None:
    try:
        dataset_path = out_dir.resolve().relative_to(Path.cwd().resolve())
        dataset_path_text = dataset_path.as_posix()
    except ValueError:
        dataset_path_text = out_dir.resolve().as_posix()

    lines = [
        f"path: {dataset_path_text}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        "names:",
    ]
    for idx, name in enumerate(class_names):
        lines.append(f"  {idx}: {name}")

    dataset_yaml.parent.mkdir(parents=True, exist_ok=True)
    dataset_yaml.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build YOLO detection dataset from filename classes + MediaPipe hand boxes. "
            "Expected filename style: <class_name> (index).png"
        )
    )
    parser.add_argument("--raw_dir", type=str, default="data/raw/images")
    parser.add_argument("--out_dir", type=str, default="data/gesture_dataset")
    parser.add_argument("--model", type=str, default="models/hand_landmarker.task")
    parser.add_argument(
        "--dataset_yaml",
        type=str,
        default="configs/gesture_dataset.yaml",
        help="Will be overwritten to match generated classes.",
    )
    parser.add_argument(
        "--filename_pattern",
        type=str,
        default=r"^(?P<class>.+?)\s*\((?P<idx>\d+)\)\.(png|jpg|jpeg|bmp|webp)$",
    )
    parser.add_argument("--max_images", type=int, default=0, help="0 means all images")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--bbox_pad", type=float, default=0.03)
    args = parser.parse_args()

    if args.train_ratio <= 0 or args.val_ratio <= 0 or (args.train_ratio + args.val_ratio) >= 1:
        raise ValueError("train_ratio and val_ratio must be >0 and their sum must be <1.")

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    model_path = Path(args.model)
    dataset_yaml = Path(args.dataset_yaml)
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw image dir not found: {raw_dir}")
    if not model_path.exists():
        raise FileNotFoundError(f"MediaPipe model not found: {model_path}")

    pattern = re.compile(args.filename_pattern, re.IGNORECASE)

    all_images = sorted(
        p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if args.max_images > 0:
        all_images = all_images[: args.max_images]
    if not all_images:
        raise RuntimeError("No image files found in raw_dir.")

    class_to_images: Dict[str, List[Path]] = defaultdict(list)
    path_to_class: Dict[Path, str] = {}
    unmatched: List[Path] = []
    for p in all_images:
        m = pattern.match(p.name)
        if not m:
            unmatched.append(p)
            continue
        cls = normalize_class_name(m.group("class"))
        class_to_images[cls].append(p)
        path_to_class[p] = cls

    if not class_to_images:
        raise RuntimeError(
            "No files matched filename_pattern. Please confirm names like: class_name (1).png"
        )

    class_names = sorted(class_to_images.keys(), key=natural_key)
    class_to_id = {name: idx for idx, name in enumerate(class_names)}

    for split in ("train", "val", "test"):
        img_dir = out_dir / "images" / split
        lbl_dir = out_dir / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for p in img_dir.glob("*"):
            if p.is_file():
                p.unlink()
        for p in lbl_dir.glob("*"):
            if p.is_file():
                p.unlink()

    rng = random.Random(args.seed)
    split_assignments: Dict[Path, str] = {}
    split_cls_counter = {s: Counter() for s in ("train", "val", "test")}
    for cls in class_names:
        items = class_to_images[cls][:]
        rng.shuffle(items)
        n_train, n_val, _ = split_counts(len(items), args.train_ratio, args.val_ratio)
        for i, img_path in enumerate(items):
            if i < n_train:
                split = "train"
            elif i < n_train + n_val:
                split = "val"
            else:
                split = "test"
            split_assignments[img_path] = split
            split_cls_counter[split][cls] += 1

    base_options = python.BaseOptions(model_asset_path=str(model_path))
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=2,
        min_hand_detection_confidence=0.35,
        min_hand_presence_confidence=0.35,
    )
    landmarker = vision.HandLandmarker.create_from_options(options)

    processed = 0
    no_hand = 0
    written_counter = Counter()
    split_written_counter = {s: Counter() for s in ("train", "val", "test")}

    usable_images = [p for cls in class_names for p in class_to_images[cls]]
    for idx, src in enumerate(usable_images, 1):
        cls = path_to_class[src]
        cls_id = class_to_id[cls]
        split = split_assignments[src]
        mp_img = mp.Image.create_from_file(str(src))
        res = landmarker.detect(mp_img)
        if not res.hand_landmarks:
            no_hand += 1
            continue

        bboxes = [to_bbox(lm, pad=args.bbox_pad) for lm in res.hand_landmarks]
        bboxes.sort(key=lambda b: b[2] * b[3], reverse=True)
        xc, yc, w, h = bboxes[0]

        stem = sanitize_stem(src, raw_dir)
        dst_img = out_dir / "images" / split / f"{stem}{src.suffix.lower()}"
        dst_lbl = out_dir / "labels" / split / f"{stem}.txt"
        shutil.copy2(src, dst_img)
        dst_lbl.write_text(
            f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n",
            encoding="utf-8",
        )
        processed += 1
        written_counter[cls] += 1
        split_written_counter[split][cls] += 1

        if idx % 200 == 0:
            print(
                f"[{idx}/{len(usable_images)}] processed={processed}, "
                f"no_hand={no_hand}, unmatched={len(unmatched)}"
            )

    write_dataset_yaml(out_dir=out_dir, dataset_yaml=dataset_yaml, class_names=class_names)

    print("\nDone.")
    print(f"Raw images total:      {len(all_images)}")
    print(f"Filename matched:      {len(usable_images)}")
    print(f"Filename unmatched:    {len(unmatched)}")
    print(f"Saved trainable images:{processed}")
    print(f"Skipped (no hand box): {no_hand}")
    if unmatched:
        print("Unmatched filename samples:")
        for p in unmatched[:10]:
            print(f"  - {p}")

    print("\nClass -> ID mapping:")
    for name, idx in class_to_id.items():
        print(f"  {idx}: {name}")

    print("\nSplit target count (before hand detection skip):")
    for split in ("train", "val", "test"):
        print(f"  [{split}]")
        for cls in class_names:
            print(f"    {cls:15s}: {split_cls_counter[split][cls]}")

    print("\nSplit written count (after hand detection skip):")
    for split in ("train", "val", "test"):
        print(f"  [{split}]")
        for cls in class_names:
            print(f"    {cls:15s}: {split_written_counter[split][cls]}")

    print("\nTotal written per class:")
    for cls in class_names:
        print(f"  {cls:15s}: {written_counter[cls]}")

    print(f"\nUpdated dataset yaml: {dataset_yaml}")


if __name__ == "__main__":
    main()

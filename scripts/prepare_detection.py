"""Validate and prepare the detection dataset without copying images."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
FLOATING = ROOT / "data" / "floating_waste"
COASTAL = ROOT / "data" / "coastal_waste"
CLEAN = ROOT / "data" / "clean_sea"
OUTPUT = ROOT / "data" / "processed" / "detection"
COLAB = ROOT / "data" / "processed" / "colab_detection"
CLASSES = [
    "Plastic_Buoy",
    "Rope",
    "PET_Bottle",
    "Net",
    "Metal",
    "Styrofoam_Piece",
    "Glass",
    "Plastic_ETC",
    "Styrofoam_Buoy",
    "Plastic_Buoy_China",
    "Styrofoam_Box",
]
CLASS_ID = {name: index for index, name in enumerate(CLASSES)}
SPLITS = ("train", "val", "test")
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}


def load_positives() -> list[dict]:
    items = []
    for root, label_dir, stratum in (
        (FLOATING, "labels_bbox", "floating_waste"),
        (COASTAL, "labels", "coastal_waste"),
    ):
        for label_path in sorted((root / label_dir).glob("*.json")):
            data = json.loads(label_path.read_text(encoding="utf-8"))
            image_path = root / "images" / data["imagePath"]
            if not image_path.is_file():
                raise ValueError(f"missing image: {image_path}")

            with Image.open(image_path) as image:
                width, height = image.size
            if (width, height) != (data["imageWidth"], data["imageHeight"]):
                raise ValueError(f"dimension mismatch: {image_path}")

            yolo = []
            for shape in data["shapes"]:
                if shape["label"] not in CLASS_ID:
                    raise ValueError(f"unknown class {shape['label']}: {label_path}")
                if shape["shape_type"] != "rectangle" or len(shape["points"]) != 2:
                    raise ValueError(f"unsupported shape: {label_path}")
                (x1, y1), (x2, y2) = shape["points"]
                if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                    raise ValueError(f"invalid box {shape['points']}: {label_path}")
                yolo.append(
                    (
                        CLASS_ID[shape["label"]],
                        (x1 + x2) / 2 / width,
                        (y1 + y2) / 2 / height,
                        (x2 - x1) / width,
                        (y2 - y1) / height,
                    )
                )

            items.append(
                {
                    "image": image_path,
                    "label": label_path,
                    "stamp": datetime.fromisoformat(f"{data['date']}T{data['time']}"),
                    "device": data["device"],
                    "classes": [shape["label"] for shape in data["shapes"]],
                    "yolo": yolo,
                    "role": "positive",
                    "stratum": stratum,
                }
            )
    if not items:
        raise ValueError("no positive labels found")
    return items


def assign_sessions(items: list[dict]) -> None:
    by_device = defaultdict(list)
    for item in items:
        by_device[(item["stratum"], item["device"])].append(item)
    for (stratum, device), device_items in by_device.items():
        previous = None
        session = 0
        for item in sorted(device_items, key=lambda row: row["stamp"]):
            if previous is None or (item["stamp"] - previous).total_seconds() > 10 * 60:
                session += 1
            item["group"] = f"{stratum}:{device}:{session}"
            previous = item["stamp"]
    # ponytail: 10-minute gaps approximate flights until a real flight/session id exists.


def load_clean_negatives() -> list[dict]:
    manifest = json.loads((CLEAN / "manifest.json").read_text(encoding="utf-8"))
    ignore = json.loads((CLEAN / "ignore_buoys.coco.json").read_text(encoding="utf-8"))
    ignored_ids = {annotation["image_id"] for annotation in ignore["annotations"]}
    ignored_files = {
        image["file_name"]
        for image in ignore["images"]
        if image["id"] in ignored_ids
    }

    items = []
    for row in manifest:
        image_path = CLEAN / row["file"]
        if not image_path.is_file():
            raise ValueError(f"missing clean image: {image_path}")
        if row["subset"] == "clean_water_buoy" and row["file"] in ignored_files:
            continue
        group = (
            f"clean:ortho:{row['source_entry']}"
            if row["subset"] == "selected_coastal_background"
            else f"clean:water:{row['source_entry']}"
        )
        items.append(
            {
                "image": image_path,
                "label": "",
                "classes": [],
                "yolo": [],
                "role": "hard_negative",
                "stratum": row["subset"],
                "group": group,
            }
        )
    return items


def split_groups(items: list[dict]) -> None:
    for stratum in {item["stratum"] for item in items}:
        role_items = [item for item in items if item["stratum"] == stratum]
        groups = defaultdict(list)
        for item in role_items:
            groups[item["group"]].append(item)

        targets = {split: len(role_items) * ratio for split, ratio in RATIOS.items()}
        counts = Counter()
        for _, group_items in sorted(groups.items(), key=lambda row: (-len(row[1]), row[0])):
            split = max(
                SPLITS,
                key=lambda name: (targets[name] - counts[name]) / targets[name],
            )
            for item in group_items:
                item["split"] = split
            counts[split] += len(group_items)


def ensure_class_coverage(items: list[dict]) -> None:
    positives = [item for item in items if item["role"] == "positive"]
    groups = defaultdict(list)
    for item in positives:
        groups[item["group"]].append(item)

    for _ in groups:
        missing = [
            (split, class_name)
            for split in SPLITS
            for class_name in CLASSES
            if not any(
                item["split"] == split and class_name in item["classes"]
                for item in positives
            )
        ]
        if not missing:
            return

        target, class_name = missing[0]
        candidates = []
        for group_items in groups.values():
            donor = group_items[0]["split"]
            if donor == target or not any(class_name in item["classes"] for item in group_items):
                continue
            donor_counts = Counter(
                name
                for item in positives
                if item["split"] == donor
                for name in item["classes"]
            )
            group_counts = Counter(name for item in group_items for name in item["classes"])
            if all(donor_counts[name] > count for name, count in group_counts.items()):
                candidates.append(group_items)
        if not candidates:
            raise ValueError(f"cannot place class {class_name} in {target} without leakage")
        for item in min(candidates, key=len):
            item["split"] = target
    raise AssertionError("class coverage did not converge")


def write_outputs(items: list[dict]) -> dict:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for item in items:
        if item["role"] != "positive":
            continue
        yolo_labels = item["image"].parent.parent / "labels"
        yolo_labels.mkdir(exist_ok=True)
        text = "\n".join(" ".join((str(box[0]), *(f"{value:.8f}" for value in box[1:]))) for box in item["yolo"])
        (yolo_labels / f"{item['image'].stem}.txt").write_text(text + "\n", encoding="utf-8")

    for split in SPLITS:
        paths = [item["image"].as_posix() for item in items if item["split"] == split]
        (OUTPUT / f"{split}.txt").write_text("\n".join(paths) + "\n", encoding="utf-8")

    yaml_names = "\n".join(f"  {index}: {name}" for index, name in enumerate(CLASSES))
    (OUTPUT / "dataset.yaml").write_text(
        f"path: {ROOT.as_posix()}\n"
        f"train: {OUTPUT.joinpath('train.txt').as_posix()}\n"
        f"val: {OUTPUT.joinpath('val.txt').as_posix()}\n"
        f"test: {OUTPUT.joinpath('test.txt').as_posix()}\n"
        f"names:\n{yaml_names}\n",
        encoding="utf-8",
    )

    with (OUTPUT / "manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["image", "label", "split", "role", "stratum", "group"],
        )
        writer.writeheader()
        for item in sorted(items, key=lambda row: (row["split"], str(row["image"]))):
            writer.writerow({field: item[field] for field in writer.fieldnames})

    report = {
        "images": len(items),
        "positives": sum(item["role"] == "positive" for item in items),
        "hard_negatives": sum(item["role"] == "hard_negative" for item in items),
        "objects": sum(len(item["classes"]) for item in items),
        "splits": Counter(item["split"] for item in items),
        "split_roles": {
            split: Counter(item["role"] for item in items if item["split"] == split)
            for split in SPLITS
        },
        "split_classes": {
            split: Counter(
                name
                for item in items
                if item["split"] == split
                for name in item["classes"]
            )
            for split in SPLITS
        },
        "classes": Counter(name for item in items for name in item["classes"]),
        "groups": len({item["group"] for item in items}),
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


def verify_outputs(items: list[dict]) -> None:
    seen = set()
    for split in SPLITS:
        paths = (OUTPUT / f"{split}.txt").read_text(encoding="utf-8").splitlines()
        if not paths:
            raise AssertionError(f"empty split: {split}")
        if seen.intersection(paths):
            raise AssertionError(f"image leaked across splits: {split}")
        seen.update(paths)
    if len(seen) != len(items):
        raise AssertionError("split output lost images")
    for split in SPLITS:
        roles = {item["role"] for item in items if item["split"] == split}
        if roles != {"positive", "hard_negative"}:
            raise AssertionError(f"missing role in {split}: {roles}")
        strata = {item["stratum"] for item in items if item["split"] == split}
        expected = {item["stratum"] for item in items}
        if strata != expected:
            raise AssertionError(f"missing stratum in {split}: {strata}")
        present_classes = {
            name
            for item in items
            if item["split"] == split
            for name in item["classes"]
        }
        if present_classes != set(CLASSES):
            raise AssertionError(f"missing classes in {split}: {set(CLASSES) - present_classes}")

    group_splits = defaultdict(set)
    for item in items:
        group_splits[item["group"]].add(item["split"])
    leaked = [group for group, splits in group_splits.items() if len(splits) > 1]
    if leaked:
        raise AssertionError(f"group leakage: {leaked[:3]}")


def write_colab_bundle(items: list[dict]) -> None:
    if COLAB.exists():
        if COLAB.parent != ROOT / "data" / "processed":
            raise AssertionError(f"unsafe bundle path: {COLAB}")
        shutil.rmtree(COLAB)

    def bundled_name(item: dict) -> str:
        prefix = item["stratum"].removesuffix("_waste") if item["role"] == "positive" else "clean"
        return f"{prefix}_{item['image'].name}"

    for item in items:
        split = item["split"]
        name = bundled_name(item)
        image_target = COLAB / "images" / split / name
        label_target = COLAB / "labels" / split / f"{Path(name).stem}.txt"
        image_target.parent.mkdir(parents=True, exist_ok=True)
        label_target.parent.mkdir(parents=True, exist_ok=True)
        os.link(item["image"], image_target)
        if item["role"] == "positive":
            source_label = item["image"].parent.parent / "labels" / f"{item['image'].stem}.txt"
            shutil.copy2(source_label, label_target)
        else:
            label_target.touch()

    yaml_names = "\n".join(f"  {index}: {name}" for index, name in enumerate(CLASSES))
    (COLAB / "dataset.yaml").write_text(
        "path: /content/colab_detection\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        f"names:\n{yaml_names}\n",
        encoding="utf-8",
    )
    with (COLAB / "groups.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["bundled_name", "split", "group"])
        writer.writeheader()
        for item in items:
            writer.writerow(
                {
                    "bundled_name": bundled_name(item),
                    "split": item["split"],
                    "group": hashlib.sha256(item["group"].encode()).hexdigest()[:16],
                }
            )
    bundled = sum(path.is_file() for path in (COLAB / "images").rglob("*"))
    if bundled != len(items):
        raise AssertionError(f"bundle has {bundled} images, expected {len(items)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--colab-bundle", action="store_true")
    args = parser.parse_args()

    positives = load_positives()
    assign_sessions(positives)
    items = positives + load_clean_negatives()
    split_groups(items)
    ensure_class_coverage(items)
    if args.check_only:
        print(f"validated {len(items)} images")
        return
    report = write_outputs(items)
    verify_outputs(items)
    if args.colab_bundle:
        write_colab_bundle(items)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

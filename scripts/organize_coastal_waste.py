import csv
import json
import shutil
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "coastal_waste"
IMAGE_SOURCE = DATA / "CD_1"
LABEL_SOURCE = DATA / "TL1"
IMAGES = DATA / "images"
LABELS = DATA / "labels"


def main() -> None:
    images = {path.stem: path for path in IMAGE_SOURCE.glob("*.jpg")}
    label_files = list(LABEL_SOURCE.rglob("*.json"))
    labels = {path.stem: path for path in label_files}
    if len(images) != len(list(IMAGE_SOURCE.glob("*.jpg"))) or len(labels) != len(label_files):
        raise ValueError("duplicate image or label filename")

    missing = sorted(images.keys() - labels.keys())
    if missing:
        raise ValueError(f"missing labels: {', '.join(missing[:10])}")

    IMAGES.mkdir(exist_ok=True)
    LABELS.mkdir(exist_ok=True)
    rows = []
    for stem in sorted(images, key=lambda name: int(name.removeprefix("CD_"))):
        image = images[stem]
        label = labels[stem]
        data = json.loads(label.read_text(encoding="utf-8"))
        if Path(data["imagePath"]).stem != stem:
            raise ValueError(f"imagePath mismatch: {label}")

        shutil.copy2(image, IMAGES / image.name)
        shutil.copy2(label, LABELS / label.name)
        classes = Counter(shape["label"] for shape in data["shapes"])
        rows.append(
            {
                "image_path": f"data/coastal_waste/images/{image.name}",
                "label_path": f"data/coastal_waste/labels/{label.name}",
                "device": data.get("device", ""),
                "altitude": data.get("altitude", ""),
                "object_count": len(data["shapes"]),
                "classes": ";".join(f"{name}:{count}" for name, count in classes.items()),
            }
        )

    with (DATA / "manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

    assert {path.stem for path in IMAGES.glob("*.jpg")} == images.keys()
    assert {path.stem for path in LABELS.glob("*.json")} == images.keys()
    assert len(rows) == 1148
    print(f"organized {len(rows)} image-label pairs")


if __name__ == "__main__":
    main()

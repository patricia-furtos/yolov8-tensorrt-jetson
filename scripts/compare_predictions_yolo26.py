
import argparse
import csv
from pathlib import Path

from ultralytics import YOLO


def compare(
    reference_path: Path,
    candidate_paths: list[Path],
    image_dir: Path,
    output_path: Path,
) -> None:
    reference_model = YOLO(str(reference_path), task="detect")
    images = sorted(image_dir.glob("*.jpg"))

    if not images:
        raise FileNotFoundError(f"Nu exista imagini JPG in {image_dir}.")

    rows = []

    for candidate_path in candidate_paths:
        candidate_model = YOLO(str(candidate_path), task="detect")
        candidate_rows = []

        for index, image in enumerate(images, start=1):
            reference_results = reference_model.predict(
                str(image), imgsz=640, conf=0.25, iou=0.7, verbose=False
            )[0]
            candidate_results = candidate_model.predict(
                str(image), imgsz=640, conf=0.25, iou=0.7, verbose=False
            )[0]

            reference_boxes = reference_results.boxes
            candidate_boxes = candidate_results.boxes
            reference_classes = reference_boxes.cls.cpu().tolist()
            candidate_classes = candidate_boxes.cls.cpu().tolist()
            reference_conf = reference_boxes.conf.cpu().tolist()
            candidate_conf = candidate_boxes.conf.cpu().tolist()

            reference_counts = {}
            candidate_counts = {}
            for cls in reference_classes:
                name = reference_results.names[int(cls)]
                reference_counts[name] = reference_counts.get(name, 0) + 1
            for cls in candidate_classes:
                name = candidate_results.names[int(cls)]
                candidate_counts[name] = candidate_counts.get(name, 0) + 1

            row = [
                image.name,
                str(reference_path),
                str(candidate_path),
                len(reference_boxes),
                len(candidate_boxes),
                reference_counts == candidate_counts,
                sum(reference_conf) / len(reference_conf) if reference_conf else 0,
                sum(candidate_conf) / len(candidate_conf) if candidate_conf else 0,
            ]
            rows.append(row)
            candidate_rows.append(row)

            if index % 50 == 0:
                print(f"{candidate_path}: comparate {index}/{len(images)}")

        same_count = sum(row[5] for row in candidate_rows)
        print(
            f"{candidate_path}: clase și număr identice pentru "
            f"{same_count}/{len(candidate_rows)} imagini "
            f"({same_count / len(candidate_rows) * 100:.2f}%)."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "Image",
            "Reference model",
            "Candidate model",
            "Reference detections",
            "Candidate detections",
            "Same classes and counts",
            "Reference average confidence",
            "Candidate average confidence",
        ])
        writer.writerows(rows)

    print(f"CSV salvat: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare YOLO26n detections against a reference model."
    )
    parser.add_argument("--reference", type=Path, default=Path("yolo26n.pt"))
    parser.add_argument(
        "--candidates",
        nargs="+",
        type=Path,
        default=[Path("yolo26n.onnx")],
    )
    parser.add_argument(
        "--image-dir", type=Path, default=Path("datasets/benchmark_images")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("results/prediction_comparison.csv")
    )
    args = parser.parse_args()

    compare(args.reference, args.candidates, args.image_dir, args.output)


if __name__ == "__main__":
    main()

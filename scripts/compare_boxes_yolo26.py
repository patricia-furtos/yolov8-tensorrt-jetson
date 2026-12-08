
import argparse
import csv
from pathlib import Path

import numpy as np
from ultralytics import YOLO


def calculate_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])

    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0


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
        total_matches = 0
        total_boxes = 0
        all_ious = []

        for index, image in enumerate(images, start=1):
            reference = reference_model.predict(
                str(image), imgsz=640, conf=0.25, iou=0.7, verbose=False
            )[0]
            candidate = candidate_model.predict(
                str(image), imgsz=640, conf=0.25, iou=0.7, verbose=False
            )[0]

            reference_boxes = reference.boxes.xyxy.cpu().numpy()
            reference_classes = reference.boxes.cls.cpu().numpy()
            candidate_boxes = candidate.boxes.xyxy.cpu().numpy()
            candidate_classes = candidate.boxes.cls.cpu().numpy()
            used_candidate = set()
            matches = []

            for i, reference_box in enumerate(reference_boxes):
                best_iou = 0
                best_index = -1

                for j, candidate_box in enumerate(candidate_boxes):
                    if (
                        j in used_candidate
                        or reference_classes[i] != candidate_classes[j]
                    ):
                        continue

                    iou = calculate_iou(reference_box, candidate_box)
                    if iou > best_iou:
                        best_iou = iou
                        best_index = j

                if best_iou >= 0.5:
                    used_candidate.add(best_index)
                    matches.append(best_iou)

            matched = len(matches)
            denominator = max(len(reference_boxes), len(candidate_boxes))
            agreement = matched / denominator * 100 if denominator else 100
            total_matches += matched
            total_boxes += denominator
            all_ious.extend(matches)

            row = [
                image.name,
                str(reference_path),
                str(candidate_path),
                len(reference_boxes),
                len(candidate_boxes),
                matched,
                round(agreement, 2),
                round(float(np.mean(matches)), 4) if matches else 0,
            ]
            rows.append(row)

            if index % 50 == 0:
                print(f"{candidate_path}: comparate {index}/{len(images)}")

        agreement_percent = total_matches / total_boxes * 100 if total_boxes else 100
        average_iou = float(np.mean(all_ious)) if all_ious else 0
        print(
            f"{candidate_path}: acord cutii {agreement_percent:.2f}%, "
            f"IoU mediu {average_iou:.4f}."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "Image",
            "Reference model",
            "Candidate model",
            "Reference boxes",
            "Candidate boxes",
            "Matched boxes",
            "Agreement (%)",
            "Average IoU",
        ])
        writer.writerows(rows)

    print(f"CSV: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare YOLO26n bounding boxes against a reference model."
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
        "--output", type=Path, default=Path("results/box_comparison.csv")
    )
    args = parser.parse_args()

    compare(args.reference, args.candidates, args.image_dir, args.output)


if __name__ == "__main__":
    main()

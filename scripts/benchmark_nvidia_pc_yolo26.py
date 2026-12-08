import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import torch
import ultralytics
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark YOLO26n FP32 on a desktop NVIDIA CUDA GPU."
    )
    parser.add_argument("--model", type=Path, default=Path("yolo26n.pt"))
    parser.add_argument("--image-dir", type=Path, default=Path("datasets/test_images"))
    parser.add_argument(
        "--output", type=Path, default=Path("results/nvidia_pc_gpu_benchmark.csv")
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch CUDA nu este disponibil.")
    if args.warmup < 0 or args.runs < 1:
        raise ValueError("--warmup trebuie sa fie >= 0 si --runs trebuie sa fie >= 1.")

    images = sorted(
        path
        for path in args.image_dir.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )
    if not images:
        raise FileNotFoundError(f"Nu exista imagini de test in {args.image_dir}.")

    device = torch.cuda.get_device_name(0)
    model = YOLO(str(args.model), task="detect")
    rows = []

    print(f"GPU: {device}")
    print(f"Model: {args.model} (FP32)")
    print(f"Imagini: {len(images)}; warmup: {args.warmup}; repetari: {args.runs}")

    for image_path in images:
        for _ in range(args.warmup):
            model.predict(
                source=str(image_path),
                imgsz=args.imgsz,
                device=0,
                verbose=False,
                save=False,
            )
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        total_times = []
        inference_times = []
        detection_count = 0

        for _ in range(args.runs):
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = model.predict(
                source=str(image_path),
                imgsz=args.imgsz,
                device=0,
                verbose=False,
                save=False,
            )[0]
            torch.cuda.synchronize()
            total_times.append((time.perf_counter() - start) * 1000)
            inference_times.append(result.speed["inference"])
            detection_count = len(result.boxes)

        avg_total = sum(total_times) / len(total_times)
        avg_inference = sum(inference_times) / len(inference_times)
        rows.append(
            {
                "model": args.model.name,
                "device": device,
                "precision": "FP32",
                "image": image_path.name,
                "image_size": args.imgsz,
                "warmup_runs": args.warmup,
                "runs": args.runs,
                "avg_total_latency_ms": round(avg_total, 3),
                "avg_inference_latency_ms": round(avg_inference, 3),
                "fps": round(1000 / avg_total, 3),
                "detections": detection_count,
                "peak_gpu_memory_allocated_mb": round(
                    torch.cuda.max_memory_allocated() / 1024**2, 3
                ),
            }
        )
        print(
            f"{image_path.name}: total {avg_total:.2f} ms, "
            f"inference {avg_inference:.2f} ms, {1000 / avg_total:.2f} FPS, "
            f"{detection_count} detectii"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    properties = torch.cuda.get_device_properties(0)
    environment_path = args.output.with_name("nvidia_pc_gpu_environment.json")
    environment = {
        "platform": platform.platform(),
        "python": sys.version,
        "pytorch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": device,
        "compute_capability": f"{properties.major}.{properties.minor}",
        "gpu_memory_mb": round(properties.total_memory / 1024**2),
        "model": args.model.name,
        "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
        "benchmark_images": [str(path) for path in images],
        "precision": "FP32",
        "benchmark_scope": "Desktop NVIDIA GPU; not a Jetson/TensorRT benchmark.",
    }
    environment_path.write_text(
        json.dumps(environment, indent=2) + "\n", encoding="utf-8"
    )
    print(f"CSV salvat: {args.output}")
    print(f"Mediu salvat: {environment_path}")


if __name__ == "__main__":
    main()

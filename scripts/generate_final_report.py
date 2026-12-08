import argparse
import csv
from pathlib import Path


def read_csv(path: Path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def mean(rows, field):
    values = [float(row[field]) for row in rows if row.get(field)]
    return sum(values) / len(values) if values else 0.0


def write_summary(input_path: Path, output_path: Path) -> list[dict]:
    rows = read_csv(input_path)
    if not rows:
        raise ValueError(f"{input_path} nu contine rezultate de benchmark.")

    models = sorted({row["model"] for row in rows})
    summaries = []

    for model in models:
        subset = [row for row in rows if row["model"] == model]
        latency = mean(subset, "total_latency_ms")
        inference = mean(subset, "inference_latency_ms")
        fps = mean(subset, "fps_total")
        summaries.append(
            {
                "model": model,
                "model_file": subset[0]["model_file"],
                "images": subset[0]["images"],
                "repeats": subset[0]["repeats"],
                "warmup": subset[0]["warmup"],
                "total_latency_ms": round(latency, 3),
                "inference_latency_ms": round(inference, 3),
                "preprocess_ms": round(mean(subset, "preprocess_ms"), 3),
                "postprocess_ms": round(mean(subset, "postprocess_ms"), 3),
                "fps_total": round(fps, 3),
                "fps_inference": round(mean(subset, "fps_inference"), 3),
                "average_detections": round(mean(subset, "average_detections"), 3),
                "peak_system_ram_delta_mb": round(max(
                    float(row["peak_system_ram_delta_mb"])
                    for row in subset
                    if row.get("peak_system_ram_delta_mb")
                ), 3) if any(row.get("peak_system_ram_delta_mb") for row in subset) else "",
            }
        )

    baseline = next(
        (row for row in summaries if row["model"] == "PyTorch FP32"), None
    )
    if baseline is None:
        raise ValueError("Benchmark-ul trebuie sa contina modelul PyTorch FP32.")
    if baseline["total_latency_ms"] <= 0:
        raise ValueError("Latența de referinta PyTorch FP32 trebuie sa fie pozitiva.")

    for row in summaries:
        if row["total_latency_ms"] <= 0:
            raise ValueError(f"Latența pentru {row['model']} trebuie sa fie pozitiva.")
        row["speedup_vs_fp32"] = round(
            baseline["total_latency_ms"] / row["total_latency_ms"], 3
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summaries[0].keys())
        writer.writeheader()
        writer.writerows(summaries)
    return summaries


def plot_benchmarks(summaries: list[dict], output_dir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"Nu pot genera grafice: {exc}")
        return

    names = [row["model"] for row in summaries]
    x = range(len(names))

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x, [row["total_latency_ms"] for row in summaries], color="#315a7d")
    ax.set_xticks(list(x), names, rotation=25, ha="right")
    ax.set_ylabel("Latență totală (ms)")
    ax.set_title("YOLO26n - latență end-to-end")
    fig.tight_layout()
    fig.savefig(output_dir / "latency_comparison.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x, [row["fps_total"] for row in summaries], color="#438b68")
    ax.set_xticks(list(x), names, rotation=25, ha="right")
    ax.set_ylabel("FPS")
    ax.set_title("YOLO26n - throughput")
    fig.tight_layout()
    fig.savefig(output_dir / "fps_comparison.png", dpi=160)
    plt.close(fig)


def write_accuracy_report(results_dir: Path) -> list[dict]:
    box_path = results_dir / "box_comparison.csv"
    prediction_path = results_dir / "prediction_comparison.csv"
    candidates = {}

    if box_path.exists():
        rows = read_csv(box_path)
        for row in rows:
            candidate = row.get("Candidate model") or "ONNX"
            metrics = candidates.setdefault(candidate, {})
            metrics.setdefault("box_rows", []).append(row)

    if prediction_path.exists():
        rows = read_csv(prediction_path)
        for row in rows:
            candidate = row.get("Candidate model") or "ONNX"
            metrics = candidates.setdefault(candidate, {})
            metrics.setdefault("prediction_rows", []).append(row)

    summaries = []
    for candidate, metrics in sorted(candidates.items()):
        prediction_rows = metrics.get("prediction_rows", [])
        box_rows = metrics.get("box_rows", [])
        summaries.append({
            "candidate_model": candidate,
            "prediction_images": len(prediction_rows),
            "class_count_agreement_percent": round(
                sum(
                    row["Same classes and counts"].lower() == "true"
                    for row in prediction_rows
                )
                / len(prediction_rows)
                * 100,
                2,
            ) if prediction_rows else "",
            "box_comparison_images": len(box_rows),
            "box_agreement_percent": round(mean(box_rows, "Agreement (%)"), 2)
            if box_rows else "",
            "average_box_iou": round(mean(box_rows, "Average IoU"), 4)
            if box_rows else "",
        })

    if summaries:
        output_path = results_dir / "final_accuracy_summary.csv"
        with output_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=summaries[0].keys())
            writer.writeheader()
            writer.writerows(summaries)
        print("Rezumat acuratete:", output_path)
    return summaries


def plot_accuracy(summaries: list[dict], output_dir: Path) -> None:
    candidates = [
        row for row in summaries
        if row["class_count_agreement_percent"] != ""
        or row["box_agreement_percent"] != ""
    ]
    if not candidates:
        return

    import matplotlib.pyplot as plt

    names = [Path(row["candidate_model"]).name for row in candidates]
    x = range(len(names))
    width = 0.36
    class_agreement = [
        float(row["class_count_agreement_percent"] or 0) for row in candidates
    ]
    box_agreement = [
        float(row["box_agreement_percent"] or 0) for row in candidates
    ]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(
        [value - width / 2 for value in x],
        class_agreement,
        width,
        label="Clase + numar identice",
        color="#8064a2",
    )
    ax.bar(
        [value + width / 2 for value in x],
        box_agreement,
        width,
        label="Acord cutii (IoU >= 0.5)",
        color="#d58b39",
    )
    ax.set_xticks(list(x), names, rotation=25, ha="right")
    ax.set_ylim(0, 100)
    ax.set_ylabel("Acord (%)")
    ax.set_title("YOLO26n - comparatie acuratete")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "accuracy_comparison.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--benchmark",
        default="results/benchmark_jetson_yolo26.csv",
    )
    parser.add_argument("--output", default="results/final_benchmark_summary.csv")
    args = parser.parse_args()

    benchmark_path = Path(args.benchmark)
    if not benchmark_path.exists():
        raise FileNotFoundError(
            f"{benchmark_path} nu exista. Ruleaza benchmark_jetson_yolo26.py pe Jetson."
        )

    results_dir = benchmark_path.parent
    summary_path = Path(args.output)
    summaries = write_summary(benchmark_path, summary_path)
    plot_benchmarks(summaries, results_dir)

    accuracy = write_accuracy_report(results_dir)
    plot_accuracy(accuracy, results_dir)
    print("Rezumat benchmark:", summary_path)


if __name__ == "__main__":
    main()

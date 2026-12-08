import argparse
from pathlib import Path

from ultralytics import YOLO


def build_engine(model_path: str, precision: str, workspace_mb: int) -> Path:
    model = YOLO(model_path)
    output = model.export(
        format="engine",
        imgsz=640,
        half=(precision == "fp16"),
        workspace=workspace_mb,
        device=0,
        verbose=True,
    )
    source = Path(output)
    target = Path(model_path).with_name(f"{Path(model_path).stem}_{precision}.engine")
    if source != target:
        if target.exists():
            target.unlink()
        source.replace(target)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Build YOLO26n TensorRT engines")
    parser.add_argument("--precision", choices=["fp32", "fp16", "both"], default="both")
    parser.add_argument("--workspace", type=int, default=2048)
    args = parser.parse_args()

    precisions = ("fp32", "fp16") if args.precision == "both" else (args.precision,)
    for precision in precisions:
        print(f"\nBuilding TensorRT {precision.upper()} engine...")
        engine = build_engine("yolo26n.pt", precision, args.workspace)
        print(f"Engine: {engine}")


if __name__ == "__main__":
    main()

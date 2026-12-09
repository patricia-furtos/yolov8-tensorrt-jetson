import argparse
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def command_output(command):
    try:
        return subprocess.run(
            command, check=False, capture_output=True, text=True
        ).stdout.strip()
    except (FileNotFoundError, OSError):
        return ""


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect the Python/CUDA environment."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/environment.json"),
        help="Path for the environment report (default: results/environment.json).",
    )
    parser.add_argument(
        "--require-jetson",
        action="store_true",
        help="Exit with an error unless Jetson, CUDA, TensorRT, nvcc, and tegrastats are available.",
    )
    args = parser.parse_args()

    report = {
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "jetson": "nvidia" in platform.platform().lower()
        or Path("/proc/device-tree/model").exists(),
    }

    try:
        import torch

        report.update(
            {
                "torch": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
                "cuda_runtime": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(0)
                if torch.cuda.is_available()
                else None,
            }
        )
    except Exception as exc:
        report["torch_error"] = str(exc)

    try:
        import ultralytics

        report["ultralytics"] = ultralytics.__version__
    except Exception as exc:
        report["ultralytics_error"] = str(exc)

    try:
        import tensorrt

        report["tensorrt"] = tensorrt.__version__
    except Exception as exc:
        report["tensorrt_error"] = str(exc)

    report["nvcc"] = command_output(["nvcc", "--version"])
    report["nvidia_smi"] = command_output(["nvidia-smi"])
    report["tegrastats"] = shutil.which("tegrastats")

    if Path("/proc/device-tree/model").exists():
        report["device_model"] = Path("/proc/device-tree/model").read_text(
            encoding="utf-8", errors="replace"
        ).rstrip("\n\x00")

    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"\nEnvironment report saved to: {output}")

    if args.require_jetson:
        missing = []
        if not report["jetson"]:
            missing.append("Jetson device")
        if not report.get("cuda_available", False):
            missing.append("PyTorch CUDA")
        if "tensorrt" not in report:
            missing.append("TensorRT Python")
        if not report["nvcc"]:
            missing.append("nvcc")
        if not report["tegrastats"]:
            missing.append("tegrastats")
        if missing:
            print(
                "Jetson preflight failed; missing: " + ", ".join(missing),
                file=sys.stderr,
            )
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

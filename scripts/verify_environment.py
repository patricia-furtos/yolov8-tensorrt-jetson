import json
import platform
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


def main() -> None:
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

    if Path("/proc/device-tree/model").exists():
        report["device_model"] = Path("/proc/device-tree/model").read_text(
            encoding="utf-8", errors="replace"
        ).rstrip("\n\x00")

    output = Path("results/environment.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"\nEnvironment report saved to: {output}")


if __name__ == "__main__":
    main()

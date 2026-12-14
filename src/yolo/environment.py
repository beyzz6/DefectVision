from __future__ import annotations

import json
import platform
import sys
from importlib import metadata
from typing import Any


def _package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def collect_environment() -> dict[str, Any]:
    torch_available = False
    torch_version = None
    torchvision_version = None
    cuda_available = False
    cuda_version = None
    gpu_name = None
    missing_dependencies: list[str] = []
    try:
        import torch
        torch_available = True
        torch_version = torch.__version__
        cuda_available = bool(torch.cuda.is_available())
        cuda_version = torch.version.cuda if cuda_available else None
        if cuda_available:
            gpu_name = torch.cuda.get_device_name(0)
    except ImportError:
        missing_dependencies.append("torch")
    if torch_available:
        try:
            import torchvision
            torchvision_version = torchvision.__version__
        except ImportError:
            missing_dependencies.append("torchvision")
    for package_name in ("numpy", "opencv-python", "ultralytics", "PyYAML"):
        if _package_version(package_name) is None:
            missing_dependencies.append(package_name)

    return {
        "python_version": platform.python_version(),
        "operating_system": platform.platform(),
        "interpreter": sys.executable,
        "numpy_version": _package_version("numpy"),
        "opencv_version": _package_version("opencv-python"),
        "torch_version": torch_version,
        "torchvision_version": torchvision_version,
        "ultralytics_version": _package_version("ultralytics"),
        "pyyaml_version": _package_version("PyYAML"),
        "cuda_available": cuda_available,
        "cuda_version": cuda_version,
        "gpu_name": gpu_name,
        "cpu_only": not cuda_available,
        "missing_dependencies": sorted(set(missing_dependencies)),
    }


def main() -> int:
    print(json.dumps(collect_environment(), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

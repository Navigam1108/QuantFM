#!/usr/bin/env python3
"""Fail fast when a QuantLab GPU training profile is run on the wrong hardware.

This uses only the standard library for the NVIDIA driver check.  PyTorch is
checked when present so the same virtual environment used to launch training is
also known to see CUDA.
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from dataclasses import dataclass


@dataclass(frozen=True)
class GpuProfile:
    name_fragment: str
    min_memory_mib: int
    description: str


PROFILES = {
    "rtx4050": GpuProfile(
        name_fragment="RTX 4050",
        min_memory_mib=5_120,
        description="single-GPU local development profile",
    ),
    "h100": GpuProfile(
        name_fragment="H100",
        min_memory_mib=40_960,
        description="datacenter high-throughput profile",
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=sorted(PROFILES), required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--min-gpus", type=int, default=1)
    parser.add_argument(
        "--allow-different-gpu",
        action="store_true",
        help="Only enforce the minimum memory requirement, not the GPU model name.",
    )
    parser.add_argument(
        "--skip-torch",
        action="store_true",
        help="Skip the PyTorch CUDA check (intended only for launcher dry-runs).",
    )
    return parser.parse_args()


def driver_gpus() -> list[dict[str, str]]:
    command = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,driver_version",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(command, check=True, text=True, capture_output=True)
    except FileNotFoundError as error:
        raise RuntimeError("nvidia-smi was not found; install an NVIDIA driver first.") from error
    except subprocess.CalledProcessError as error:
        detail = error.stderr.strip() or error.stdout.strip()
        raise RuntimeError(f"nvidia-smi failed: {detail}") from error

    rows = list(csv.reader(line for line in result.stdout.splitlines() if line.strip()))
    gpus = []
    for row in rows:
        if len(row) != 4:
            raise RuntimeError(f"Unexpected nvidia-smi output: {row!r}")
        index, name, memory_mib, driver = (part.strip() for part in row)
        gpus.append({"index": index, "name": name, "memory_mib": memory_mib, "driver": driver})
    if not gpus:
        raise RuntimeError("nvidia-smi reported no GPUs.")
    return gpus


def check_torch(min_gpus: int) -> None:
    try:
        import torch
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "PyTorch is not installed in this Python environment. Install a CUDA-enabled "
            "PyTorch build before launching training."
        ) from error

    if not torch.cuda.is_available():
        raise RuntimeError(
            "PyTorch cannot access CUDA. Check that this environment has a CUDA-enabled "
            "PyTorch build and that CUDA_VISIBLE_DEVICES is not hiding the GPU."
        )
    visible_count = torch.cuda.device_count()
    if visible_count < min_gpus:
        raise RuntimeError(
            f"PyTorch sees {visible_count} CUDA GPU(s), but this profile requires {min_gpus}. "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')!r}."
        )

    print(
        f"PyTorch: {torch.__version__}; CUDA runtime: {torch.version.cuda}; visible GPUs: {visible_count}"
    )
    for index in range(visible_count):
        properties = torch.cuda.get_device_properties(index)
        memory_gib = properties.total_memory / 1024**3
        print(
            f"  cuda:{index}: {properties.name}; {memory_gib:.1f} GiB; "
            f"compute capability {properties.major}.{properties.minor}"
        )


def main() -> int:
    args = parse_args()
    if args.min_gpus < 1:
        raise SystemExit("--min-gpus must be at least 1.")

    profile = PROFILES[args.profile]
    gpus = driver_gpus()
    print(f"Profile: {args.profile} ({profile.description})")
    print(
        f"Requested device: {args.device}; CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}"
    )
    for gpu in gpus:
        print(
            f"  driver GPU {gpu['index']}: {gpu['name']}; {gpu['memory_mib']} MiB; "
            f"driver {gpu['driver']}"
        )

    compatible = [
        gpu
        for gpu in gpus
        if int(gpu["memory_mib"]) >= profile.min_memory_mib
        and (args.allow_different_gpu or profile.name_fragment.lower() in gpu["name"].lower())
    ]
    if len(compatible) < args.min_gpus:
        model_requirement = "any GPU" if args.allow_different_gpu else profile.name_fragment
        raise RuntimeError(
            f"Profile {args.profile!r} requires {args.min_gpus} {model_requirement} GPU(s) with at "
            f"least {profile.min_memory_mib} MiB each; found {len(compatible)} compatible GPU(s)."
        )

    if args.skip_torch:
        print("PyTorch CUDA check skipped for dry-run.")
    else:
        check_torch(args.min_gpus)

    print("GPU preflight passed.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as error:
        print(f"GPU preflight failed: {error}", file=sys.stderr)
        raise SystemExit(2) from error

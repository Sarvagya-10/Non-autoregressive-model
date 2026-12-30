"""Collect a reproducible snapshot of the hardware/software environment.

Usage:
    python -m src.utils.env_report --out experiments/reports/environment.json

The same function (`collect_environment`) is embedded into every experiment
result JSON so that hardware/software context is never copied by hand.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def _cpu_name() -> str:
    if sys.platform == "win32":
        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_Processor).Name"],
                capture_output=True, text=True, timeout=20,
            ).stdout.strip()
            if out:
                return out
        except Exception:
            pass
    return platform.processor() or "unknown"


def collect_environment() -> dict:
    import numpy as np
    import psutil
    import torch

    vm = psutil.virtual_memory()
    disk = shutil.disk_usage(Path.cwd().anchor or "/")
    env = {
        "cpu_model": _cpu_name(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "ram_total_gb": round(vm.total / 2**30, 2),
        "ram_available_gb": round(vm.available / 2**30, 2),
        "disk_free_gb": round(disk.free / 2**30, 1),
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "torch_num_threads": torch.get_num_threads(),
        "torch_cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "mkldnn_available": torch.backends.mkldnn.is_available(),
        "mkl_available": torch.backends.mkl.is_available(),
        "openmp_available": torch.backends.openmp.is_available(),
        "cuda_available": torch.cuda.is_available(),
        "omp_num_threads_env": os.environ.get("OMP_NUM_THREADS"),
    }
    # bf16 autocast on CPU is only reliable with AVX512-BF16/AMX; record support.
    env["cpu_bf16_native"] = env["torch_cpu_capability"] in ("AVX512_BF16", "AMX")
    return env


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments/reports/environment.json")
    args = ap.parse_args()
    env = collect_environment()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(env, indent=2))
    print(json.dumps(env, indent=2))


if __name__ == "__main__":
    main()

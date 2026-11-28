# SPDX-License-Identifier: Apache-2.0
"""Runtime manifest. Never imports torch, so it cannot initialize the TPU.

Run this first, before any backend import, so the baseline is captured even if
the runtime dies minutes later.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import socket
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

PACKAGES = (
    "torch",
    "torch_tpu",
    "torch_xla",
    "transformers",
    "tokenizers",
    "safetensors",
    "accelerate",
    "huggingface_hub",
    "numpy",
    "libtpu",
    "libtpu-nightly",
    "jax",
    "jaxlib",
)
TPU_ENV = (
    "PJRT_DEVICE",
    "COLAB_TPU_ADDR",
    "TPU_NAME",
    "TPU_WORKER_ID",
    "TPU_WORKER_HOSTNAMES",
    "TPU_TOPOLOGY",
    "TPU_ACCELERATOR_TYPE",
    "TPU_CHIPS_PER_HOST_BOUNDS",
    "TPU_HOST_BOUNDS",
    "TPU_SKIP_MDS_QUERY",
    "TPU_RUNTIME_METRICS_PORTS",
    "XRT_TPU_CONFIG",
    "TORCH_DEVICE_BACKEND_AUTOLOAD",
    "TPU_VISIBLE_DEVICES",
    "LIBTPU_INIT_ARGS",
    "XLA_USE_SPMD",
)


def _sh(args: list[str]) -> str:
    try:
        return subprocess.run(
            args, capture_output=True, text=True, timeout=15
        ).stdout.strip()
    except Exception:
        return ""


def _versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


def _mem_total_kb() -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1])
    except Exception:
        pass
    try:
        out = subprocess.run(
            ["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5
        ).stdout.strip()
        return int(out) // 1024 if out else None
    except Exception:
        return None


def collect(repo: Path) -> dict:
    return {
        "utc": datetime.now(UTC).isoformat(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version,
        "python_executable": sys.executable,
        "cpu_count": os.cpu_count(),
        "mem_total_kb": _mem_total_kb(),
        "disk_free_gb": round(shutil.disk_usage("/").free / 1e9, 1),
        "colab": {
            k: os.environ.get(k)
            for k in ("COLAB_RELEASE_TAG", "COLAB_BACKEND_VERSION", "COLAB_GPU")
        },
        "tpu_env": {k: os.environ.get(k) for k in TPU_ENV},
        "packages": _versions(),
        "devices": {
            "accel_nodes": _sh(["bash", "-c", "ls -1 /dev/accel* 2>/dev/null"]),
            "lspci": _sh(
                ["bash", "-c", "lspci 2>/dev/null | grep -iE 'google|tpu|accel'"]
            ),
        },
        "git": {
            "sha": _sh(["git", "-C", str(repo), "rev-parse", "HEAD"]),
            "dirty": bool(
                _sh(["git", "-C", str(repo), "status", "--porcelain"])
            ),
        },
    }


def main() -> int:
    repo = Path(__file__).resolve().parents[2]
    out = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else repo / "research/results/raw/env.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    data = collect(repo)
    out.write_text(json.dumps(data, indent=2) + "\n")

    print(f"host      {data['hostname']}  {data['machine']}")
    print(f"python    {platform.python_version()}  cpus={data['cpu_count']}")
    print(f"mem       {(data['mem_total_kb'] or 0) / 1e6:.1f} GB")
    print(f"git       {data['git']['sha'][:12]} dirty={data['git']['dirty']}")
    for k, v in data["packages"].items():
        if v:
            print(f"pkg       {k}={v}")
    for k, v in data["tpu_env"].items():
        if v:
            print(f"env       {k}={v}")
    print(f"written   {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

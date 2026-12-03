"""Mandatory run provenance for every result JSON (stage s24 I1).

`run_provenance()` returns one dict with a fixed key set. Every key is always
present; a value that cannot be determined is None and the reason is listed in
`unavailable`, so a reader can tell "not recorded" from "not determinable".

Keys:
  git            {"commit", "dirty"} of the repository holding this file
  python         interpreter version and executable
  torch          torch.__version__ (None when torch is not importable)
  cuda_build     torch.version.cuda
  cuda_driver    NVIDIA driver version reported by nvidia-smi
  device         requested/actual device string
  device_name    GPU name for CUDA devices, "cpu" otherwise
  tf32           {"matmul": bool, "cudnn": bool} as set in this process
  argv           the full command line (sys.argv), plus the executable
  recorded_at    local timestamp

Pure standard library at import time; torch is imported lazily and optionally,
so this module runs on hosts without torch (Python 3.9+).
"""
from __future__ import annotations

import platform
import subprocess
import sys
import time
from pathlib import Path

REQUIRED_KEYS = ("git", "python", "torch", "cuda_build", "cuda_driver", "device", "device_name",
                 "tf32", "argv", "recorded_at", "unavailable")
ROOT = Path(__file__).resolve().parents[1]


def _git(directory):
    def read(*args):
        try:
            return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=str(directory),
                                           stderr=subprocess.DEVNULL, timeout=5).decode().strip()
        except (OSError, subprocess.SubprocessError):
            return None
    commit = read("rev-parse", "--verify", "HEAD")
    status = read("status", "--porcelain")
    return {"commit": commit or "unknown", "dirty": (bool(status) if status is not None else "unknown")}


def _driver_version():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                      stderr=subprocess.DEVNULL, timeout=10).decode().strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return out.splitlines()[0].strip() if out else None


def run_provenance(device=None, argv=None):
    """Provenance dict for the current process. `device` may be a str or torch.device."""
    unavailable = []
    record = {"git": _git(ROOT),
              "python": {"version": platform.python_version(), "executable": sys.executable},
              "argv": list(sys.argv if argv is None else argv),
              "recorded_at": time.strftime("%Y-%m-%d %H:%M:%S %z", time.localtime())}
    try:
        import torch
    except ImportError:
        torch = None
    if torch is None:
        record.update(torch=None, cuda_build=None, tf32={"matmul": None, "cudnn": None})
        unavailable += ["torch", "cuda_build", "tf32"]
    else:
        record["torch"] = torch.__version__
        record["cuda_build"] = torch.version.cuda
        if torch.version.cuda is None:
            unavailable.append("cuda_build")
        record["tf32"] = {"matmul": bool(torch.backends.cuda.matmul.allow_tf32),
                          "cudnn": bool(torch.backends.cudnn.allow_tf32)}
    device_text = None if device is None else str(device)
    record["device"] = device_text
    if device_text is None:
        unavailable.append("device")
    name = None
    if device_text is not None and device_text.startswith("cuda") and torch is not None \
            and torch.cuda.is_available():
        try:
            index = torch.device(device_text).index
            name = torch.cuda.get_device_name(0 if index is None else index)
        except (RuntimeError, AssertionError):
            name = None
    elif device_text is not None and device_text.startswith("cpu"):
        name = "cpu"
    record["device_name"] = name
    if name is None:
        unavailable.append("device_name")
    record["cuda_driver"] = _driver_version()
    if record["cuda_driver"] is None:
        unavailable.append("cuda_driver")
    record["unavailable"] = unavailable
    missing = [k for k in REQUIRED_KEYS if k not in record]
    if missing:  # pragma: no cover - guards future edits
        raise AssertionError(f"provenance missing keys {missing}")
    return record

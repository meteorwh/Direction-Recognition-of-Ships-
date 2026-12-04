"""Run directories, seeding and environment bookkeeping."""

from __future__ import annotations

import datetime as _dt
import importlib.util
import json
import os
import platform
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np

from common.config import Config, git_commit, repo_root


def resolve(path_like: str | Path) -> Path:
    """Resolve a configuration path against the repository root."""
    path = Path(path_like)
    return path if path.is_absolute() else (repo_root() / path).resolve()


def ensure_dir(path: str | Path) -> Path:
    """Create *path* (and parents) and return it."""
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def make_run_dir(cfg: Config, stage: str, run_id: str | None = None) -> Path:
    """Create ``<output_root>/<stage>/<run_id>`` and return it.

    ``run_id`` defaults to ``YYYYmmdd-HHMMSS_<short-commit>`` so two runs never
    overwrite each other while still being traceable to a commit.
    """
    root = resolve(cfg["project.output_root"])
    if run_id is None:
        stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        run_id = f"{stamp}_{git_commit(short=True)}"
    path = root / stage / run_id
    return ensure_dir(path)


def timestamp() -> str:
    """UTC timestamp in ISO-8601 (seconds precision)."""
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def set_global_seed(seed: int, deterministic: bool = True) -> None:
    """Seed ``random``, NumPy and (when installed) PyTorch.

    ``deterministic`` also disables cuDNN autotuning, which is what makes two
    runs with the same seed comparable on a small GPU.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if importlib.util.find_spec("torch") is None:  # CPU-only environments / unit tests
        return
    import torch  # local import: keeps every torch-free entry point light

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def environment_info() -> dict[str, Any]:
    """Versions that matter for reproducing a result."""
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
    }
    if importlib.util.find_spec("torch") is not None:
        import torch

        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
        info["cudnn"] = torch.backends.cudnn.version()
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return info


def write_environment(path: str | Path) -> Path:
    """Write :func:`environment_info` plus the git commit to *path*."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"git_commit": git_commit(), **environment_info()}
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out

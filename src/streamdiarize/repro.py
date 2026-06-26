"""Seed pinning and environment capture."""
from __future__ import annotations

import platform
import random
import subprocess
import sys
from importlib import metadata


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch
        torch.manual_seed(seed)
    except Exception:
        pass


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "nogit"


def _pkg(name: str) -> str:
    try:
        return metadata.version(name)
    except Exception:
        return "absent"


def capture_env(seed: int) -> dict:
    return {
        "seed": seed,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "git_sha": _git_sha(),
        "numpy": _pkg("numpy"),
        "torch": _pkg("torch"),
    }
